"""Find new lifted-block anchors without opening the CALVIN validation set."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random

import numpy as np

from experiments.action_chunk_verifier.failure_replay.run import FOCUSED
from experiments.action_chunk_verifier.focused.run import BASE
from experiments.action_chunk_verifier.run import ROOT, read, seed, task_balanced
from experiments.denoising_horizon.node_io import RunLock, fingerprint, save_json, sha256_file
from experiments.horizon_dataset.selection import key
from experiments.multimodal_horizon.training_data import reset_recorded
from ..inspect_cases import SOURCE
from ..recovery import SUPPORTED, estimate_block, set_down


HERE = Path(__file__).resolve().parents[1]
MANIFESTS = (BASE, FOCUSED, SOURCE / "manifest.json")
LAST_CHECK = 120


def plan():
    earlier = [read(path) for path in MANIFESTS]
    previous = earlier[-1]
    cfg = previous["config"]
    directory = Path(cfg["collection_dir"])
    if (directory.parent.name, directory.name) != ("task_D_D", "training"):
        raise ValueError("Only task_D_D/training is used for this screen")
    checkpoint_hash = sha256_file(cfg["ckpt_path"])
    if checkpoint_hash != previous["checkpoint_sha256"]:
        raise ValueError("The frozen checkpoint has changed")
    occupied = defaultdict(list)
    for manifest in earlier:
        rows = manifest.get("sources", manifest.get("screen_sources"))
        for row in rows:
            start = row["frame"]
            occupied[row["recording"]].append((start, start + manifest["config"]["ep_len"]))
    language = directory / "lang_annotations/auto_lang_ann.npy"
    recordings = directory / "ep_start_end_ids.npy"
    annotations = np.load(language, allow_pickle=True).item()
    ranges = np.load(recordings)
    rows = []
    for (start, end), task in sorted(zip(annotations["info"]["indx"], annotations["language"]["task"], strict=True),
                                     key=lambda pair: tuple(pair[0])):
        if task not in SUPPORTED:
            continue
        start, end = int(start), max(int(end), int(start) + LAST_CHECK)
        matched = [int(a) for a, b in ranges if a <= start <= end <= b]
        if len(matched) != 1:
            continue
        recording = matched[0]
        if any(start <= last and first <= end for first, last in occupied[recording]):
            continue
        frame_path = directory / f"episode_{start:07d}.npz"
        if not frame_path.is_file():
            continue
        occupied[recording].append((start, end))
        identity = ("push_fresh_screen_v1", cfg["seed"], start)
        rows.append(dict(frame=start, interval=[start, end], task=str(task), recording=recording,
                         source_id=f"push_{start:07d}", frame_sha256=sha256_file(frame_path),
                         environment_seed=seed(*identity, "env", bits=32), policy_seed=seed(*identity, "policy")))
    if not rows:
        raise RuntimeError("No disjoint training intervals contain supported push tasks")
    paths = {Path(__file__), HERE / "recovery.py", *(ROOT / name for name in previous["code_sha256"])}
    manifest = dict(config=cfg, checkpoint_sha256=checkpoint_hash, last_check=LAST_CHECK,
                    inputs={str(path): sha256_file(path) for path in (*MANIFESTS, language, recordings)},
                    code={path.relative_to(ROOT).as_posix(): sha256_file(path) for path in sorted(paths)},
                    rows=task_balanced(rows, len(rows), cfg["seed"]))
    return dict(manifest, identity=key(manifest))


def inspect(model, env, oracle, directory, row):
    reset_recorded(env, row, row["environment_seed"], directory)
    model.reset(seed=row["policy_seed"])
    obs, initial = env.get_obs(), env.get_info()
    info = initial
    camera = next(c for c in env.cameras if c.name == "static")
    focal = camera.height / (2 * np.tan(np.deg2rad(camera.fov) / 2))
    color = row["task"].split("_")[1]

    def locate(o):
        return estimate_block(o["rgb_obs"]["rgb_static"], o["depth_obs"]["depth_static"],
                              camera.viewMatrix, focal, color)

    original = locate(obs)
    if original is None:
        return dict(status="initial_target_not_visible", steps=0, checks=[])
    scale = env.robot.max_rel_pos * env.robot.magic_scaling_factor_pos
    prefix, checks = [], []
    for step in range(LAST_CHECK + 1):
        if step > 0 and step % 12 == 0:
            if model.action_output_num != 0:
                raise RuntimeError("Screen check must be on a fixed-12 prediction boundary")
            correction, detection = set_down(original, locate(obs), obs["robot_obs"], scale)
            checks.append(dict(step=step, **detection))
            if correction is not None:
                rng = env.np_random
                local = rng.bit_generator.state if hasattr(rng, "bit_generator") else rng.get_state()
                anchor = dict(obs=fingerprint(obs), info=fingerprint(info), start_info=fingerprint(initial),
                              rng=fingerprint((random.getstate(), np.random.get_state(), local)))
                return dict(status="triggered", steps=step, checks=checks, plan=correction,
                            anchor=anchor, prefix_actions=prefix)
        if step == LAST_CHECK:
            break
        action = model.step(obs, row["task"])
        prefix.append(action.copy())
        obs, _, _, info = env.step(action)
        if oracle.get_task_info_for_set(initial, info, {row["task"]}):
            return dict(status="success_before_trigger", steps=step + 1, checks=checks)
    return dict(status="no_trigger", steps=LAST_CHECK, checks=checks)


def run(output, manifest, limit):
    from calvin_env.envs.play_table_env import get_env
    from threadpoolctl import threadpool_limits
    from evaluation_runtime import CAMERA_OBS_SPACE
    from experiments.multimodal_horizon.rollouts import runtime

    directory = Path(manifest["config"]["collection_dir"])
    rows = manifest["rows"]
    results, pending = {}, []
    for row in rows:
        name = row["source_id"]
        path = output / "screen" / f"{name}.json"
        if path.is_file():
            result = read(path)
            if result["identity"] != manifest["identity"] or result["row"] != row:
                raise ValueError(f"Screen identity mismatch: {path}")
            results[name] = result
        else:
            pending.append(row)
    pending = pending[:limit] if limit is not None else pending
    print(f"[resume] {len(results)}/{len(rows)} completed; {len(pending)} scheduled", flush=True)
    if pending:
        with threadpool_limits(limits=1), runtime(manifest["config"], collecting=False, with_env=False) as (model, _, oracle):
            env = get_env(directory, obs_space=CAMERA_OBS_SPACE, show_gui=False)
            try:
                for row in pending:
                    name = row["source_id"]
                    path = directory / f"episode_{row['frame']:07d}.npz"
                    if sha256_file(path) != row["frame_sha256"]:
                        raise ValueError(f"Recorded start changed: {path}")
                    result = dict(inspect(model, env, oracle, directory, row), identity=manifest["identity"], row=row)
                    save_json(output / "screen" / f"{name}.json", result)
                    results[name] = result
                    print(f"[screen] {len(results)}/{len(rows)} {name} {row['task']} "
                          f"{result['status']} step={result['steps']}", flush=True)
            finally:
                env.close()
                env.ownsPhysicsClient = False
    triggers = [dict(row=value["row"], step=value["steps"], detection=value["checks"][-1])
                for value in results.values() if value["status"] == "triggered"]
    report = dict(identity=manifest["identity"], status="complete" if len(results) == len(rows) else "partial",
                  planned=len(rows), screened=len(results), counts=Counter(v["status"] for v in results.values()),
                  triggered_recordings=len({v["row"]["recording"] for v in triggers}), triggers=triggers)
    save_json(output / "screen_summary.json", report)
    print(f"[summary] {report['counts']}\n{output / 'screen_summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument("--limit", type=int, help="Cap new rollouts for a smoke test")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    manifest = plan()
    rows = manifest["rows"]
    output = HERE / "runs" / f"fresh_screen_{manifest['identity'][:10]}"
    print(f"[plan] {len(rows)} starts, {len({row['recording'] for row in rows})} recordings, "
          f"{dict(Counter(row['task'] for row in rows))}\n[output] {output}", flush=True)
    if args.plan_only:
        return
    with RunLock(output):
        path = output / "manifest.json"
        if path.is_file() and read(path) != manifest:
            raise ValueError("Run directory belongs to a different screening plan")
        save_json(path, manifest)
        run(output, manifest, args.limit)


if __name__ == "__main__":
    main()
