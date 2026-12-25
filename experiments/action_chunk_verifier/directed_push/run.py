"""Replace one cached random candidate with a vision-gated set-down proposal."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random

import numpy as np

from evaluation_runtime import CAMERA_OBS_SPACE
from experiments.action_chunk_verifier.proposals import Proposals
from experiments.action_chunk_verifier.run import ROOT, read
from experiments.denoising_horizon.node_agent import restore_policy, snapshot_policy
from experiments.denoising_horizon.node_io import RunLock, fingerprint, save_json, sha256_file
from experiments.horizon_dataset.selection import key
from experiments.multimodal_horizon.training_data import reset_recorded
from .inspect_cases import SOURCE
from .recovery import SUPPORTED, estimate_block, set_down


HERE = Path(__file__).resolve().parent


def manifest_for(source, training_only):
    plan = read(source / "manifest.json")
    branches = read(source / "branch_manifest.json")
    completed = read(source / "report.json")
    cfg = branches["config"]
    if cfg["smoke"] or cfg["candidates"] != 4 or completed["status"] != "complete":
        raise ValueError("Need a completed four-candidate failure replay")
    if sha256_file(cfg["ckpt_path"]) != plan["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint differs from the cached controls")
    for name, digest in plan["code_sha256"].items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError(f"Cached rollout dependency changed: {name}")
    rows = []
    for row in branches["sources"]:
        if row["group"] != "failure" or row["task"] not in SUPPORTED or (training_only and row["split"] != "train"):
            continue
        case = source / "sources" / f"{row['source_id']}.json"
        if read(case)["identity"] != branches["identity"]:
            raise ValueError(f"Mismatched cached controls: {case}")
        rows.append(dict(row, policy_source_sha256=sha256_file(case)))
    out = dict(config=cfg, source=str(source.resolve()), source_identity=branches["identity"], rows=rows,
               code_sha256={p.name: sha256_file(p) for p in HERE.glob("*.py")}, training_only=training_only)
    out["identity"] = key(out)
    return out


def replay(env, directory, row, cached, model=None):
    reset_recorded(env, row, row["environment_seed"], directory)
    obs, initial_info = env.get_obs(), env.get_info()
    initial_obs = obs
    info = initial_info
    if model is not None:
        model.reset(seed=row["policy_seed"])
    for action in cached["prefix_actions"]:
        action = np.asarray(action, dtype=np.float32)
        if model is not None:
            np.testing.assert_array_equal(model.step(obs, row["task"]), action)
        obs, _, _, info = env.step(action.copy())
    rng = env.np_random
    local = rng.bit_generator.state if hasattr(rng, "bit_generator") else rng.get_state()
    restored = dict(obs=fingerprint(obs), info=fingerprint(info), start_info=fingerprint(initial_info),
                    rng=fingerprint((random.getstate(), np.random.get_state(), local)))
    if restored != cached["anchor"]:
        raise RuntimeError(f"Replay diverged at {row['source_id']}")
    return initial_obs, obs, initial_info, info


def scan(env, directory, row, cached):
    initial, obs, _, _ = replay(env, directory, row, cached)
    camera = next(c for c in env.cameras if c.name == "static")
    focal = camera.height / (2 * np.tan(np.deg2rad(camera.fov) / 2))
    color = row["task"].split("_")[1]

    def locate(o):
        return estimate_block(o["rgb_obs"]["rgb_static"], o["depth_obs"]["depth_static"], camera.viewMatrix, focal, color)

    return set_down(locate(initial), locate(obs), obs["robot_obs"],
                    env.robot.max_rel_pos * env.robot.magic_scaling_factor_pos)


def block_outcome(initial, info, task):
    name = f"block_{task.split('_')[1]}"
    a, b = (v["scene_info"]["movable_objects"][name] for v in (initial, info))
    robot = initial["robot_info"]["uid"]
    start, now = ({(c[2], c[4]) for c in x["contacts"] if c[2] != robot} for x in (a, b))
    diff = np.asarray(b["current_pos"]) - np.asarray(a["current_pos"])
    direction = 1 if task.endswith("_right") else -1
    return dict(block_rise_m=float(diff[2]), progress_m=float(direction * diff[0]),
                on_original_support=bool(start) and start <= now)


def run_recovery(env, model, oracle, directory, row, cached, plan, ep_len):
    _, obs, _, _ = replay(env, directory, row, cached, model=model)
    native = Proposals(model).sample(obs, row["task"], [])
    np.testing.assert_array_equal(native["plans"][0], cached["plans"][0])
    np.testing.assert_array_equal(native["condition"], cached["condition"])
    snapshot = snapshot_policy(model)
    recovery = snapshot["action"].clone()
    recovery[1:13] = recovery.new_tensor(plan)
    task = row["task"]
    outcomes = []
    for seed, cached_pair in zip(row["future_seeds"], cached["trials"], strict=True):
        _, obs, initial, _ = replay(env, directory, row, cached)
        restore_policy(model, snapshot)
        model.action = recovery.to(model.device).clone()
        model.generator.manual_seed(seed)
        if fingerprint(model.generator.get_state()) != cached_pair[0]["future_rng_sha256"]:
            raise RuntimeError("Recovery continuation does not match cached controls")
        predictions = 0
        after_chunk = None
        for i in range(ep_len - row["phase"]):
            if i == 0:
                action = plan[0].copy()
            else:
                predictions += int(i % 12 == 0)
                if (model.action_output_num == 0) != (i % 12 == 0):
                    raise RuntimeError("Recovery altered the fixed-12 protocol")
                action = model.step(obs, task)
            if i < 12:
                np.testing.assert_array_equal(action, plan[i])
            obs, _, _, info = env.step(action)
            success = bool(oracle.get_task_info_for_set(initial, info, {task}))
            if i == 11 or (success and i < 12):
                after_chunk = block_outcome(initial, info, task)
            if success:
                break
        outcomes.append(dict(success=success, env_steps=i+1, later_predictions=predictions, future_seed=seed,
                             after_recovery=after_chunk, terminal=block_outcome(initial, info, task)))
    return outcomes


def summarize(source, outputs, discovery):
    counts = defaultdict(Counter)
    for row, value in outputs:
        cached = read(source / "sources" / f"{row['source_id']}.json")["trials"]
        recovered = value["outcomes"]
        random_pool = [[bool(t["success"]) for t in pair] for pair in cached]
        directed_pool = [p[:3] + [bool(v["success"])] for p, v in zip(random_pool, recovered, strict=True)] if recovered else random_pool
        def choose(pool):
            return max(range(4), key=lambda j: sum(pair[j] for pair in pool[:discovery]))
        r, d = choose(random_pool), choose(directed_pool)
        c = counts[row["split"]]
        c["nodes"] += 1
        c["triggered"] += int(bool(recovered))
        for i in range(discovery, len(cached)):
            y, z = random_pool[i][r], directed_pool[i][d]
            c["pairs"] += 1
            c["native_success"] += random_pool[i][0]
            c["random_k4_success"] += y
            c["directed_k4_success"] += z
            c["directed_k4_rescued"] += z and not y
            c["directed_k4_broken"] += y and not z
            c["random_any_success"] += any(random_pool[i])
            c["directed_any_success"] += any(directed_pool[i])
            if recovered:
                c["targeted_success"] += recovered[i]["success"]
                c["targeted_on_support_after_chunk"] += recovered[i]["after_recovery"]["on_original_support"]
        c["targeted_chosen"] += int(bool(recovered) and d == 3)
    return {n: dict(v) for n, v in counts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--training_only", action="store_true")
    parser.add_argument("--scan_only", action="store_true")
    args = parser.parse_args()
    manifest = manifest_for(args.source, args.training_only)
    cfg = manifest["config"]
    output = (args.output_dir or HERE / "runs" / f"push_recovery_{manifest['identity'][:10]}").resolve()
    directory = Path(cfg["collection_dir"])
    print(f"[plan] {len(manifest['rows'])} lateral-push failure anchors\n[output] {output}", flush=True)

    with RunLock(output):
        path = output / "manifest.json"
        if path.exists() and read(path) != manifest:
            raise ValueError("Output directory belongs to a different run")
        save_json(path, manifest)
        collect_cases(output, args.source, directory, manifest, args.scan_only)


def collect_cases(output, source, directory, manifest, scan_only):
    from calvin_env.envs.play_table_env import get_env
    from threadpoolctl import threadpool_limits
    from experiments.multimodal_horizon.rollouts import runtime

    def read_case(kind, row):
        path = output / kind / f"{row['source_id']}.json"
        if path.is_file():
            value = read(path)
            if value["identity"] != manifest["identity"]:
                raise ValueError(f"Mismatched result: {path}")
            return value
        return None

    cfg = manifest["config"]
    scans, pending, outputs = [], [], []
    with threadpool_limits(limits=1):
        env = get_env(directory, obs_space=CAMERA_OBS_SPACE, show_gui=False)
        try:
            for row in manifest["rows"]:
                name = row["source_id"]
                scan_result = read_case("screen", row)
                cached = read(source / "sources" / f"{name}.json")
                if scan_result is None:
                    plan, detection = scan(env, directory, row, cached)
                    scan_result = dict(identity=manifest["identity"], row=row, plan=plan, detection=detection)
                    save_json(output / "screen" / f"{name}.json", scan_result)
                scans.append(scan_result)
                value = read_case("sources", row)
                if value is not None:
                    outputs.append((row, value))
                elif scan_result["plan"] is None:
                    value = dict(identity=manifest["identity"], outcomes=[], detection=scan_result["detection"])
                    save_json(output / "sources" / f"{name}.json", value)
                    outputs.append((row, value))
                else:
                    pending.append((row, cached, scan_result))
            coverage = Counter(f"{v['row']['split']}/{v['detection']['reason']}" for v in scans)
            save_json(output / "screen_summary.json", dict(identity=manifest["identity"], coverage=dict(coverage)))
            print(f"[screen] {dict(coverage)}", flush=True)
            if scan_only:
                return
            if pending:
                with runtime(cfg, collecting=False, with_env=False) as (model, _, oracle):
                    for row, cached, scan_result in pending:
                        plan = np.asarray(scan_result["plan"], dtype=np.float32)
                        outcomes = run_recovery(env, model, oracle, directory, row, cached, plan, cfg["ep_len"])
                        value = dict(identity=manifest["identity"], outcomes=outcomes, detection=scan_result["detection"])
                        save_json(output / "sources" / f"{row['source_id']}.json", value)
                        outputs.append((row, value))
                        print(f"[recovery] {len(outputs)}/{len(scans)} {row['source_id']} {row['task']} "
                              f"success={sum(v['success'] for v in outcomes)}/{len(outcomes)}", flush=True)
        finally:
            env.close()
            env.ownsPhysicsClient = False
    report = dict(identity=manifest["identity"], status="complete", coverage=dict(coverage),
                  trials_total=sum(len(v["outcomes"]) for _, v in outputs),
                  groups=summarize(source, outputs, cfg["discovery_repeats"]),
                  scope="Training-side replay diagnostic on previously examined failure anchors. The comparison replaces candidate 3 only and reuses the exact paired random controls.")
    save_json(output / "report.json", report)
    print(f"[report] {report['groups']}\n{output / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
