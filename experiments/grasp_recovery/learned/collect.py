"""Generate corrective action labels in training scenes and retain native controls."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path

import cv2
import numpy as np

from experiments.action_chunk_verifier.run import ROOT, TASK_CONFIG, read, seed
from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
from experiments.horizon_dataset.selection import key
from experiments.multimodal_horizon.training_data import reset_recorded
from .features import ACTION_STEPS, TASKS, TASK_INDEX, features, frame_features
from .teacher import Retarget, held_objects, read_demo


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
ARCHIVE = ROOT / "experiments/action_chunk_verifier/failure_replay/runs/failure_k2k4_a235518a4d"
DATA = RUNS / "learned_data"
env = None
oracle = None
directory = None


def plan(per_task, controls):
    master = read(ARCHIVE / "manifest.json")
    train_dir = Path(master["config"]["collection_dir"]).resolve()
    if (train_dir.parent.name, train_dir.name) != ("task_D_D", "training"):
        raise ValueError("Use CALVIN task_D_D/training for recovery supervision")
    annotations_path = train_dir / "lang_annotations/auto_lang_ann.npy"
    ranges_path = train_dir / "ep_start_end_ids.npy"
    annotations = np.load(annotations_path, allow_pickle=True).item()
    ranges = np.load(ranges_path)
    held = set(master["held_recordings"])
    by_task = defaultdict(list)
    lookup = {}
    for (start, end), task in zip(annotations["info"]["indx"], annotations["language"]["task"], strict=True):
        task = str(task)
        if task not in TASK_INDEX:
            continue
        start, end = int(start), int(end)
        records = [int(a) for a, b in ranges if a <= start <= end <= b]
        if len(records) != 1 or (start, task) in lookup:
            continue
        recording = records[0]
        split = "held" if recording in held else "train"
        row = dict(frame=start, end=end, task=task, recording=recording, split=split,
                   environment_seed=seed("learned_recovery_env", start, bits=32))
        lookup[start, task] = row
        by_task[task, split].append(row)
    rows = []
    for task in TASKS:
        for split, limit in (("train", per_task), ("held", max(1, per_task // 4))):
            options = sorted(by_task[task, split], key=lambda row: key(("recovery_demo", row["frame"])))
            rows.extend(dict(row, kind="demo") for row in options[:limit])
    native_controls = defaultdict(list)
    for saved in master["sources"]:
        pair = saved["frame"], saved["task"]
        if pair not in lookup:
            continue
        path = ARCHIVE / "screen" / f"{saved['source_id']}.json"
        if not path.is_file():
            continue
        cached = read(path)
        if cached["identity"] != master["protocol_identity"] or cached["status"] != "complete":
            continue
        row = dict(lookup[pair], environment_seed=saved["environment_seed"],
                   phase=saved["phase"], source_id=saved["source_id"], cached=str(path),
                   cached_sha256=sha256_file(path))
        if cached["trials"][0][0]["success"]:
            native_controls[row["task"], row["split"]].append(dict(row, kind="native_success"))
        else:
            rows.append(dict(row, kind="native_failure"))
    for pool in native_controls.values():
        rows.extend(sorted(pool, key=lambda row: key(("recovery_controls", row["frame"])))[:controls])
    for row in rows:
        row["id"] = f"{row['kind']}_{row['frame']:07d}_{row['task']}"
    rows.sort(key=lambda row: (row["kind"] == "demo", key(row["id"])))
    manifest = dict(directory=str(train_dir), task_config=str(TASK_CONFIG), tasks=list(TASKS),
                    rows=rows, checkpoint_sha256=master["checkpoint_sha256"],
                    inputs={str(path): sha256_file(path) for path in
                            (annotations_path, ranges_path, ARCHIVE / "manifest.json")},
                    code={str(p.relative_to(ROOT)): sha256_file(p) for p in
                          (Path(__file__), HERE / "teacher.py", HERE / "features.py")})
    return dict(manifest, identity=key(manifest))


def setup(cfg):
    from calvin_env.envs.play_table_env import get_env
    from evaluation_runtime import CAMERA_OBS_SPACE
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from threadpoolctl import threadpool_limits

    global env, oracle, directory
    threadpool_limits(limits=1)
    cv2.setNumThreads(0)
    directory = Path(cfg["directory"])
    env = get_env(directory, obs_space=CAMERA_OBS_SPACE, show_gui=False)
    oracle = instantiate(OmegaConf.load(cfg["task_config"]))


def perturb(row, obs, info):
    initial = info
    rng = np.random.default_rng(row["environment_seed"])
    grip = int(obs["robot_obs"][-1])
    # Move the hand away while leaving the fixture state intact. A portion of
    # originally held blocks is released to provide a real re-grasp situation.
    drop = bool(held_objects(info)) and not row["task"].startswith("lift_") and rng.random() < .25
    action = np.zeros(7, dtype=np.float32)
    action[6] = grip
    action[:2] = rng.uniform(-.42, .42, 2)
    action[2] = rng.uniform(.12, .42)
    spent = 0
    for _ in range(12):
        obs, _, _, info = env.step(action.copy())
        spent += 1
    if drop:
        action[:6] = 0
        action[6] = 1
        for _ in range(14):
            obs, _, _, info = env.step(action.copy())
            spent += 1
    success = bool(oracle.get_task_info_for_set(initial, info, {row["task"]}))
    return obs, info, spent, success


def collect_one(row, output, identity):
    name = row["id"]
    task = row["task"]
    images, states, gates, action_blocks, masks = [], [], [], [], []

    def append_image(encoded, gate, actions=()):
        image, state = encoded
        block = np.zeros((ACTION_STEPS, 7), dtype=np.float32)
        if len(actions):
            block[:len(actions)] = actions
        mask = np.arange(ACTION_STEPS) < len(actions)
        images.append(image)
        states.append(state)
        gates.append(gate)
        action_blocks.append(block)
        masks.append(mask)

    if row["kind"] == "demo":
        midpoint = (row["frame"] + row["end"]) // 2
        normal_frame = row["frame"] + row["environment_seed"] % max(1, midpoint - row["frame"])
        with np.load(directory / f"episode_{normal_frame:07d}.npz") as frame:
            append_image(frame_features(frame), 0)
        reset_recorded(env, row, row["environment_seed"], directory)
        obs, initial = env.get_obs(), env.get_info()
        obs, info, phase, already_done = perturb(row, obs, initial)
    else:
        from experiments.action_chunk_verifier.directed_push.run import replay
        source = Path(row["cached"])
        if sha256_file(source) != row["cached_sha256"]:
            raise ValueError(f"Changed source prefix {source}")
        _, obs, initial, info = replay(env, directory, row, read(source))
        phase, already_done = row["phase"], False
        if row["kind"] == "native_success":
            append_image(features(obs), 0)

    teacher_steps = 0
    status = "native_success"
    if row["kind"] != "native_success":
        reference = None if already_done else read_demo(directory, row, [obj.name for obj in env.scene.movable_objects])
        status = "perturbation_already_successful" if already_done else "unusable_reference"
        if reference is not None:
            observations, commands = [], []

            def log(observation, action):
                if len(commands) % ACTION_STEPS == 0:
                    observations.append(features(observation))
                commands.append(action.copy())

            teacher = Retarget(env, oracle, task, initial, obs, info, min(144, 360 - phase), log)
            status = teacher.execute(reference)
            teacher_steps = teacher.steps
            if status == "success":
                for k, encoded in enumerate(observations):
                    start = k * ACTION_STEPS
                    gate = 1 if k == 0 and row["kind"] == "native_failure" else -1
                    append_image(encoded, gate, commands[start:start + ACTION_STEPS])

    record = dict(identity=identity, row=row, status=status, teacher_steps=teacher_steps, samples=len(images),
                  action_samples=sum(bool(m.any()) for m in masks), gate_positive=gates.count(1),
                  gate_negative=gates.count(0))
    if images:
        path = output / "samples" / f"{name}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as handle:
            np.savez_compressed(handle, images=np.stack(images), state=np.stack(states),
                                task=np.full(len(images), TASK_INDEX[task], dtype=np.int64),
                                gate=np.asarray(gates, dtype=np.int8), actions=np.stack(action_blocks),
                                mask=np.stack(masks))
        os.replace(temp, path)
        record["dataset_sha256"] = sha256_file(path)
    save_json(output / "sources" / f"{name}.json", record)
    return record


def run(output, manifest, workers):
    path = output / "manifest.json"
    if path.is_file() and read(path) != manifest:
        raise ValueError("Data directory contains a different plan; use a new --output_dir")
    save_json(path, manifest)
    completed, pending = [], []
    for row in manifest["rows"]:
        path = output / "sources" / f"{row['id']}.json"
        if path.is_file():
            value = read(path)
            if value["row"] != row or value["identity"] != manifest["identity"]:
                raise ValueError(f"Cached source identity mismatch: {path}")
            if value["samples"] and sha256_file(output / "samples" / f"{row['id']}.npz") != value["dataset_sha256"]:
                raise ValueError(f"Changed cached samples: {path}")
            completed.append(value)
        else:
            pending.append(row)
    print(f"[collect] {len(completed)}/{len(manifest['rows'])} existing, {len(pending)} scheduled", flush=True)
    if pending:
        cfg = {key: manifest[key] for key in ("directory", "task_config")}
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=setup, initargs=(cfg,)) as pool:
            futures = [pool.submit(collect_one, row, output, manifest["identity"]) for row in pending]
            for future in as_completed(futures):
                value = future.result()
                completed.append(value)
                if len(completed) % 10 == 0 or len(completed) == len(manifest["rows"]):
                    print(f"[collect] {len(completed)}/{len(manifest['rows'])} finished", flush=True)
    groups = defaultdict(Counter)
    for value in completed:
        row = value["row"]
        group = groups[f"{row['split']}/{row['kind']}"]
        group[value["status"]] += 1
        for field in ("samples", "action_samples", "gate_positive", "gate_negative"):
            group[field] += value[field]
    save_json(output / "report.json", dict(identity=manifest["identity"], status="complete",
                                           sources=len(completed), groups=dict(groups)))
    print(f"[data] {output / 'report.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per_task", type=int, default=48)
    parser.add_argument("--controls", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--output_dir", type=Path, default=DATA)
    args = parser.parse_args()
    if min(args.per_task, args.num_workers) < 1 or args.controls < 0:
        parser.error("Use positive workers and samples, and nonnegative controls")
    output = args.output_dir.resolve()
    manifest = plan(args.per_task, args.controls)
    with RunLock(output):
        run(output, manifest, args.num_workers)


if __name__ == "__main__":
    main()
