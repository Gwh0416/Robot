"""Compare native continuation with verified correction on augmented training states."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.action_chunk_verifier.run import CHECKPOINT, read, seed
from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
from experiments.horizon_dataset.selection import key
from experiments.multimodal_horizon.training_data import reset_recorded
from . import collect as data_collection
from .collect import DATA, RUNS
from .features import features
from .parallel import collect


NATIVE = RUNS / "learned_native_checks"


def factory(cfg):
    data_collection.setup(cfg)
    env, oracle, directory = data_collection.env, data_collection.oracle, data_collection.directory

    def run(policy, job):
        row = job["row"]
        reset_recorded(env, row, row["environment_seed"], directory)
        obs, initial = env.get_obs(), env.get_info()
        obs, _, phase, done = data_collection.perturb(row, obs, initial)
        sample = Path(cfg["data_path"]) / "samples" / f"{row['id']}.npz"
        if sha256_file(sample) != job["dataset_sha256"]:
            raise ValueError(f"Correction sample changed for {row['id']}")
        image, state = features(obs)
        with np.load(sample, allow_pickle=False) as data:
            if done or not np.array_equal(image, data["images"][1]) or not np.array_equal(state, data["state"][1]):
                raise RuntimeError(f"Native and correction observers differ for {row['id']}")
        task = row["task"]
        for steps in range(1, 360 - phase + 1):
            action = policy.step(obs, task)
            obs, _, _, after = env.step(action)
            success = bool(oracle.get_task_info_for_set(initial, after, {task}))
            if success:
                break
        return dict(id=row["id"], success=success, continuation_steps=steps)

    return env, run


def plan(data, per_task):
    original = read(data / "manifest.json")
    completed = read(data / "report.json")
    if completed["status"] != "complete" or completed["identity"] != original["identity"]:
        raise ValueError("Complete the teacher data collection before native checks")
    if sha256_file(CHECKPOINT) != original["checkpoint_sha256"]:
        raise ValueError("The native check requires the original fixed-12 checkpoint")
    groups = defaultdict(list)
    for row in original["rows"]:
        if row["kind"] != "demo":
            continue
        value = read(data / "sources" / f"{row['id']}.json")
        if value["row"] != row or value["identity"] != original["identity"]:
            raise ValueError(f"Changed collection source {row['id']}")
        if value["status"] == "success":
            groups[row["task"], row["split"]].append(
                dict(id=row["id"], row=row, policy_seed=seed("native_retarget_check", row["id"]),
                     dataset_sha256=value["dataset_sha256"]))
    jobs = []
    for (_, split), options in sorted(groups.items()):
        limit = per_task if split == "train" else max(1, per_task // 2)
        jobs.extend(sorted(options, key=lambda job: key(("native_retarget_order", job["id"])))[:limit])
    cfg = dict(directory=original["directory"], task_config=original["task_config"], speed_factor=1.,
               seed=427, ckpt_path=str(CHECKPOINT), data_path=str(data))
    result = dict(data_identity=original["identity"], config=cfg, jobs=jobs,
                  code=[sha256_file(path) for path in (Path(__file__), Path(__file__).with_name("parallel.py"))])
    return dict(result, identity=key(result))


def run(manifest, output, workers, limit):
    path = output / "manifest.json"
    if path.is_file() and read(path) != manifest:
        raise ValueError("Native check directory belongs to a different plan")
    save_json(path, manifest)
    jobs = manifest["jobs"]
    completed, pending = {}, []
    for job in jobs:
        name = job["id"]
        file = output / "sources" / f"{name}.json"
        if file.is_file():
            value = read(file)
            if value["identity"] != manifest["identity"] or value["id"] != name:
                raise ValueError(f"Wrong native result {file}")
            completed[name] = value
        else:
            pending.append(job)
    pending = pending[:limit]
    print(f"[native] {len(completed)}/{len(jobs)} saved, {len(pending)} scheduled", flush=True)

    def save(value):
        name = value["id"]
        value["identity"] = manifest["identity"]
        save_json(output / "sources" / f"{name}.json", value)
        completed[name] = value
        if len(completed) % 5 == 0 or len(completed) == len(jobs):
            print(f"[native] {len(completed)}/{len(jobs)}", flush=True)

    if pending:
        from experiments.multimodal_horizon.rollouts import runtime
        from threadpoolctl import threadpool_limits
        cfg = manifest["config"]
        with threadpool_limits(limits=1), runtime(cfg, collecting=False, with_env=False) as (model, _, _):
            collect(model, cfg, pending, factory, workers, save)
    counts = defaultdict(Counter)
    for job in jobs:
        value = completed.get(job["id"])
        if value is not None:
            row = job["row"]
            counts[row["split"], row["task"]]["keep" if value["success"] else "correct"] += 1
    save_json(output / "report.json", dict(identity=manifest["identity"], data_identity=manifest["data_identity"],
              status="complete" if len(completed) == len(jobs) else "partial", done=len(completed),
              groups={f"{split}/{task}": dict(values) for (split, task), values in counts.items()}))
    print(f"[native report] {output / 'report.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=DATA)
    parser.add_argument("--output_dir", type=Path, default=NATIVE)
    parser.add_argument("--per_task", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if min(args.per_task, args.num_workers) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use positive counts")
    manifest = plan(args.data_dir.resolve(), args.per_task)
    out = args.output_dir.resolve()
    with RunLock(out):
        run(manifest, out, args.num_workers, args.limit)


if __name__ == "__main__":
    main()
