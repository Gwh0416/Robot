from collections import Counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from evaluation_runtime import evaluate_sequence
from experiments.denoising_horizon.node_io import save_json, save_torch, sha256_file
from experiments.horizon_dataset.run_dataset import read
from experiments.horizon_dataset.selection import key
from .features import SCHEMA
from .policy import MODES, TaskPolicy
from .runtime import runtime


def execute_pending(model, env, oracle, condition, cfg, bundle, sequences, pending, num_workers, completed):
    if num_workers > 1:
        from .parallel import evaluate_parallel
        evaluate_parallel(model, cfg, bundle, condition, sequences, pending, num_workers, completed)
        return
    for index, mode in pending:
        policy = TaskPolicy(model, bundle, condition, mode)
        model.action_horizon = 12
        model.reset(seed=index)
        def reset():
            policy.reset_task()
            model.action_horizon = 12
            model.reset()
        initial, tasks = sequences[index]
        times = dict(model=0.0, env=0.0, steps=0)
        score, _ = evaluate_sequence(env, policy.step, oracle, initial, tasks, {}, index, times,
                                     cfg["closed_ep_len"], reset_fn=reset, protocol=cfg["protocol"])
        completed(index, mode, score, policy, times)


def validate_case(row, experiment, bundle_sha, index, mode, sequence):
    expected_identity = key((experiment["identity"], bundle_sha, index, mode))
    records = row["tasks"]
    score = row["completed"]
    if (row["identity"] != expected_identity or row["index"] != index or row["mode"] != mode
            or row["scene"] != key(sequence[0]) or not 0 <= score <= 5
            or len(records) != min(5, score + 1)):
        raise ValueError("Closed-loop result identity or task count mismatch")
    histogram = Counter()
    for j, record in enumerate(records):
        h, steps = record["horizon"], record["steps"]
        if (record["task"] != sequence[1][j] or record["success"] != (j < score)
                or h not in (9, 12, 15) or (mode == "fixed12" and h != 12)
                or not 0 < steps <= experiment["config"]["closed_ep_len"]
                or (not record["success"] and steps != experiment["config"]["closed_ep_len"])
                or record["predictions"] != (steps + h - 1) // h):
            raise ValueError("Task-boundary/constant-horizon invariant failed")
        histogram[str(h)] += record["predictions"]
    if (dict(histogram) != row["horizons"] or sum(histogram.values()) != row["predictions"]
            or sum(t["steps"] for t in records) != row["times"]["steps"]):
        raise ValueError("Closed-loop prediction/step counts mismatch")


def closed_loop(output, experiment, sequences, progress, num_workers=4):
    cfg, indices = experiment["config"], experiment["closed_indices"]
    if not cfg["smoke"] and (len(sequences) != 1000 or indices != list(range(1000))):
        raise ValueError("Formal inference requires every benchmark index 0..999")
    if num_workers < 1:
        raise ValueError("num_workers must be positive")
    bundle = joblib.load(output / "selector.joblib")
    bundle_sha = sha256_file(output / "selector.joblib")
    if (bundle["identity"] != experiment["identity"] or bundle["feature_schema"] != SCHEMA
            or bundle["vocabulary"] != cfg["vocabulary"]):
        raise ValueError("Selector does not belong to this experiment/features")
    modes = tuple(experiment["modes"])
    if modes != MODES:
        raise ValueError("Expected fixed12, task-only and multimodal comparisons")
    jobs = [(i, mode) for i in indices for mode in modes]
    results, pending = {}, []
    for index, mode in jobs:
        path = output / "closed" / f"{index:04d}_{mode}.json"
        if path.exists():
            row = read(path)
            validate_case(row, experiment, bundle_sha, index, mode, sequences[index])
            feature_path = output / "closed_features" / f"{index:04d}_{mode}.pt"
            if sha256_file(feature_path) != row["features_file_sha256"]:
                raise ValueError("Saved initial task features changed")
            results[index, mode] = row
        else:
            pending.append((index, mode))
    print(f"[resume] {len(results)}/{len(jobs)} chains; workers={num_workers}", flush=True)

    def completed(index, mode, score, policy, times):
        records = policy.finish(score)
        features_path = output / "closed_features" / f"{index:04d}_{mode}.pt"
        save_torch(features_path, dict(tasks=[r["task"] for r in records], vectors=np.stack(policy.vectors)))
        row = dict(identity=key((experiment["identity"], bundle_sha, index, mode)), index=index, mode=mode,
                   scene=key(sequences[index][0]), completed=score, tasks=records,
                   predictions=sum(policy.histogram.values()), horizons=dict(policy.histogram),
                   features_file_sha256=sha256_file(features_path), times=times, num_workers=num_workers)
        validate_case(row, experiment, bundle_sha, index, mode, sequences[index])
        save_json(output / "closed" / f"{index:04d}_{mode}.json", row)
        results[index, mode] = row
        progress("inference", done=len(results), total=len(jobs), num_workers=num_workers)
        print(f"[closed {len(results)}/{len(jobs)}] index={index} {mode} completed={score}", flush=True)

    if pending:
        with runtime(cfg, with_env=num_workers == 1) as (model, env, oracle, condition), threadpool_limits(limits=1):
            execute_pending(model, env, oracle, condition, cfg, bundle, sequences, pending, num_workers, completed)
    report = dict(scope="smoke_only" if cfg["smoke"] else "full_1000", experiment_identity=experiment["identity"],
                  selector_sha256=bundle_sha, sequences_sha256=cfg["sequences_sha256"], modes={})
    for mode in modes:
        rows = [results[i, mode] for i in indices]
        histogram, task_choices = Counter(), Counter()
        for row in rows:
            histogram.update(row["horizons"])
            task_choices.update(str(r["horizon"]) for r in row["tasks"])
        report["modes"][mode] = dict(sequences=len(rows), avg_len=sum(r["completed"] for r in rows) / len(rows),
            sr5=sum(r["completed"] == 5 for r in rows) / len(rows), predictions=sum(histogram.values()),
            env_steps=sum(r["times"]["steps"] for r in rows), task_choices=dict(task_choices), chunk_choices=dict(histogram))
        if mode != "fixed12":
            differences = [results[i, mode]["completed"] - results[i, "fixed12"]["completed"] for i in indices]
            report["modes"][mode]["paired_vs12"] = dict(better=sum(v > 0 for v in differences),
                worse=sum(v < 0 for v in differences), equal=sum(v == 0 for v in differences))
    save_json(output / "closed_loop.json", report)
    return report
