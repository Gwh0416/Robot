from collections import Counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.denoising_horizon.node_io import save_json, save_torch, sha256_file
from experiments.horizon_dataset.run_dataset import read
from experiments.horizon_dataset.selection import key
from experiments.task_horizon.evaluation import execute_pending, validate_case
from experiments.task_horizon.features import SCHEMA
from experiments.task_horizon.policy import MODES
from experiments.task_horizon.runtime import runtime

RUN_MODES = ("task_lookup", "task_multimodal")


def closed_loop(output, experiment, sequences, progress, num_workers, baseline):
    cfg, indices = experiment["config"], experiment["closed_indices"]
    if cfg["smoke"] or len(sequences) != 1000 or indices != list(range(1000)):
        raise ValueError("Formal inference requires every benchmark index 0..999")
    if num_workers < 1 or tuple(experiment["modes"]) != MODES:
        raise ValueError("Invalid workers or experiment modes")
    baseline_rows, provenance = baseline
    if set(baseline_rows) != {(i, "fixed12") for i in indices}:
        raise ValueError("Historical fixed12 coverage is incomplete")
    bundle = joblib.load(output / "selector.joblib")
    bundle_sha = sha256_file(output / "selector.joblib")
    if (bundle["identity"] != experiment["identity"] or bundle["feature_schema"] != SCHEMA
            or bundle["vocabulary"] != cfg["vocabulary"]):
        raise ValueError("Selector does not belong to this experiment/features")
    source_path = output / "baseline_reuse.json"
    if source_path.exists() and read(source_path) != provenance:
        raise ValueError("Historical baseline changed since inference started")
    save_json(source_path, provenance)
    jobs = [(i, mode) for i in indices for mode in RUN_MODES]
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
    print(f"[baseline] reused 1000 fixed12 chains from {provenance['source']}", flush=True)
    print(f"[resume] {len(results)}/2000 chains; {len(pending)} pending; workers={num_workers}", flush=True)
    progress("inference", done=len(results), total=2000, reused_fixed12=1000, num_workers=num_workers)

    def completed(index, mode, score, policy, times):
        if mode not in RUN_MODES:
            raise ValueError("Fixed12 must not be scheduled for execution")
        records = policy.finish(score)
        feature_path = output / "closed_features" / f"{index:04d}_{mode}.pt"
        save_torch(feature_path, dict(tasks=[r["task"] for r in records], vectors=np.stack(policy.vectors)))
        row = dict(identity=key((experiment["identity"], bundle_sha, index, mode)), index=index, mode=mode,
            scene=key(sequences[index][0]), completed=score, tasks=records,
            predictions=sum(policy.histogram.values()), horizons=dict(policy.histogram),
            features_file_sha256=sha256_file(feature_path), times=times, num_workers=num_workers)
        validate_case(row, experiment, bundle_sha, index, mode, sequences[index])
        save_json(output / "closed" / f"{index:04d}_{mode}.json", row)
        results[index, mode] = row
        progress("inference", done=len(results), total=2000, reused_fixed12=1000, num_workers=num_workers)
        print(f"[closed {len(results)}/2000] index={index} {mode} completed={score}", flush=True)

    if pending:
        with runtime(cfg, with_env=num_workers == 1) as (model, env, oracle, condition), threadpool_limits(limits=1):
            execute_pending(model, env, oracle, condition, cfg, bundle, sequences, pending, num_workers, completed)
    results.update(baseline_rows)
    report = dict(scope="full_1000", experiment_identity=experiment["identity"],
        selector_sha256=bundle_sha, sequences_sha256=cfg["sequences_sha256"],
        executed_modes=list(RUN_MODES), inference_total=2000, reused_fixed12=1000,
        baseline_provenance=provenance, modes={})
    for mode in MODES:
        rows = [results[i, mode] for i in indices]
        histogram, choices = Counter(), Counter()
        for row in rows:
            histogram.update(row["horizons"])
            if mode != "fixed12":
                choices.update(str(t["horizon"]) for t in row["tasks"])
            else:
                choices["12"] += min(5, row["completed"] + 1)
        report["modes"][mode] = dict(sequences=1000,
            avg_len=sum(r["completed"] for r in rows) / 1000,
            sr5=sum(r["completed"] == 5 for r in rows) / 1000,
            predictions=sum(histogram.values()), env_steps=sum(r["times"]["steps"] for r in rows),
            task_choices=dict(choices), chunk_choices=dict(histogram), reused=mode == "fixed12")
        if mode != "fixed12":
            differences = [results[i, mode]["completed"] - results[i, "fixed12"]["completed"] for i in indices]
            report["modes"][mode]["paired_vs12"] = dict(better=sum(v > 0 for v in differences),
                worse=sum(v < 0 for v in differences), equal=sum(v == 0 for v in differences))
    save_json(output / "closed_loop.json", report)
    return report
