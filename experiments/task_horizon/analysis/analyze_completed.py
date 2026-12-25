"""Audit full inference and reconstruct training-only OOF margin diagnostics.

Does not modify selectors, training labels, or inference results.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from experiments.task_horizon.run import trained_run, benchmark_inputs
from experiments.task_horizon.inference_reuse.baseline import load_baseline, DEFAULT_BASELINE
from experiments.task_horizon.evaluation import validate_case
from experiments.task_horizon.selector import estimator, MARGINS
from experiments.task_horizon.policy import HORIZONS, choose
from experiments.denoising_horizon.node_io import sha256_file


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    root = Path(__file__).resolve().parents[1]
    output, experiment = trained_run(root / "runs/starts900_r3_46bb986f74", False)
    sequences = benchmark_inputs(experiment["config"])
    baseline, provenance = load_baseline(DEFAULT_BASELINE, experiment, sequences)
    assert read(output / "baseline_reuse.json") == provenance
    bundle = joblib.load(output / "selector.joblib")
    digest = sha256_file(output / "selector.joblib")
    saved_report = read(output / "closed_loop.json")
    assert digest == saved_report["selector_sha256"]
    results = dict(baseline)
    report = dict(run=str(output), audited_sequences=1000, audited_new_results=2000,
                  selector_sha256=digest, modes={}, comparisons={})
    for mode in ("task_lookup", "task_multimodal"):
        for index in range(1000):
            row = read(output / "closed" / f"{index:04d}_{mode}.json")
            validate_case(row, experiment, digest, index, mode, sequences[index])
            assert sha256_file(output / "closed_features" / f"{index:04d}_{mode}.pt") == row["features_file_sha256"]
            results[index, mode] = row
    for mode in ("fixed12", "task_lookup", "task_multimodal"):
        rows = [results[i, mode] for i in range(1000)]
        completed = np.array([r["completed"] for r in rows])
        metrics = dict(avg_len=float(completed.mean()), sr5=float((completed == 5).mean()),
            predictions=sum(r["predictions"] for r in rows), env_steps=sum(r["times"]["steps"] for r in rows),
            sr_at_least=[float((completed >= k).mean()) for k in range(1, 6)])
        for field in ("avg_len", "sr5", "predictions", "env_steps"):
            assert metrics[field] == saved_report["modes"][mode][field]
        if mode != "fixed12":
            metrics["reasons"] = dict(Counter(t["reason"] for r in rows for t in r["tasks"]))
            metrics["task_choices"] = dict(Counter(str(t["horizon"]) for r in rows for t in r["tasks"]))
            base = [results[i, "fixed12"] for i in range(1000)]
            common = [i for i in range(1000) if rows[i]["completed"] == base[i]["completed"] == 5]
            report["comparisons"][mode] = dict(
                better=sum(a["completed"] > b["completed"] for a, b in zip(rows, base)),
                worse=sum(a["completed"] < b["completed"] for a, b in zip(rows, base)),
                equal=sum(a["completed"] == b["completed"] for a, b in zip(rows, base)),
                sr5_rescues=sum(a["completed"] == 5 and b["completed"] < 5 for a, b in zip(rows, base)),
                sr5_breaks=sum(a["completed"] < 5 and b["completed"] == 5 for a, b in zip(rows, base)),
                exact_score_calls_steps=sum(a["completed"] == b["completed"] and a["predictions"] == b["predictions"]
                    and a["times"]["steps"] == b["times"]["steps"] for a,b in zip(rows,base)),
                common_successes=len(common),
                common_success_calls=sum(rows[i]["predictions"] for i in common),
                common_success_baseline_calls=sum(base[i]["predictions"] for i in common),
                common_success_steps=sum(rows[i]["times"]["steps"] for i in common),
                common_success_baseline_steps=sum(base[i]["times"]["steps"] for i in common))
        report["modes"][mode] = metrics
    # Only first tasks start in matched states; later conditional task rates are not causal comparisons.
    per_task = defaultdict(lambda: dict(n=0, baseline_success=0, lookup_success=0, horizon=None))
    for i in range(1000):
        a, b = results[i, "task_lookup"]["tasks"][0], results[i, "task_multimodal"]["tasks"][0]
        assert a["feature_sha256"] == b["feature_sha256"]
        r = per_task[a["task"]]
        r["n"] += 1
        r["lookup_success"] += int(a["success"])
        r["baseline_success"] += int(b["success"])
        r["horizon"] = a["horizon"]
    report["first_task_comparison"] = dict(per_task)
    summary = read(output / "summary.json")
    assert summary["complete"] and summary["completed_branches"] == 8100
    assert bundle["summary_sha256"] == sha256_file(output / "summary.json")
    rows = summary["starts"]
    x = []
    for r in rows:
        path = output / "starts" / f"{r['start_id']}.pt"
        assert sha256_file(path) == r["feature_file_sha256"]
        x.append(torch.load(path, map_location="cpu", weights_only=False)["vector"])
    x = np.stack(x)
    fit = np.array([i for i,r in enumerate(rows) if r["split"] == "train"])
    held = np.array([i for i,r in enumerate(rows) if r["split"] == "validation"])
    tasks = np.array([r["task"] for r in rows])
    groups = np.array([r["recording"] for r in rows])
    assert not set(groups[fit]) & set(groups[held])
    successes = np.array([[r["by_horizon"][str(h)]["successes"] for h in HORIZONS] for r in rows])
    calls = np.array([[r["by_horizon"][str(h)]["predictions"] for h in HORIZONS] for r in rows])
    cfg = experiment["config"]
    utility = (successes - cfg["cost_weight"] * calls / np.ceil(cfg["ep_len"] / 12)) / cfg["repeats"]
    targets = utility[:, [0,2]] - utility[:, [1]]
    report["label_diagnostics"] = {}
    for name, ids in (("train",fit),("held",held)):
        report["label_diagnostics"][name] = dict(starts=len(ids),
            all_success_counts_tied=int((np.ptp(successes[ids],axis=1)==0).sum()),
            any_horizon_success_better_than12=int((successes[ids].max(1)>successes[ids,1]).sum()),
            empirical_success_oracle=int(successes[ids].max(1).sum()),
            fixed_successes=successes[ids].sum(0).tolist())
    oof = np.zeros((len(fit),2))
    folds = GroupKFold(n_splits=5,shuffle=True,random_state=416).split(fit,groups=groups[fit])
    with threadpool_limits(limits=1):
        for a,b in folds:
            model = estimator(len(a)).fit(x[fit[a]],targets[fit[a]])
            oof[b] = model.predict(x[fit[b]])
            oof[b[~np.isin(tasks[fit[b]],tasks[fit[a]])]] = 0
    margins = []
    for margin in MARGINS:
        selected = np.array([HORIZONS.index(choose(v, margin)) for v in oof])
        margins.append(dict(margin=margin, successes=int(successes[fit,selected].sum()),
            predictions=int(calls[fit,selected].sum()), utility=float(utility[fit,selected].mean()),
            choices=dict(Counter(str(HORIZONS[j]) for j in selected))))
    report["multimodal_training_oof_margins"] = margins
    assert bundle["task_multimodal"]["margin"] is None
    assert not any(r["successes"] >= int(successes[fit,1].sum()) and r["utility"] > utility[fit,1].mean()
                   for r in margins)
    destination = output / "analysis_2026-11-12.json"
    destination.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
