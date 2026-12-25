# 用途：只读比较同条件fixed9/12/15的结果，检查计分并保存配对统计，不启动模型或环境。
"""Run from any directory; writes derived analysis only, never changes source results."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

EXPERIMENT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXPERIMENT_DIR.parent / "stage_horizon_diagnostics" / "results"
HORIZONS = (9, 12, 15)


def analyze(directory, count, seed):
    selected = {}
    for path in sorted(directory.glob("*b32_reset_fixed*.json")):
        raw = path.read_bytes()
        blob = json.loads(raw.decode("utf-8-sig"))
        meta = blob["meta"]
        horizon = meta.get("action_horizon")
        if horizon not in HORIZONS or meta.get("num_sequences") != count or meta.get("seed") != seed:
            continue
        if meta.get("rollout_protocol") != "calvin_task_reset" or meta.get("execution_horizon"):
            continue
        if horizon in selected:
            raise ValueError(f"Multiple matching fixed{horizon} results; select a directory with one per horizon")
        selected[horizon] = (path, raw, blob)
    if set(selected) != set(HORIZONS):
        raise ValueError(f"Need complete fixed9/12/15 results; found {sorted(selected)}")

    reference = selected[12][2]["meta"]
    rows, values, sources = {}, {}, {}
    for horizon, (path, raw, blob) in selected.items():
        for key in set(reference) | set(blob["meta"]):
            if key not in {"updated", "action_horizon"} and blob["meta"].get(key) != reference.get(key):
                raise ValueError(f"Metadata mismatch for fixed{horizon}: {key}")
        results = {int(k): int(v) for k, v in blob["results"].items()}
        if set(results) != set(range(count)) or any(v not in range(6) for v in results.values()):
            raise ValueError(f"fixed{horizon} needs exactly sequences 0..{count-1} and lengths 0..5")
        array = np.array([results[index] for index in range(count)], dtype=np.int64)
        values[horizon] = array
        computed = dict(num_done=count, avg_length=float(array.mean()),
                        **{f"task{k}_success": float((array >= k).mean()) for k in range(1, 6)})
        if computed != blob["summary"]:
            raise ValueError(f"Summary mismatch: fixed{horizon}")
        rows[str(horizon)] = dict(summary=computed,
                                  length_distribution={str(k): v for k, v in sorted(Counter(array.tolist()).items())})
        sources[str(horizon)] = dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(),
                                    meta=blob["meta"])

    pairs = {}
    for horizon in (9, 15):
        diff = values[horizon] - values[12]
        # Paired case bootstrap: multinomial resampling of difference counts is equivalent
        # to resampling sequence indices for the mean difference. Not a cross-seed interval.
        histogram = np.bincount(diff + 5, minlength=11)
        rng = np.random.default_rng(20261103 + horizon)
        bootstrap = rng.multinomial(count, histogram / count, size=20000).dot(np.arange(-5, 6)) / count
        pairs[str(horizon)] = dict(
            better=int((diff > 0).sum()), equal=int((diff == 0).sum()), worse=int((diff < 0).sum()),
            mean_difference_vs_12=float(diff.mean()),
            paired_case_bootstrap_95_ci=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            tasks_gained=int(diff[diff > 0].sum()), tasks_lost=int(-diff[diff < 0].sum()),
            rescued_full_success=int(((values[horizon] == 5) & (values[12] < 5)).sum()),
            broke_base_full_success=int(((values[horizon] < 5) & (values[12] == 5)).sum()),
            transition_matrix_rows_base12_cols_candidate=[
                [int(((values[12] == i) & (values[horizon] == j)).sum()) for j in range(6)]
                for i in range(6)],
        )
    matrix = np.stack([values[h] for h in HORIZONS])
    maximum = matrix.max(axis=0)
    rescue9 = (values[12] < 5) & (values[9] == 5)
    rescue15 = (values[12] < 5) & (values[15] == 5)
    best_sets = Counter(",".join(str(h) for h in HORIZONS if values[h][index] == maximum[index])
                        for index in range(count))
    posthoc = dict(
        meaning="Choose the best observed COMPLETE-SEQUENCE run after seeing future outcomes; not an online controller or an attainable improvement claim",
        avg_length=float(maximum.mean()), full_success_rate=float((maximum == 5).mean()),
        improved_over_fixed12_cases=int((maximum > values[12]).sum()),
        base12_failed_but_another_succeeded=int((rescue9 | rescue15).sum()),
        rescued_only_by9=int((rescue9 & ~rescue15).sum()),
        rescued_only_by15=int((rescue15 & ~rescue9).sum()),
        rescued_by_both=int((rescue9 & rescue15).sum()),
        no_fixed_horizon_full_success=int((maximum < 5).sum()),
        all_lengths_equal=int((matrix.min(axis=0) == maximum).sum()),
        best_horizon_sets=dict(sorted(best_sets.items())),
    )
    return dict(num_sequences=count, seed=seed, sources=sources, fixed=rows,
                paired_vs_fixed12=pairs, posthoc_complete_sequence_selection=posthoc,
                uncertainty_note="Bootstrap intervals condition on this seed and case set; repeated sampling seeds and rollout-based local labels are still needed",
                runtime_note="Source JSON has no wall time, fixed-horizon plan count, or saved worker count; do not infer measured speedup")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--num_sequences", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = analyze(args.results_dir, args.num_sequences, args.seed)
    target = EXPERIMENT_DIR / "analysis" / f"fixed_comparison_n{args.num_sequences}_seed{args.seed}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    for horizon, row in sorted(result["fixed"].items(), key=lambda item: int(item[0])):
        print(f"fixed{horizon}: AvgLen={row['summary']['avg_length']:.3f}, SR5={row['summary']['task5_success']:.1%}")
    print(f"Analysis written to {target}")


if __name__ == "__main__":
    main()
