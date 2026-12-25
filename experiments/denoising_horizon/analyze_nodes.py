# 用途：只读审计节点分支、参考轨迹和共享动作块，并分析收益与去噪信号，不训练选择器。
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import torch

from .node_io import fingerprint, sha256_file, save_json

HERE = Path(__file__).resolve().parent


def rank(values):
    values = np.asarray(values)
    order = np.argsort(values, kind="stable")
    result = np.zeros(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        result[order[i:j]] = (i + j - 1) / 2
        i = j
    return result


def spearman(first, second):
    a, b = rank(first), rank(second)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None


def totals(rows):
    output = {}
    for h in ("9", "12", "15"):
        values = [row["branches"][h] for row in rows]
        output[h] = dict(successes=sum(v["success"] for v in values),
                         env_steps=sum(v["env_steps"] for v in values),
                         replans=sum(v["replans_after_shared_chunk"] for v in values),
                         model_seconds=sum(v["model_seconds"] for v in values))
    return output


def analyze(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    validation = json.loads((folder / "validation.json").read_text(encoding="utf-8"))
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert validation["passed"] and validation["identity"] == manifest["identity"]
    assert status["status"] == "complete" and summary["complete"]
    assert summary["identity"] == manifest["identity"]
    rows = summary["nodes"]
    meta = {row["node_id"]: row for row in manifest["nodes"]}
    assert set(meta) == {r["node_id"] for r in rows}
    features = {}
    audited = 0
    for row in rows:
        node_id = row["node_id"]
        base = folder / "nodes" / node_id
        assert sha256_file(base / "node.pt") == meta[node_id]["node_sha256"]
        node = torch.load(base / "node.pt", map_location="cpu", weights_only=False)
        assert fingerprint(node["anchor_obs"]) == node["anchor_obs_sha256"]
        assert fingerprint(node["policy"]["action"]) == node["plan_sha256"]
        assert node["features"]["predicted_x0"].shape == (3, 15, 7)
        plan = node["policy"]["action"][1:16].numpy().copy()
        plan[:, 6] = np.where(plan[:, 6] > 0, 1, -1)
        plan[:, :6] *= manifest["config"]["speed_factor"]
        for h in (9, 12, 15):
            result = json.loads((base / f"branch_h{h}.json").read_text(encoding="utf-8"))
            assert result["node_sha256"] == meta[node_id]["node_sha256"]
            assert result["anchor_verified"] and result["horizon"] == h and result["subsequent_horizon"] == 12
            assert len(result["trace"]) == result["env_steps"] <= node["remaining"]
            assert result["trace_sha256"] == fingerprint(result["trace"])
            assert result["replans_after_shared_chunk"] == (max(0, result["env_steps"] - h) + 11) // 12
            if not result["success"]:
                assert result["env_steps"] == node["remaining"]
            prefix = min(h, result["env_steps"])
            np.testing.assert_array_equal(np.array([x["action"] for x in result["trace"][:prefix]], dtype=plan.dtype), plan[:prefix])
            for field, value in row["branches"][str(h)].items():
                assert value == result[field]
            if h == 12:
                reference = json.loads((base / "reference.json").read_text(encoding="utf-8"))
                for field in ("success", "env_steps", "replans_after_shared_chunk", "trace_sha256"):
                    assert reference[field] == result[field], (node_id, field)
            audited += 1
        features[node_id] = json.loads((base / "features.json").read_text(encoding="utf-8"))["per_action"]
        for values in features[node_id].values():
            assert len(values) == 15 and np.isfinite(values).all()
        del node
    all_totals = totals(rows)
    for h, value in all_totals.items():
        for field in ("successes", "env_steps", "replans"):
            assert summary["by_horizon"][h][field] == value[field]

    pairs = {}
    for h in ("9", "15"):
        both = [r for r in rows if r["branches"][h]["success"] and r["branches"]["12"]["success"]]
        pairs[h] = dict(
            rescued=[r["node_id"] for r in rows if r["branches"][h]["success"] and not r["branches"]["12"]["success"]],
            broken=[r["node_id"] for r in rows if not r["branches"][h]["success"] and r["branches"]["12"]["success"]],
            both_success_count=len(both),
            env_steps_saved_when_both_success=sum(r["branches"]["12"]["env_steps"] - r["branches"][h]["env_steps"] for r in both),
            replans_saved_when_both_success=sum(r["branches"]["12"]["replans_after_shared_chunk"] - r["branches"][h]["replans_after_shared_chunk"] for r in both),
        )
    sensitivity = []
    for r in rows:
        values = list(r["branches"].values())
        successful = [v for v in values if v["success"]]
        large = bool(successful) and (
            max(v["env_steps"] for v in successful) - min(v["env_steps"] for v in successful) >= 12 or
            max(v["replans_after_shared_chunk"] for v in successful) - min(v["replans_after_shared_chunk"] for v in successful) >= 2)
        if len({v["success"] for v in values}) > 1 or large:
            sensitivity.append(r["node_id"])
    feature_stats = {}
    for name in next(iter(features.values())):
        means = np.array([np.mean(features[r["node_id"]][name]) for r in rows])
        feature_stats[name] = dict(min_median_max=np.quantile(means, [0, .5, 1]).tolist(),
                                   nonzero_nodes=int((means > 0).sum()),
                                   unique_label_group_medians={str(h): float(np.median([
                                       np.mean(features[r["node_id"]][name]) for r in rows if r["pareto_candidates"] == [h]]))
                                       for h in (9, 12, 15)})
    correlations = {}
    for h, segment in (("9", slice(9, 12)), ("15", slice(12, 15))):
        both = [r for r in rows if r["branches"][h]["success"] and r["branches"]["12"]["success"]]
        outcome = [r["branches"]["12"]["env_steps"] - r["branches"][h]["env_steps"] for r in both]
        correlations[h] = {field: spearman([np.mean(features[r["node_id"]][field][segment]) for r in both], outcome)
                           for field in ("translation_change", "rotation_change", "gripper_change", "clipped_fraction")}
    sequences = sorted({r["sequence_index"] for r in meta.values()})
    result = dict(
        run_dir=str(folder), identity=manifest["identity"], audit_passed=True, audited_branches=audited,
        reference12_matches=len(rows), node_count=len(rows), source_sequence_count=len(sequences),
        tasks=dict(Counter(r["task"] for r in rows)), phases=dict(Counter(r["task_step"] for r in rows)),
        elapsed_minutes=(datetime.fromisoformat(status["finished"]) - datetime.fromisoformat(status["started"])).total_seconds()/60,
        totals=all_totals, paired_vs12=pairs,
        pareto_sets={",".join(map(str, k)): v for k, v in Counter(tuple(r["pareto_candidates"]) for r in rows).items()},
        larger_margin_nodes=sensitivity,
        larger_margin_source_sequences=sorted({meta[node_id]["sequence_index"] for node_id in sensitivity}),
        margin_definition="success differs OR successful candidates differ by >=12 env steps or >=2 replans; descriptive sensitivity check, not a validated training threshold",
        leave_one_sequence_out_totals={str(seq): totals([r for r in rows if meta[r["node_id"]]["sequence_index"] != seq]) for seq in sequences},
        feature_stats=feature_stats, descriptive_tail_spearman_vs_step_gain=correlations,
        caution="Only 10 source trajectories with 3 correlated nodes each, one fixed future sampling stream per node; exact-repeat validation does not measure robustness to new streams. No predictive model was trained or validated.",
    )
    save_json(folder / "analysis.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, default=None)
    args = parser.parse_args()
    folder = args.run_dir or Path(json.loads((HERE / "node_runs/latest_run.json").read_text(encoding="utf-8"))["output_dir"])
    result = analyze(folder)
    print(json.dumps({key: result[key] for key in ("audit_passed", "audited_branches", "node_count", "source_sequence_count", "totals", "paired_vs12", "larger_margin_nodes", "larger_margin_source_sequences")}, ensure_ascii=False, indent=2))
    print(f"Analysis saved: {folder / 'analysis.json'}")


if __name__ == "__main__":
    main()
