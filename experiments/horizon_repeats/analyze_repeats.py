# 用途：只读审计450个重复分支与源动作块，分析跨随机流收益、来源集中度及去噪特征，不运行推理或训练。
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import torch

from experiments.denoising_horizon.node_io import fingerprint, save_json, sha256_file
from .results import HORIZONS, branch_path, checked_result, paired, totals

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rank(values):
    values = np.asarray(values)
    return np.array([(values < v).sum() + ((values == v).sum() - 1) / 2 for v in values])


def spearman(first, second):
    a, b = rank(first), rank(second)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None


def analyze(folder):
    manifest, summary, status, validation = [read(folder / name) for name in
                                            ("manifest.json", "summary.json", "status.json", "validation.json")]
    assert status["status"] == "complete" and summary["complete"] and validation["passed"]
    assert summary["identity"] == validation["identity"] == manifest["identity"]
    source = Path(manifest["config"]["source_dir"])
    assert sha256_file(source / "manifest.json") == manifest["config"]["source_manifest_sha256"]
    source_manifest = read(source / "manifest.json")
    assert source_manifest["identity"] == manifest["source_identity"]
    for mapping in (manifest["code_sha256"], manifest["source_code_sha256"]):
        for relative, expected in mapping.items():
            assert sha256_file(ROOT / relative.replace("\\", "/")) == expected, relative

    groups, features, node_rows, audited = [], {}, {}, 0
    summary_rows = {r["node_id"]: r for r in summary["nodes"]}
    for row in manifest["nodes"]:
        node_id = row["node_id"]
        path = source / "nodes" / node_id
        assert sha256_file(path / "node.pt") == row["node_sha256"]
        node = torch.load(path / "node.pt", map_location="cpu", weights_only=False)
        assert fingerprint(node["anchor_obs"]) == node["anchor_obs_sha256"]
        assert fingerprint(node["policy"]["action"]) == node["plan_sha256"]
        original_generator = fingerprint(node["policy"]["generator"])
        original_policy = fingerprint({k: v for k, v in node["policy"].items() if k != "generator"})
        original_rng = fingerprint(node["rng"])
        plan = node["policy"]["action"][1:16].numpy().copy()
        plan[:, 6] = np.where(plan[:, 6] > 0, 1, -1)
        plan[:, :6] *= manifest["config"]["speed_factor"]
        features[node_id] = read(path / "features.json")["per_action"]
        assert features[node_id] == node["features"]["per_action"]
        reference = read(path / "reference.json")
        reference_prefix = fingerprint(reference["trace"][:9])
        own, stream_states = [], []
        for repeat_index in range(manifest["config"]["repeats"]):
            group = {h: checked_result(branch_path(folder, node_id, repeat_index, h), manifest, row, repeat_index, h)
                     for h in HORIZONS}
            stream_state = {v["rng_proof"]["future_generator_sha256"] for v in group.values()}
            assert len(stream_state) == 1
            stream_states.append(next(iter(stream_state)))
            for h, value in group.items():
                proof = value["rng_proof"]
                assert proof["original_generator_sha256"] == original_generator
                assert proof["future_generator_sha256"] != original_generator
                assert proof["preserved_policy_sha256"] == original_policy
                assert proof["preserved_global_env_rng_sha256"] == original_rng
                count = min(h, value["env_steps"])
                np.testing.assert_array_equal(np.array([v["action"] for v in value["trace"][:count]], dtype=plan.dtype), plan[:count])
                assert fingerprint(value["trace"][:9]) == reference_prefix
                audited += 1
            own.append((repeat_index, group))
            groups.append((row, repeat_index, group))
        assert len(set(stream_states)) == manifest["config"]["repeats"]
        for h in HORIZONS:
            assert totals([g[h] for _, g in own]) == summary_rows[node_id]["by_horizon"][str(h)]
        for h in (9, 15):
            assert paired(own, h) == summary_rows[node_id]["paired_vs12"][str(h)]
        node_rows[node_id] = own
        del node
    assert audited == summary["completed_branches"] == summary["expected_branches"] == len(manifest["nodes"]) * manifest["config"]["repeats"] * 3
    for h in HORIZONS:
        assert totals([g[h] for _, _, g in groups]) == summary["by_horizon"][str(h)]
    comparisons = {}
    correlations = {}
    for h, segment in ((9, slice(9, 12)), (15, slice(12, 15))):
        same_success = [(row, i, g) for row, i, g in groups if g[h]["success"] and g[12]["success"]]
        differences = [g[12]["env_steps"] - g[h]["env_steps"] for _, _, g in same_success]
        plan_differences = [g[12]["replans_after_shared_chunk"] - g[h]["replans_after_shared_chunk"] for _, _, g in same_success]
        candidate, baseline = totals([g[h] for _, _, g in same_success]), totals([g[12] for _, _, g in same_success])
        paired_summary = paired([(i, g) for _, i, g in groups], h)
        assert paired_summary == summary["paired_vs12"][str(h)]
        comparisons[str(h)] = dict(
            paired_vs12={k: v for k, v in paired_summary.items() if k != "comparisons"},
            both_success_baseline=baseline, both_success_candidate=candidate,
            both_success_step_gain_signs=dict(Counter("saved" if x > 0 else "same" if x == 0 else "extra" for x in differences)),
            both_success_median_replans_saved=float(np.median(plan_differences)),
            all_repeats_both_success_nodes=[r["node_id"] for r in summary["nodes"] if r["paired_vs12"][str(h)]["both_success"] == manifest["config"]["repeats"]],
            rescued_nodes={r["node_id"]: r["paired_vs12"][str(h)]["rescued"] for r in summary["nodes"] if r["paired_vs12"][str(h)]["rescued"]},
            broken_nodes={r["node_id"]: r["paired_vs12"][str(h)]["broken"] for r in summary["nodes"] if r["paired_vs12"][str(h)]["broken"]})
        rows = [r for r in summary["nodes"] if r["paired_vs12"][str(h)]["both_success"] == manifest["config"]["repeats"]]
        steps = [r["paired_vs12"][str(h)]["env_steps_saved_when_both_success"] / manifest["config"]["repeats"] for r in rows]
        replans = [r["paired_vs12"][str(h)]["replans_saved_when_both_success"] / manifest["config"]["repeats"] for r in rows]
        correlations[str(h)] = dict(node_count=len(rows), fields={field: dict(
            step_gain=spearman([np.mean(features[r["node_id"]][field][segment]) for r in rows], steps),
            replan_gain=spearman([np.mean(features[r["node_id"]][field][segment]) for r in rows], replans))
            for field in ("translation_change", "rotation_change", "gripper_change", "clipped_fraction")})
    original_summary = read(source / "summary.json")
    original_rows = {r["node_id"]: r for r in original_summary["nodes"]}
    screen = summary["repeatability_screen"]
    screen_nodes = set(screen["9"] + screen["15"])
    all_success_nodes = [r["node_id"] for r in summary["nodes"] if all(r["by_horizon"][str(h)]["successes"] == manifest["config"]["repeats"] for h in HORIZONS)]
    result = dict(
        identity=manifest["identity"], audit_passed=True, audited_branches=audited,
        audited_source_nodes=len(manifest["nodes"]), source_sequences=summary["source_sequences"],
        elapsed_minutes=(datetime.fromisoformat(status["finished"]) - datetime.fromisoformat(status["started"])).total_seconds()/60,
        by_horizon=summary["by_horizon"], excluding_source_sequence0=summary["excluding_source_sequence0"],
        comparisons=comparisons, repeatability_screen=screen,
        screened_source_sequences=sorted({r["sequence_index"] for r in manifest["nodes"] if r["node_id"] in screen_nodes}),
        all_repeats_all_horizons_succeed_nodes=all_success_nodes,
        nodes_with_any_failure=[r["node_id"] for r in summary["nodes"] if r["node_id"] not in all_success_nodes],
        original_all_failed_nodes_now_with_success=[r["node_id"] for r in summary["nodes"] if not original_rows[r["node_id"]]["any_success"] and any(r["by_horizon"][str(h)]["successes"] for h in HORIZONS)],
        exploratory_feature_correlations=correlations,
        gripper_sign_flip_nonzero_nodes=sum(any(v > 0 for v in f["gripper_sign_flips"]) for f in features.values()),
        caution="30 unchanged states/action chunks, 10 source trajectories, 5 future streams each. Screening and correlations are exploratory; no new predictive model or benchmark improvement established.")
    save_json(folder / "analysis.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="审计并分析已完成的重复实验，不执行推理或训练")
    parser.add_argument("--run_dir", type=Path, default=None)
    args = parser.parse_args()
    folder = args.run_dir or Path(read(HERE / "runs/latest_run.json")["output_dir"])
    result = analyze(folder)
    print(json.dumps({key: result[key] for key in ("audit_passed", "audited_branches", "elapsed_minutes", "by_horizon", "repeatability_screen", "screened_source_sequences", "comparisons")}, ensure_ascii=False, indent=2))
    print(f"Analysis saved: {folder / 'analysis.json'}")


if __name__ == "__main__":
    main()
