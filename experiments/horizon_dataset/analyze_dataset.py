# 用途：离线审计150个新场景节点和1350分支，核对场景划分、收益重复性，并可做轻量特征验证。
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.denoising_horizon.node_io import fingerprint, save_json, sha256_file
from experiments.horizon_repeats.results import HORIZONS, branch_path, checked_result, paired, totals
from .selection import key, make_plan

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def analyze(output):
    experiment, source, repeated, summary, status = [read(output / name) for name in
        ("experiment.json", "source/manifest.json", "repeats/manifest.json", "summary.json", "status.json")]
    cfg = experiment["config"]
    assert status["status"] == "complete" and summary["complete"]
    assert key(dict(config=cfg, code=experiment["code_sha256"])) == experiment["identity"]
    assert source["identity"] == key((experiment["identity"], "new_scene_collection_v1"))
    assert repeated["identity"] == summary["identity"] == key((experiment["identity"], "future_repeats_v1"))
    assert source["nodes"] == repeated["nodes"]
    assert source["config"] == cfg
    assert sha256_file(output / "source/manifest.json") == repeated["config"]["source_manifest_sha256"]
    for relative, expected in experiment["code_sha256"].items():
        assert sha256_file(ROOT / relative.replace("\\", "/")) == expected, relative
    old = Path(cfg["exclude_run"])
    assert sha256_file(old / "manifest.json") == cfg["excluded_manifest_sha256"]
    sequences = torch.load(cfg["sequence_cache"], map_location="cpu", weights_only=False)
    assert hashlib.sha256(json.dumps(sequences).encode()).hexdigest() == cfg["sequences_sha256"]
    plan, exclusions = make_plan(sequences, read(old / "manifest.json"), cfg["selection_seed"], cfg["max_sequences"])
    assert plan == source["candidate_plan"] == experiment["candidate_plan"]
    assert key(plan) == cfg["candidate_plan_sha256"]
    assert exclusions == source["exclusions"]
    for directory, identity in (("source", source["identity"]), ("repeats", repeated["identity"])):
        validation = read(output / directory / "validation.json")
        assert validation["passed"] and validation["identity"] == identity
    lookup = {r["sequence_index"]: r for r in plan}
    summary_rows = {r["node_id"]: r for r in summary["nodes"]}
    all_groups, features, groups, audited = [], {}, {}, 0
    for row in source["nodes"]:
        node_id = row["node_id"]
        candidate = lookup[row["sequence_index"]]
        for field in ("initial_key", "sequence_key", "split"):
            assert row[field] == candidate[field]
        assert row["sequence_seed"] == (cfg["seed"] + row["sequence_index"]) % (2 ** 32)
        assert row["sequence_index"] not in exclusions["sequence_indices"] and row["initial_key"] not in exclusions["initial_keys"]
        path = output / "source/nodes" / node_id
        assert sha256_file(path / "node.pt") == row["node_sha256"]
        node = torch.load(path / "node.pt", map_location="cpu", weights_only=False)
        assert node["task"] == row["task"] and node["elapsed"] == row["task_step"]
        assert key(node["initial_state"]) == row["initial_key"]
        assert fingerprint(node["anchor_obs"]) == node["anchor_obs_sha256"]
        assert fingerprint(node["policy"]["action"]) == node["plan_sha256"]
        original_generator = fingerprint(node["policy"]["generator"])
        original_policy = fingerprint({k: v for k, v in node["policy"].items() if k != "generator"})
        original_rng = fingerprint(node["rng"])
        plan_actions = node["policy"]["action"][1:16].numpy().copy()
        plan_actions[:, 6] = np.where(plan_actions[:, 6] > 0, 1, -1)
        plan_actions[:, :6] *= cfg["speed_factor"]
        features[node_id] = read(path / "features.json")["per_action"]
        assert features[node_id] == node["features"]["per_action"]
        reference = read(path / "reference.json")
        assert reference["trace_sha256"] == fingerprint(reference["trace"])
        prefix = fingerprint(reference["trace"][:9])
        own, stream_states = [], []
        for repeat_index in range(cfg["repeats"]):
            group = {h: checked_result(branch_path(output / "repeats", node_id, repeat_index, h), repeated, row, repeat_index, h)
                     for h in HORIZONS}
            states = {v["rng_proof"]["future_generator_sha256"] for v in group.values()}
            assert len(states) == 1
            stream_states.append(next(iter(states)))
            for h, value in group.items():
                proof = value["rng_proof"]
                assert proof["original_generator_sha256"] == original_generator
                assert proof["future_generator_sha256"] != original_generator
                assert proof["preserved_policy_sha256"] == original_policy
                assert proof["preserved_global_env_rng_sha256"] == original_rng
                count = min(h, value["env_steps"])
                np.testing.assert_array_equal(np.array([v["action"] for v in value["trace"][:count]], dtype=plan_actions.dtype), plan_actions[:count])
                assert fingerprint(value["trace"][:9]) == prefix
                audited += 1
            own.append((repeat_index, group)); all_groups.append((row, repeat_index, group))
        assert len(set(stream_states)) == cfg["repeats"]
        for h in HORIZONS:
            assert totals([g[h] for _, g in own]) == summary_rows[node_id]["by_horizon"][str(h)]
        for h in (9, 15):
            assert paired(own, h) == summary_rows[node_id]["paired_vs12"][str(h)]
        groups[node_id] = own
        del node
    assert audited == summary["completed_branches"] == summary["expected_branches"] == cfg["num_nodes"]*cfg["repeats"]*3
    for h in HORIZONS:
        assert totals([g[h] for _, _, g in all_groups]) == summary["by_horizon"][str(h)]
    for h in (9, 15):
        assert paired([(i, g) for _, i, g in all_groups], h) == summary["paired_vs12"][str(h)]
    assert summary["coverage"]["collected_nodes"] == len(source["nodes"])
    assert summary["coverage"]["initial_scenes"] == len({r["initial_key"] for r in source["nodes"]})
    assert summary["coverage"]["source_sequences"] == len({r["sequence_index"] for r in source["nodes"]})
    assert summary["coverage"]["phase_counts"] == {str(k): v for k, v in Counter(r["task_step"] for r in source["nodes"]).items()}
    splits = read(output / "splits.json")
    split_metrics = {}
    for split in ("train", "validation"):
        rows = [r for r in source["nodes"] if r["split"] == split]
        assert set(splits[split]["node_ids"]) == {r["node_id"] for r in rows}
        assert set(splits[split]["initial_keys"]) == {r["initial_key"] for r in rows}
        split_metrics[split] = dict(nodes=len(rows), scenes=len({r["initial_key"] for r in rows}),
                                   by_horizon={str(h): totals([g[h] for r, _, g in all_groups if r["split"] == split]) for h in HORIZONS})
    assert not (set(splits["train"]["initial_keys"]) & set(splits["validation"]["initial_keys"]))
    feature_stats = {}
    for field in next(iter(features.values())):
        values = [np.mean(f[field]) for f in features.values()]
        feature_stats[field] = dict(nonzero_nodes=int(sum(v > 0 for v in values)), min_median_max=np.quantile(values, [0, .5, 1]).tolist())
    comparisons = {}
    for h in (9, 15):
        both = [g for _, _, g in all_groups if g[h]["success"] and g[12]["success"]]
        comparisons[str(h)] = dict(paired_vs12={k: v for k, v in paired([(i, g) for _, i, g in all_groups], h).items() if k != "comparisons"},
                                  both_success_baseline=totals([g[12] for g in both]), both_success_candidate=totals([g[h] for g in both]))
    screen_nodes = set(summary["repeatability_screen"]["9"] + summary["repeatability_screen"]["15"])
    result = dict(audit_passed=True, experiment_identity=experiment["identity"], audited_branches=audited,
                  elapsed_minutes=(datetime.fromisoformat(status["finished"])-datetime.fromisoformat(status["started"])).total_seconds()/60,
                  coverage=summary["coverage"], by_horizon=summary["by_horizon"], split_metrics=split_metrics,
                  comparisons=comparisons, feature_stats=feature_stats, repeatability_screen=summary["repeatability_screen"],
                  screened_nodes=[r for r in summary["nodes"] if r["node_id"] in screen_nodes],
                  task_nets={task: {str(h): sum(g[h]["success"]-g[12]["success"] for r, _, g in all_groups if r["task"]==task)
                                    for h in (9, 15)} for task in sorted({r["task"] for r in source["nodes"]})})
    save_json(output / "analysis.json", result)
    return result, summary["nodes"], features, cfg["repeats"]


def main():
    parser = argparse.ArgumentParser(description="审计新轨迹数据；可选择运行CPU轻量离线特征验证")
    parser.add_argument("--run_dir", type=Path, default=None)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    output = args.run_dir or Path(read(HERE / "runs/latest_run.json")["output_dir"])
    result, rows, features, repeats = analyze(output)
    print(json.dumps({k: result[k] for k in ("audit_passed", "audited_branches", "elapsed_minutes", "by_horizon", "comparisons", "feature_stats", "task_nets")}, ensure_ascii=False, indent=2), flush=True)
    if args.probe:
        from .selector_probe import probe
        prediction = probe(output, rows, features, repeats)
        print("PROBE", json.dumps(dict(baselines=prediction["baselines"], models={k: {field: v[field] for field in ("selected_by_train_group_cv", "train_oof", "validation")} for k, v in prediction["models"].items()}, oracle=prediction["hindsight_node_oracle"]), ensure_ascii=False, indent=2), flush=True)
    print(f"Analysis saved: {output / 'analysis.json'}")


if __name__ == "__main__":
    main()
