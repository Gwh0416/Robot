# 用途：只读复核完整闭环与节点配对结果，重算指标、场景 bootstrap 和保存模型的离线预测。
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from experiments.denoising_horizon.node_io import fingerprint, save_json, sha256_file
from experiments.horizon_dataset.run_dataset import read, ROOT
from experiments.horizon_dataset.selection import key
from experiments.horizon_repeats.results import checked_result, branch_path, totals
from experiments.multimodal_horizon.selector import load_nodes, choices, HORIZONS


def analyze(output):
    experiment, saved, summary = [read(output / f) for f in ("experiment.json", "closed_loop.json", "summary.json")]
    cfg = experiment["config"]
    cache = torch.load(cfg["sequence_cache"], map_location="cpu", weights_only=False)
    assert len(cache) == 1000 and experiment["closed_indices"] == list(range(1000))
    assert hashlib.sha256(json.dumps(cache).encode()).hexdigest() == saved["sequences_sha256"] == cfg["sequences_sha256"]
    selector_sha = sha256_file(output / "selector.joblib")
    assert selector_sha == saved["selector_sha256"]
    assert sha256_file(cfg["ckpt_path"]) == cfg["ckpt_sha256"]
    assert saved["experiment_identity"] == experiment["identity"]
    result = dict(run=str(output), selector_sha256=selector_sha, closed={}, paired={}, audit={})
    all_rows = {}
    for mode in ("fixed12", "state_action"):
        rows = [read(output / "closed" / f"{i:04d}_{mode}.json") for i in range(1000)]
        all_rows[mode] = rows
        for i, row in enumerate(rows):
            assert (row["index"], row["mode"], row["scene"]) == (i, mode, key(cache[i][0]))
            assert row["identity"] == key((experiment["identity"], selector_sha, i, mode))
            assert row["predictions"] == sum(row["horizons"].values())
            assert set(row["horizons"]) <= {"9", "12", "15"} and 0 <= row["completed"] <= 5
            assert 0 < row["times"]["steps"] <= min(5, row["completed"] + 1) * cfg["closed_ep_len"]
        length = np.array([r["completed"] for r in rows])
        histogram = Counter()
        for row in rows:
            histogram.update(row["horizons"])
        values = dict(sequences=len(rows), scenes=len({r["scene"] for r in rows}), avg_len=float(length.mean()),
                      sr5=float((length == 5).mean()), predictions=sum(histogram.values()), chosen=dict(histogram),
                      env_steps=sum(r["times"]["steps"] for r in rows))
        assert values == saved[mode]
        result["closed"][mode] = dict(values, success_at_least=[float((length >= j).mean()) for j in range(1, 6)],
                                      worker_counts=dict(Counter(str(r.get("num_workers", 1)) for r in rows)),
                                      model_seconds=sum(r["times"]["model"] for r in rows))
    fixed, adaptive = all_rows["fixed12"], all_rows["state_action"]
    a, b = [np.array([r["completed"] for r in rows]) for rows in (fixed, adaptive)]
    delta = b - a
    result["paired"] = dict(better=int((delta > 0).sum()), worse=int((delta < 0).sum()), equal=int((delta == 0).sum()),
                            gained_tasks=int(delta[delta > 0].sum()), lost_tasks=int(-delta[delta < 0].sum()),
                            rescued_sr5=int(((a < 5) & (b == 5)).sum()), broken_sr5=int(((a == 5) & (b < 5)).sum()))
    for name, mask in (("both_sr5", (a == 5) & (b == 5)), ("equal_length", a == b)):
        result[name] = dict(sequences=int(mask.sum()))
        for mode, rows in all_rows.items():
            result[name][mode] = dict(predictions=sum(r["predictions"] for r, yes in zip(rows, mask) if yes),
                                      steps=sum(r["times"]["steps"] for r, yes in zip(rows, mask) if yes))
    groups = {}
    for i, (initial, _) in enumerate(cache):
        groups.setdefault(key(initial), []).append(i)
    group_sums = np.array([[delta[ids].sum(), ((b[ids] == 5).astype(float) - (a[ids] == 5)).sum(), len(ids)]
                          for ids in groups.values()])
    rng = np.random.default_rng(20261104)
    bootstrap = group_sums[rng.integers(0, len(groups), (20000, len(groups)))].sum(1)
    result["cluster_bootstrap"] = dict(seed=20261104, repeats=20000, groups=len(groups),
                                       difference95=np.quantile(bootstrap[:, :2] / bootstrap[:, 2, None], [.025, .975], axis=0).tolist(),
                                       columns=["avg_len", "sr5"], scope="paired initial-scene resampling, current inference seed only")
    old_file = next((ROOT / "experiments/stage_horizon_diagnostics/results").glob("*fixed12_n1000*.json"))
    old = read(old_file)
    assert all(old["results"][str(i)] == int(a[i]) for i in range(1000))
    result["audit"]["baseline_matches_all_previous_sequences"] = True

    rows, vectors = load_nodes(output)
    source, repeated = [read(output / f) for f in ("source/manifest.json", "repeats/manifest.json")]
    assert summary["complete"] and len(rows) == cfg["num_nodes"] == 450
    assert source["nodes"] == repeated["nodes"]
    assert sha256_file(output / "source/manifest.json") == repeated["config"]["source_manifest_sha256"]
    for name in ("source", "repeats"):
        assert read(output / name / "validation.json")["passed"]
    branches = 0
    for row in rows:
        stream_states, prefix = [], None
        values = {h: [] for h in HORIZONS}
        for repeat in range(cfg["repeats"]):
            states = set()
            for h in HORIZONS:
                value = checked_result(branch_path(output / "repeats", row["node_id"], repeat, int(h)), repeated, row, repeat, int(h))
                states.add(value["rng_proof"]["future_generator_sha256"])
                current = fingerprint(value["trace"][:9])
                assert prefix is None or prefix == current
                prefix = current
                values[h].append(value)
                branches += 1
            assert len(states) == 1
            stream_states.append(next(iter(states)))
        assert len(set(stream_states)) == cfg["repeats"]
        for h in HORIZONS:
            assert totals(values[h]) == row["by_horizon"][str(h)]
    assert branches == 4050 == summary["completed_branches"]
    print(f"Verified {len(rows)} node hashes and {branches} branch traces", flush=True)
    train = [i for i, r in enumerate(rows) if r["split"] == "train"]
    held = [i for i, r in enumerate(rows) if r["split"] == "validation"]
    assert not ({rows[i]["recording"] for i in train} & {rows[i]["recording"] for i in held})
    assert not ({rows[i]["initial_key"] for i in train} & {rows[i]["initial_key"] for i in held})
    for name, expected in cfg["training_files"].items():
        assert sha256_file(Path(cfg["collection_dir"]) / name) == expected
    result["audit"].update(node_hashes=len(rows), paired_branches=branches, closed_cases=2000,
                           recording_split_disjoint=True, training_source=cfg["collection_dir"])
    result["offline"] = read(output / "selector_report.json")
    result["offline"]["training_fixed12"] = {k: sum(rows[i]["by_horizon"]["12"][k] for i in train)
                                              for k in ("branches", "successes", "env_steps", "replans")}
    selector = joblib.load(output / "selector.joblib")
    with threadpool_limits(limits=1):
        scores = selector["model"].predict(np.asarray(vectors)[held])
    selected = choices(scores, selector["margin"])
    predictions = {r["node"]: r for r in read(output / "node_predictions.json") if r["model"] == "state_action"}
    for i, score, choice in zip(held, scores, selected):
        row = predictions[rows[i]["node_id"]]
        np.testing.assert_allclose(row["predicted_advantages"], score, rtol=1e-6, atol=1e-7)
        assert row["selected"] == HORIZONS[choice]
    result["label_signal"] = {}
    for name, ids in (("train", train), ("validation", held)):
        successes = np.array([[rows[i]["by_horizon"][str(h)]["successes"] for h in HORIZONS] for i in ids])
        result["label_signal"][name] = dict(nodes=len(ids), success_counts_tied=int((np.ptp(successes, axis=1) == 0).sum()),
                                           all_nine_branches_successful=int((successes == 3).all(axis=1).sum()))
    switches = Counter()
    for i in held:
        row = rows[i]
        h = predictions[row["node_id"]]["selected"]
        if h == 12:
            continue
        base, selected = row["by_horizon"]["12"], row["by_horizon"][str(h)]
        gain = (selected["successes"] - base["successes"]
                - .05 * (selected["replans"] - base["replans"]) / np.ceil(row["remaining"] / 12)) / 3
        switches["switched"] += 1
        switches["positive_utility"] += int(gain > 1e-12)
        switches["negative_utility"] += int(gain < -1e-12)
        switches["equal_utility"] += int(abs(gain) <= 1e-12)
        switches["observed_gain_above_margin"] += int(gain > selector["margin"])
        switches["nodes_success_more"] += int(selected["successes"] > base["successes"])
        switches["nodes_success_less"] += int(selected["successes"] < base["successes"])
        switches["gained_successes"] += max(0, selected["successes"] - base["successes"])
        switches["lost_successes"] += max(0, base["successes"] - selected["successes"])
    result["label_signal"]["held_switches"] = dict(switches)
    model = selector["model"].steps[-1][1]
    pca = selector["model"].steps[0][1].named_transformers_["state"]
    result["model"] = dict(iterations=model.n_iter_, iteration_limit=model.max_iter, margin=selector["margin"],
                           pca_dimensions=pca.n_components_, pca_variance=float(pca.explained_variance_ratio_.sum()))
    save_json(output / "analysis_2026-11-04.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, default=ROOT / "experiments/multimodal_horizon/runs/nodes450_r3_a7348e6947")
    analyze(parser.parse_args().run_dir.resolve())
