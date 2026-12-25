"""Recompute the candidate-space report and inspect source-level replication."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.action_chunk_verifier.report import build_report, discovery_choice
from experiments.action_chunk_verifier.run import ROOT, check_result, read
from experiments.denoising_horizon.node_io import save_json, sha256_file
from experiments.horizon_dataset.selection import key


DEFAULT = ROOT / "experiments/action_chunk_verifier/runs/sources120_k2_210d0b624e"


def label_split(rows, low, high):
    native_success, alternative_success, rescued, broken, both_failed, both_succeeded = (0,) * 6
    nodes_with_disagreement = set()
    all_failed_nodes = 0
    direct_disagreements = 0
    for value in rows:
        trials = value["trials"][low:high]
        all_failed_nodes += int(not any(a["success"] or b["success"] for a, b in trials))
        for a, b in trials:
            y0, y1 = a["success"], b["success"]
            native_success += y0
            alternative_success += y1
            both_failed += not y0 and not y1
            both_succeeded += y0 and y1
            rescued += not y0 and y1
            broken += y0 and not y1
            if y0 != y1:
                nodes_with_disagreement.add(value["row"]["source_id"])
                direct_disagreements += int(min(a["later_predictions"], b["later_predictions"]) == 0)
    return dict(nodes=len(rows), pairs=len(rows) * (high - low), native_success=native_success,
                alternative_success=alternative_success, rescue=rescued, break_success=broken,
                both_failed=both_failed, both_success=both_succeeded,
                all_failed_nodes=all_failed_nodes, nodes_with_disagreement=len(nodes_with_disagreement),
                discordant_pairs_with_success_before_replanning=direct_disagreements)


def source_detail(value, discovery):
    record = {}
    for name, pairs in (("discovery", value["trials"][:discovery]),
                        ("confirmation", value["trials"][discovery:])):
        record[name] = dict(
            successes=[sum(r[c]["success"] for r in pairs) for c in (0, 1)],
            discordances=sum(a["success"] != b["success"] for a, b in pairs),
            native_steps=[a["env_steps"] for a, _ in pairs],
            alternative_steps=[b["env_steps"] for _, b in pairs],
        )
        record[name]["delta"] = record[name]["successes"][1] - record[name]["successes"][0]
    return dict(**{k: value["row"][k] for k in ("source_id", "split", "phase", "task", "recording")},
                chosen_on_discovery=discovery_choice(value, discovery), **record)


def audit(output):
    manifest = read(output / "manifest.json")
    cfg = manifest["config"]
    saved = read(output / "report.json")
    if cfg["smoke"] or cfg["candidates"] != 2:
        raise ValueError("This audit expects a completed formal K=2 feasibility run")
    if key({k: v for k, v in manifest.items() if k != "identity"}) != manifest["identity"]:
        raise ValueError("Manifest identity mismatch")
    for name, digest in manifest["code_and_protocol_sha256"].items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError(f"Source dependency changed: {name}")
    if sha256_file(cfg["ckpt_path"]) != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint identity mismatch")

    planned = manifest["sources"]
    if len({r["frame"] for r in planned}) != len(planned):
        raise ValueError("Source frame reused")
    recordings = {s: {r["recording"] for r in planned if r["split"] == s} for s in ("train", "held")}
    if recordings["train"] & recordings["held"]:
        raise ValueError("Recording leaked across splits")
    files = {p.stem: p for p in (output / "sources").glob("*.json")}
    if set(files) != {r["source_id"] for r in planned}:
        raise ValueError("Missing or extra source results")
    outputs, source_hashes, seed_hashes = [], {}, set()
    for row in planned:
        path = files[row["source_id"]]
        frame = Path(cfg["collection_dir"]) / f"episode_{row['frame']:07d}.npz"
        if sha256_file(frame) != row["frame_sha256"]:
            raise ValueError(f"Source frame no longer matches: {frame}")
        value = read(path)
        check_result(value, row, manifest)
        if value["status"] == "complete":
            if len(value["prefix_actions"]) != row["phase"] or len(value["history"]) != min(12, row["phase"]):
                raise ValueError(f"Unexpected history length: {path}")
            if (value["previous_plan"] is None) != (row["phase"] == 0):
                raise ValueError(f"Unexpected previous plan: {path}")
            for pair in value["trials"]:
                digest = pair[0]["future_rng_sha256"]
                if digest in seed_hashes:
                    raise ValueError("Continuation random stream unexpectedly reused")
                seed_hashes.add(digest)
        outputs.append(value)
        source_hashes[row["source_id"]] = sha256_file(path)
    recomputed = build_report(manifest, outputs)
    ignored = {"current_invocation_seconds", "candidate_diversity"}
    if ({k: v for k, v in recomputed.items() if k not in ignored}
            != {k: v for k, v in saved.items() if k not in ignored}):
        raise ValueError("Saved report differs from source records")
    for field, value in recomputed["candidate_diversity"].items():
        recorded = saved["candidate_diversity"][field]
        if field.endswith("_rmse"):
            # The live report uses float32 plans; deserialized JSON lists become float64 arrays.
            np.testing.assert_allclose(value, recorded, rtol=1e-6, atol=1e-9)
        elif value != recorded:
            raise ValueError(f"Saved diversity field differs: {field}")

    nodes = [v for v in outputs if v["status"] == "complete"]
    discover = cfg["discovery_repeats"]
    end = discover + cfg["confirmation_repeats"]
    scopes = {"all": nodes}
    scopes.update({s: [v for v in nodes if v["row"]["split"] == s] for s in recordings})
    scopes.update({f"step{p}": [v for v in nodes if v["row"]["phase"] == p] for p in sorted({r["phase"] for r in planned})})
    detail = [source_detail(v, discover) for v in nodes]
    confirmed = [v for v in detail if v["confirmation"]["discordances"]]
    selected = [v for v in detail if v["chosen_on_discovery"]]
    actual = recomputed["confirmation_groups"]["all"]["confirmation"]
    relative_counts = {
        name: dict(extra_proposals_at_anchor=values["trials"],
                   both_success_mean_steps_delta=values["both_success_env_steps_delta"] / values["both_success"],
                   generated_chunks_if_both_sampled=2 * values["trials"] + values["later_predictions"])
        for name, values in actual.items() if name != "native" and values["both_success"]
    }
    native_chunks = actual["native"]["trials"] + actual["native"]["later_predictions"]
    audit_report = dict(identity=manifest["identity"], checkpoint_sha256=manifest["checkpoint_sha256"],
                        report_sha256=sha256_file(output / "report.json"), source_sha256=source_hashes,
                        completed_branches=sum(len(pair) for v in nodes for pair in v["trials"]),
                        distinct_continuation_streams=len(seed_hashes),
                        groups={name: dict(discovery=label_split(v, 0, discover),
                                           confirmation=label_split(v, discover, end)) for name, v in scopes.items()},
                        changes=[v for v in detail if v["discovery"]["discordances"] or v["confirmation"]["discordances"]],
                        selected_on_discovery=selected,
                        confirmation_delta_histogram=Counter(v["confirmation"]["delta"] for v in detail),
                        selected_on_confirmation_hindsight_net_success=sum(max(0, v["confirmation"]["delta"]) for v in detail),
                        confirmation_discordant_sources=len(confirmed),
                        confirmation_discordant_recordings=len({v["recording"] for v in confirmed}),
                        native_generated_chunks=native_chunks, generated_chunk_comparison=relative_counts,
                        wall_seconds=saved["current_invocation_seconds"])
    return audit_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = audit(args.run_dir)
    target = args.run_dir / "analysis_2026-11-21.json"
    save_json(target, result)
    print(f"[verified] {len(result['source_sha256'])} sources, {result['completed_branches']} branches, {result['distinct_continuation_streams']} continuation streams")
    print(f"[audit] {target.resolve()}")


if __name__ == "__main__":
    main()
