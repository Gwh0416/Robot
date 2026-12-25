"""Recompute the failure-replay report from the saved screening and branch records."""
import argparse
from collections import Counter
from pathlib import Path

from experiments.action_chunk_verifier.failure_replay.run import HERE, verify_branch
from experiments.action_chunk_verifier.failure_replay.screening import select_anchors
from experiments.action_chunk_verifier.focused.report import metrics
from experiments.action_chunk_verifier.run import ROOT, check_result, read
from experiments.denoising_horizon.node_io import save_json, sha256_file
from experiments.horizon_dataset.selection import key


DEFAULT = HERE / "runs/failure_k2k4_a235518a4d"


def check_identity(value):
    if value["identity"] != key({k: v for k, v in value.items() if k != "identity"}):
        raise ValueError("Manifest identity differs")


def index_json(path):
    return {p.stem: p for p in path.glob("*.json")}


def describe_node(value, discovery):
    row = value["row"]
    trials = [[v["success"] for v in pair] for pair in value["trials"]]
    d = [sum(c) for c in zip(*trials[:discovery])]
    c = [sum(c) for c in zip(*trials[discovery:])]
    k2 = max(range(2), key=d.__getitem__)
    k4 = max(range(4), key=d.__getitem__)
    return dict(source_id=row["source_id"], split=row["split"], group=row["group"], recording=row["recording"],
                task=row["task"], phase=row["phase"], discovery=d, confirmation=c,
                k2_choice=k2, k4_choice=k4, k2_delta_vs_native=c[k2] - c[0], k4_delta_vs_native=c[k4] - c[0],
                k4_delta_vs_k2=c[k4] - c[k2],
                k4_additional_posthoc_rescues=sum(not any(pair[:2]) and any(pair[2:]) for pair in trials[discovery:]),
                confirmation_trials=trials[discovery:])


def describe_group(rows, summaries, trials):
    k4_selected = Counter()
    for rec in summaries:
        if rec["k4_choice"] != 0:
            delta = rec["k4_delta_vs_native"]
            k4_selected["positive" if delta > 0 else "negative" if delta < 0 else "tied"] += 1
    return dict(phase_counts=dict(Counter(r["phase"] for r in summaries)),
                candidate_success=[sum(rec["confirmation"][c] for rec in summaries) for c in range(4)],
                all_fail_all_six_nodes=sum(not any(rec["discovery"]) and not any(rec["confirmation"]) for rec in summaries),
                native_failure_in_all_confirmation_nodes=sum(rec["confirmation"][0] == 0 for rec in summaries),
                native_success_in_all_confirmation_nodes=sum(rec["confirmation"][0] == trials for rec in summaries),
                k4_switch_vs_native_confirmed=dict(k4_selected),
                k4_hindsight_fixed_candidate_gain=sum(max(rec["confirmation"]) - rec["confirmation"][0] for rec in summaries),
                k4_hindsight_fixed_candidate_positive_nodes=sum(max(rec["confirmation"]) > rec["confirmation"][0] for rec in summaries),
                native_screen_matched_controls=sum("matched_to" in v["row"] for v in rows))


def audit(output):
    manifest = read(output / "manifest.json")
    branch = read(output / "branch_manifest.json")
    coverage = read(output / "screen_summary.json")
    report = read(output / "report.json")
    check_identity(manifest)
    check_identity(branch)
    cfg = manifest["config"]
    if (cfg["smoke"] or report["status"] != "complete" or report["identity"] != manifest["identity"]
            or branch["identity"] != report["branch_identity"] or branch["plan_identity"] != manifest["identity"]
            or coverage != report["coverage"] or not coverage["ready_for_branches"] or branch["config"] != cfg):
        raise ValueError("Expected a matching complete failure-replay run")
    for name, digest in manifest["code_sha256"].items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError(f"Code changed: {name}")
    if sha256_file(cfg["ckpt_path"]) != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed")

    screen_files = index_json(output / "screen")
    sources = manifest["sources"]
    if set(screen_files) != {row["source_id"] for row in sources}:
        raise ValueError("Screening coverage differs from the plan")
    native = dict(config=dict(cfg, candidates=1), identity=manifest["protocol_identity"])
    screened = {}
    for row in sources:
        name = row["source_id"]
        frame = Path(cfg["collection_dir"]) / f"episode_{row['frame']:07d}.npz"
        if sha256_file(frame) != row["frame_sha256"]:
            raise ValueError(f"Input frame changed: {frame}")
        result = read(screen_files[name])
        check_result(result, dict(row, future_seeds=[None], alternative_seeds=[], pilot=False), native)
        screened[name] = result

    selected, counts = select_anchors(sources, screened, manifest["quotas"])
    if selected != coverage["selected"] or counts != coverage["counts"]:
        raise ValueError("Saved selection cannot be reconstructed")
    branch_files = index_json(output / "sources")
    if set(branch_files) != {row["source_id"] for row in selected}:
        raise ValueError("Branch coverage differs from selected anchors")
    outputs, future_hashes = [], set()
    for row, selection in zip(branch["sources"], selected, strict=True):
        name = row["source_id"]
        if any(row[k] != v for k, v in selection.items()) or sha256_file(screen_files[name]) != row["screen_sha256"]:
            raise ValueError(f"Committed selection or screening hash changed: {name}")
        value = read(branch_files[name])
        verify_branch(value, row, branch, screened[name])
        if row["pilot"] and value["validation"]["native_replay"]["trace_sha256"] != screened[name]["trials"][0][0]["trace_sha256"]:
            raise ValueError(f"Pilot native trace differs from screening: {name}")
        for pair in value["trials"]:
            digest = pair[0]["future_rng_sha256"]
            if digest in future_hashes:
                raise ValueError("Future stream reused across nodes")
            future_hashes.add(digest)
        outputs.append(value)

    groups = {"all": outputs}
    for split in ("train", "held"):
        for group in ("failure", "control"):
            groups[f"{split}/{group}"] = [v for v in outputs if (v["row"]["split"], v["row"]["group"]) == (split, group)]
    discovery, confirmation = cfg["discovery_repeats"], cfg["confirmation_repeats"]
    if report["groups"] != {name: metrics(rows, discovery) for name, rows in groups.items()}:
        raise ValueError("Saved aggregates differ from branch results")
    branch_count = sum(len(pair) for v in outputs for pair in v["trials"])
    if report["completed_nodes"] != len(outputs) or report["completed_branches"] != branch_count:
        raise ValueError("Incorrect report counts")
    details = {name: [describe_node(row, discovery) for row in rows] for name, rows in groups.items()}
    return dict(identity=manifest["identity"], report_sha256=sha256_file(output / "report.json"),
                screened=len(screened), nodes=len(outputs), branches=branch_count, continuation_streams=len(future_hashes),
                verified_pilots=sum(bool(v["row"]["pilot"]) for v in outputs),
                diagnostics={name: describe_group(rows, details[name], confirmation) for name, rows in groups.items()},
                nodes_detail=details["all"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = audit(args.run_dir)
    target = args.run_dir / "analysis_2026-11-27.json"
    save_json(target, result)
    print(f"[verified] {result['screened']} sources, {result['nodes']} anchors, {result['branches']} branches")
    print(f"[audit] {target.resolve()}")


if __name__ == "__main__":
    main()
