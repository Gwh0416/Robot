"""Audit a completed focused run and locate its confirmed candidate gains."""
import argparse
from collections import Counter
from pathlib import Path

from experiments.action_chunk_verifier.focused.report import build_report
from experiments.action_chunk_verifier.focused.run import HERE
from experiments.action_chunk_verifier.run import ROOT, check_result, read
from experiments.denoising_horizon.node_io import save_json, sha256_file
from experiments.horizon_dataset.selection import key


DEFAULT = HERE / "runs/focused60_k2k4_506a23e6a7"


def check_identity(manifest):
    payload = {name: value for name, value in manifest.items() if name != "identity"}
    if key(payload) != manifest["identity"]:
        raise ValueError("Manifest identity mismatch")


def indexed_files(directory):
    return {path.stem: path for path in directory.glob("*.json")}


def audit(output):
    manifest = read(output / "manifest.json")
    branches = read(output / "branch_manifest.json")
    saved = read(output / "report.json")
    check_identity(manifest)
    check_identity(branches)
    if (manifest["config"]["smoke"] or not saved["complete"]
            or branches["screen_identity"] != manifest["identity"]
            or branches["identity"] != saved["branch_identity"]
            or branches["config"] != manifest["config"]):
        raise ValueError("Expected a complete, matching focused run")
    cfg = manifest["config"]
    for name, digest in manifest["code_sha256"].items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError(f"Code changed since the run: {name}")
    if sha256_file(cfg["ckpt_path"]) != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")

    inputs = {row["source_id"]: row for row in manifest["screen_sources"]}
    recordings = {split: {r["recording"] for r in inputs.values() if r["split"] == split}
                  for split in ("train", "held")}
    if recordings["train"] & recordings["held"] or len(inputs) != len({r["frame"] for r in inputs.values()}):
        raise ValueError("Training and held-out sources are not isolated")
    screen_files = indexed_files(output / "screen")
    if not screen_files.keys() <= inputs.keys():
        raise ValueError("Unexpected screening source")
    screening = {name: read(path) for name, path in screen_files.items()}
    phases = Counter()
    motion = Counter()
    for name, result in screening.items():
        row = inputs[name]
        if result["identity"] != manifest["identity"] or result["source_id"] != name:
            raise ValueError(f"Screening identity differs: {name}")
        frame = Path(cfg["collection_dir"]) / f"episode_{row['frame']:07d}.npz"
        if sha256_file(frame) != row["frame_sha256"]:
            raise ValueError(f"Source frame changed: {frame}")
        for check in result["checked"]:
            phases[f"{row['split']}/{row['group']}/step{check['phase']}"] += 1
            motion[f"{row['split']}/{row['group']}/{check['label']}"] += 1

    files = indexed_files(output / "sources")
    expected = {name for name, result in screening.items() if result["status"] == "matched"}
    if set(files) != expected or set(files) != {row["source_id"] for row in branches["sources"]}:
        raise ValueError("Anchor or branch result coverage mismatch")
    outputs, changed, future_streams = [], [], set()
    for row in branches["sources"]:
        name = row["source_id"]
        screen = screening[name]
        result = read(files[name])
        check_result(result, row, branches)
        if (result["status"] != "complete" or result["anchor"] != screen["anchor"]
                or row["phase"] != screen["phase"] or sha256_file(screen_files[name]) != row["screen_sha256"]):
            raise ValueError(f"Branch anchor differs from screening: {name}")
        for pair in result["trials"]:
            digest = pair[0]["future_rng_sha256"]
            if digest in future_streams:
                raise ValueError(f"Continuation stream reused: {name}")
            future_streams.add(digest)
        outputs.append(result)
        n = cfg["discovery_repeats"]
        trials = [[int(v["success"]) for v in pair] for pair in result["trials"]]
        discovery = [sum(c) for c in zip(*trials[:n])]
        confirmation = [sum(c) for c in zip(*trials[n:])]
        k2 = max(range(2), key=discovery.__getitem__)
        k4 = max(range(4), key=discovery.__getitem__)
        extra = sum(not any(pair[:2]) and any(pair[2:]) for pair in trials[n:])
        if k2 != k4 or extra or row["group"] == "stalled":
            changed.append(dict(source_id=name, recording=row["recording"], group=row["group"], task=row["task"],
                                phase=row["phase"], discovery=discovery, confirmation=confirmation,
                                k2_choice=k2, k4_choice=k4, additional_posthoc_rescues=extra,
                                confirmation_trials=trials[n:]))

    recalculated = build_report(manifest, screening, outputs, manifest["quotas"])
    if any(saved[name] != value for name, value in recalculated.items()):
        raise ValueError("Report does not match the source records")
    return dict(identity=manifest["identity"], report_sha256=sha256_file(output / "report.json"),
                screened=len(screening), nodes=len(outputs), branches=recalculated["completed_branches"],
                distinct_continuation_streams=len(future_streams), checks_by_phase=dict(phases),
                checks_by_motion_label=dict(motion), changed_or_stalled_nodes=changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = audit(args.run_dir)
    target = args.run_dir / "analysis_2026-11-27.json"
    save_json(target, result)
    print(f"[verified] {result['screened']} screened sources, {result['nodes']} anchors, {result['branches']} branches")
    print(f"[audit] {target.resolve()}")


if __name__ == "__main__":
    main()
