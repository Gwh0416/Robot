"""Compare K=2 and K=4 at early anchors enriched using completed native rollouts."""
import argparse
from pathlib import Path
import time

import numpy as np

from experiments.action_chunk_verifier.engine import collect
from experiments.action_chunk_verifier.focused.report import metrics
from experiments.action_chunk_verifier.focused.run import BASE, HERE as FOCUSED_DIR
from experiments.action_chunk_verifier.run import CHECKPOINT, ROOT, TASK_CONFIG, check_result, read, seed, task_balanced
from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
from experiments.horizon_dataset.selection import key
from .screening import collect_screen, commit_anchors, select_anchors


HERE = Path(__file__).resolve().parent
FOCUSED = FOCUSED_DIR / "runs/focused60_k2k4_506a23e6a7/manifest.json"


def prepare(args):
    first, focused = read(BASE), read(FOCUSED)
    excluded = {row["frame"] for row in first["sources"] + focused["screen_sources"]}
    directory = Path(first["config"]["collection_dir"]).resolve()
    if (directory.parent.name, directory.name) != ("task_D_D", "training"):
        raise ValueError("Use task_D_D/training for screening and branch data")
    annotation_path = directory / "lang_annotations/auto_lang_ann.npy"
    recording_path = directory / "ep_start_end_ids.npy"
    annotation = np.load(annotation_path, allow_pickle=True).item()
    ranges = np.load(recording_path)
    ordered = sorted((int(start) for start, _ in ranges), key=lambda r: key((first["config"]["seed"], "recording", r)))
    held_recordings = set(ordered[::5])
    for row in first["sources"] + focused["screen_sources"]:
        if (row["recording"] in held_recordings) != (row["split"] == "held"):
            raise ValueError("The original recording split could not be reproduced")
    available = {"train": [], "held": []}
    for (start, end), task in zip(annotation["info"]["indx"], annotation["language"]["task"], strict=True):
        frame = int(start)
        if frame in excluded:
            continue
        recordings = [int(a) for a, b in ranges if a <= start <= end <= b]
        if len(recordings) != 1 or not (directory / f"episode_{frame:07d}.npz").is_file():
            continue
        excluded.add(frame)
        recording = recordings[0]
        split = "held" if recording in held_recordings else "train"
        available[split].append(dict(frame=frame, task=str(task), recording=recording, split=split))

    n_discover = 1 if args.smoke else 3
    n_confirm = 1 if args.smoke else 3
    phases = (24, 36) if args.smoke else (24, 36, 48, 60)
    cfg = dict(collection_dir=str(directory), ckpt_path=str(CHECKPOINT), task_config=str(TASK_CONFIG),
               horizon=12, speed_factor=1.0, seed=args.seed, candidates=4, smoke=args.smoke,
               ep_len=60 if args.smoke else 360, discovery_repeats=n_discover, confirmation_repeats=n_confirm)
    dependencies = {ROOT / name for name in focused["code_sha256"]}
    dependencies.update(HERE.glob("*.py"))
    protocol = dict(config=cfg, phases=phases, held_recordings=sorted(held_recordings),
                    checkpoint_sha256=sha256_file(CHECKPOINT), annotations_sha256=sha256_file(annotation_path),
                    recordings_sha256=sha256_file(recording_path), previous_manifest_hashes=[sha256_file(p) for p in (BASE, FOCUSED)],
                    code_sha256={p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted(dependencies)})
    if protocol["checkpoint_sha256"] != first["checkpoint_sha256"] or protocol["checkpoint_sha256"] != focused["checkpoint_sha256"]:
        raise ValueError("Expected the same frozen checkpoint as both earlier candidate experiments")
    rows = []
    for split, limit in (("train", args.train_sources), ("held", args.held_sources)):
        for row in task_balanced(available[split], 8 if args.smoke else limit, args.seed):
            frame = row["frame"]
            identity = (args.seed, "failure_replay_v1", frame)
            row.update(source_id=f"{split}_{frame:07d}", phase=phases[seed(*identity, "phase") % len(phases)],
                       frame_sha256=sha256_file(directory / f"episode_{frame:07d}.npz"),
                       environment_seed=seed(*identity, "environment", bits=32), policy_seed=seed(*identity, "screen"),
                       alternative_seeds=[seed(*identity, "proposal", i) for i in range(1, 4)],
                       future_seeds=[seed(*identity, "discover", i) for i in range(n_discover)]
                       + [seed(*identity, "confirm", i) for i in range(n_confirm)])
            rows.append(row)
    rows.sort(key=lambda row: key((args.seed, "failure_replay_dispatch", row["source_id"])))
    quotas = {"train/failure": 20, "held/failure": 20, "train/control": 10, "held/control": 10}
    if args.smoke:
        quotas = dict.fromkeys(quotas, 1)
    gate = dict(held_failure_nodes=20, held_failure_recordings=3, held_controls=1)
    manifest = dict(protocol, protocol_identity=key(protocol), sources=rows, quotas=quotas, coverage_gate=gate)
    # Normalize tuples to JSON lists so same-command resume compares exactly.
    manifest["phases"] = list(phases)
    manifest["identity"] = key(manifest)
    return manifest


def install_plan(output, manifest):
    path = output / "manifest.json"
    if path.is_file():
        previous = read(path)
        if previous == manifest:
            return
        old = {row["source_id"]: row for row in previous["sources"]}
        new = {row["source_id"]: row for row in manifest["sources"]}
        if (previous["protocol_identity"] != manifest["protocol_identity"] or (output / "branch_manifest.json").exists()
                or any(new.get(name) != row for name, row in old.items())):
            raise ValueError("Only an extension of the same source pool is allowed before branching")
    save_json(path, manifest)


def verify_branch(value, row, branch, baseline):
    check_result(value, row, branch)
    if (value["status"] != "complete" or value["anchor"] != row["screen_anchor"]
            or not np.array_equal(value["plans"][0], baseline["plans"][0])
            or not np.array_equal(value["condition"], baseline["condition"])):
        raise ValueError(f"Branch did not reproduce the screening state and original action chunk: {row['source_id']}")
    future = [pair[0]["future_rng_sha256"] for pair in value["trials"]]
    if len(set(future)) != len(future) or baseline["trials"][0][0]["future_rng_sha256"] in future:
        raise ValueError("Branch labels must use distinct streams, separate from the screening continuation")


def evaluate(output, manifest, selected, screened, coverage, workers):
    branch = commit_anchors(output, manifest, selected, screened)
    results, pending = {}, []

    def path_for(row):
        return output / "sources" / f"{row['source_id']}.json"

    for row in branch["sources"]:
        path = path_for(row)
        if path.is_file():
            value = read(path)
            verify_branch(value, row, branch, screened[row["source_id"]])
            results[row["source_id"]] = value
        else:
            pending.append(row)
    print(f"[branch/resume] {len(results)}/{len(selected)} anchors saved", flush=True)

    def save_result(value):
        row = value["row"]
        value["identity"] = branch["identity"]
        verify_branch(value, row, branch, screened[row["source_id"]])
        save_json(path_for(row), value)
        results[row["source_id"]] = value
        print(f"[branch] {len(results)}/{len(selected)} {row['split']}/{row['group']} {row['task']} step={row['phase']}", flush=True)

    started = time.perf_counter()
    if pending:
        collect(branch["config"], pending, workers, save_result)
    if len(results) != len(selected):
        raise RuntimeError("Some committed anchors have no branch result")
    outputs = [results[row["source_id"]] for row in branch["sources"]]
    groups = {"all": outputs}
    for split in ("train", "held"):
        for group in ("failure", "control"):
            groups[f"{split}/{group}"] = [value for value in outputs if (value["row"]["split"], value["row"]["group"]) == (split, group)]
    report = dict(identity=manifest["identity"], branch_identity=branch["identity"], status="complete", smoke=manifest["config"]["smoke"],
                  coverage=coverage, completed_nodes=len(outputs), completed_branches=sum(len(pair) for value in outputs for pair in value["trials"]),
                  groups={name: metrics(rows, manifest["config"]["discovery_repeats"]) for name, rows in groups.items()},
                  elapsed_branch_seconds=time.perf_counter() - started,
                  scope="Failure-enriched local anchors from the training dataset. Confirmed results use seeds separate from screening and discovery.")
    save_json(output / "report.json", report)
    for name, stat in report["groups"].items():
        c = stat["confirmation"]
        if c.get("pairs"):
            print(f"[confirmation:{name}] native={c['native_success']} K2={c['k2_success']} K4={c['k4_success']}/{c['pairs']} "
                  f"K4_vs_K2_rescued={c['k4_rescued_vs_k2']} broken={c['k4_broken_vs_k2']}", flush=True)
    print(f"[report] {output / 'report.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_sources", type=int, default=240)
    parser.add_argument("--held_sources", type=int, default=480)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=427)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument("--screen_only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.train_sources, args.held_sources, args.num_workers) < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use positive source and worker counts and a uint32 seed")
    manifest = prepare(args)
    prefix = "smoke" if args.smoke else "failure_k2k4"
    output = (args.output_dir or HERE / "runs" / f"{prefix}_{manifest['protocol_identity'][:10]}").resolve()
    cfg = manifest["config"]
    ceiling = sum(manifest["quotas"].values()) * cfg["candidates"] * (cfg["discovery_repeats"] + cfg["confirmation_repeats"])
    print(f"[plan] {len(manifest['sources'])} native trajectories, up to {ceiling} branches, {args.num_workers} workers\n"
          f"[output] {output}", flush=True)
    if args.plan_only:
        return
    with RunLock(output):
        install_plan(output, manifest)
        screened = collect_screen(output, manifest, args.num_workers)
        selected, counts = select_anchors(manifest["sources"], screened, manifest["quotas"])
        gate, held = manifest["coverage_gate"], counts["held"]
        ready = (held["selected_failures"] >= gate["held_failure_nodes"]
                 and held["selected_failure_recordings"] >= gate["held_failure_recordings"]
                 and held["selected_controls"] >= gate["held_controls"])
        coverage = dict(identity=manifest["identity"], counts=counts, quotas=manifest["quotas"],
                        gate=gate, ready_for_branches=ready, smoke=args.smoke, selected=selected)
        save_json(output / "screen_summary.json", coverage)
        print(f"[coverage] {counts}\n[screen report] {output / 'screen_summary.json'}", flush=True)
        if args.screen_only:
            return
        if not ready and not args.smoke:
            print("[coverage] Held-out coverage below the planned minimum. Add sources with the same seed to continue screening.", flush=True)
            return
        if args.smoke and not selected:
            raise RuntimeError("Smoke run found no usable anchor")
        evaluate(output, manifest, selected, screened, coverage, args.num_workers)


if __name__ == "__main__":
    main()
