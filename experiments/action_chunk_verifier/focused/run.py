"""Find mid-task anchors and compare nested candidate pools on CALVIN training data."""

import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np

from experiments.action_chunk_verifier.engine import collect
from experiments.action_chunk_verifier.run import CHECKPOINT, ROOT, TASK_CONFIG, check_result, read, seed, task_balanced
from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
from experiments.horizon_dataset.selection import key
from .report import build_report
from .screen import screen_sources


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "runs/sources120_k2_210d0b624e/manifest.json"


def prepare(args):
    earlier = read(args.exclude_manifest)
    excluded = {row["frame"] for row in earlier["sources"]}
    dataset = Path(args.training_dir or earlier["config"]["collection_dir"]).resolve()
    if (dataset.parent.name, dataset.name) != ("task_D_D", "training"):
        raise ValueError("Screening requires task_D_D/training")
    annotation_path = dataset / "lang_annotations/auto_lang_ann.npy"
    recording_path = dataset / "ep_start_end_ids.npy"
    annotation = np.load(annotation_path, allow_pickle=True).item()
    ranges = np.load(recording_path)
    old_split_seed = earlier["config"]["seed"]
    recordings = sorted((int(a) for a, _ in ranges), key=lambda r: key((old_split_seed, "recording", r)))
    held = set(recordings[::5])
    if any((row["recording"] in held) != (row["split"] == "held") for row in earlier["sources"]):
        raise ValueError("Recording split is incompatible with the previous run")
    choices = {"train": [], "held": []}
    seen = set(excluded)
    for (start, end), task in zip(annotation["info"]["indx"], annotation["language"]["task"], strict=True):
        frame = int(start)
        if frame in seen:
            continue
        matched = [int(a) for a, b in ranges if a <= start <= end <= b]
        if len(matched) != 1 or not (dataset / f"episode_{frame:07d}.npz").is_file():
            continue
        seen.add(frame)
        recording = matched[0]
        choices["held" if recording in held else "train"].append(dict(frame=frame, task=str(task), recording=recording))

    phases = (24, 36) if args.smoke else (72, 96, 120, 144)
    repeats = 1 if args.smoke else args.discovery_repeats
    confirmations = 1 if args.smoke else args.confirmation_repeats
    limit = 8 if args.smoke else args.num_sources
    held_count = max(2, limit // 5)
    unit = args.target_nodes // 15
    quotas = {"train/stalled": 8 * unit, "train/ordinary": 4 * unit,
              "held/stalled": 2 * unit, "held/ordinary": unit}
    if args.smoke:
        quotas = dict.fromkeys(quotas, 1)
    rows = []
    for split, count in (("train", limit - held_count), ("held", held_count)):
        for index, row in enumerate(task_balanced(choices[split], count, args.seed)):
            a = (args.seed, "focused_v1", row["frame"])
            # Assign the target group before any rollout, with two thirds of the pool for hard states.
            ratio = 2 if args.smoke else 3
            group = "ordinary" if index % ratio == 0 else "stalled"
            offset = 0 if group == "stalled" or args.smoke else seed(*a, "ordinary_phase") % len(phases)
            row.update(split=split, group=group, source_id=f"{split}_{row['frame']:07d}", phases=list(phases[offset:]),
                       frame_sha256=sha256_file(dataset / f"episode_{row['frame']:07d}.npz"),
                       environment_seed=seed(*a, "env", bits=32), policy_seed=seed(*a, "native"),
                       alternative_seeds=[seed(*a, "proposal", i) for i in (1, 2, 3)],
                       future_seeds=[seed(*a, "discover", i) for i in range(repeats)] +
                                    [seed(*a, "confirm", i) for i in range(confirmations)])
            rows.append(row)
    rows.sort(key=lambda row: key((args.seed, "focused_order", row["source_id"])))
    cfg = dict(collection_dir=str(dataset), ckpt_path=str(Path(args.ckpt_path).resolve()),
               task_config=str(TASK_CONFIG), seed=args.seed, horizon=12, speed_factor=1.0,
               ep_len=60 if args.smoke else 360, window=24, smoke=args.smoke, candidates=4,
               discovery_repeats=repeats, confirmation_repeats=confirmations)
    paths = {ROOT / name for name in earlier["code_and_protocol_sha256"]}
    paths.update(HERE.glob("*.py"))
    prov = {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in sorted(paths)}
    manifest = dict(config=cfg, screen_sources=rows, quotas=quotas, code_sha256=prov,
                    annotation_sha256=sha256_file(annotation_path), recording_sha256=sha256_file(recording_path),
                    checkpoint_sha256=sha256_file(cfg["ckpt_path"]), exclusion_manifest_sha256=sha256_file(args.exclude_manifest))
    if manifest["checkpoint_sha256"] != earlier["checkpoint_sha256"]:
        raise ValueError("The focused experiment requires the same checkpoint as the first round")
    manifest["identity"] = key(manifest)
    return manifest


def bucket(row):
    return f"{row['split']}/{row['group']}"


def screen(output, manifest):
    pending, results = [], {}
    matched = Counter()
    quotas = manifest["quotas"]

    def record(row, value):
        if value["identity"] != manifest["identity"] or value["source_id"] != row["source_id"]:
            raise ValueError(f"Screening result identity mismatch: {row['source_id']}")
        if value["status"] == "matched":
            if value["phase"] not in row["phases"] or matched[bucket(row)] >= quotas[bucket(row)]:
                raise ValueError(f"Screening result exceeds phase or quota: {row['source_id']}")
            matched[bucket(row)] += 1
        elif value["status"] not in ("success_before_match", "no_match"):
            raise ValueError(f"Unknown screening result: {row['source_id']}")
        results[row["source_id"]] = value

    for row in manifest["screen_sources"]:
        path = output / "screen" / f"{row['source_id']}.json"
        if path.is_file():
            record(row, read(path))
        else:
            pending.append(row)

    def wants_source(row):
        return matched[bucket(row)] < quotas[bucket(row)]

    def save_result(row, value):
        value.update(identity=manifest["identity"], source_id=row["source_id"])
        record(row, value)
        save_json(output / "screen" / f"{row['source_id']}.json", value)
        if value["status"] == "matched" or len(results) % 10 == 0:
            print(f"[screen] tried={len(results)} matched={sum(matched.values())}/{sum(quotas.values())} "
                  f"{bucket(row)} {row['task']} {value['status']} step={value.get('phase', value.get('steps'))}", flush=True)

    screen_sources(manifest["config"], [row for row in pending if wants_source(row)], wants_source, save_result)
    save_json(output / "screen_summary.json", dict(identity=manifest["identity"], attempted=len(results),
              matched=dict(matched), quota=quotas, outcomes=Counter(row["status"] for row in results.values())))
    return results


def anchors(output, manifest, screened):
    rows = []
    piloted = set()
    for row in manifest["screen_sources"]:
        result = screened.get(row["source_id"])
        if result is None or result["status"] != "matched":
            continue
        group = row["group"]
        rows.append(dict(row, phase=result["phase"], screen_anchor=result["anchor"], pilot=group not in piloted,
                         screen_sha256=sha256_file(output / "screen" / f"{row['source_id']}.json")))
        piloted.add(group)
    committed = dict(config=manifest["config"], screen_identity=manifest["identity"], sources=rows)
    committed["identity"] = key(committed)
    return committed


def evaluate(output, manifest, screened, workers):
    branch_manifest = anchors(output, manifest, screened)
    rows = branch_manifest["sources"]
    path = output / "branch_manifest.json"
    if path.is_file() and branch_manifest != read(path):
        raise ValueError("Screen anchors changed after branching began")
    save_json(path, branch_manifest)
    outcomes = {}

    def validate(value, row):
        check_result(value, row, branch_manifest)
        if value["status"] != "complete" or value["anchor"] != row["screen_anchor"]:
            raise ValueError(f"Branch collection did not reproduce the screening anchor: {row['source_id']}")

    def result_path(row):
        return output / "sources" / f"{row['source_id']}.json"

    def save_result(value):
        row = value["row"]
        value["identity"] = branch_manifest["identity"]
        validate(value, row)
        save_json(result_path(row), value)
        outcomes[row["source_id"]] = value
        print(f"[branch {len(outcomes)}/{len(rows)}] {bucket(row)} {row['task']} step={row['phase']}", flush=True)

    pending = []
    for row in rows:
        if result_path(row).is_file():
            value = read(result_path(row))
            validate(value, row)
            outcomes[row["source_id"]] = value
        else:
            pending.append(row)
    print(f"[resume] {len(outcomes)}/{len(rows)} anchors already branched", flush=True)
    started = time.perf_counter()
    if pending:
        collect(manifest["config"], pending, workers, save_result)
    if len(outcomes) != len(rows):
        raise RuntimeError("Some planned anchors have no branch result")
    report = build_report(manifest, screened, [outcomes[row["source_id"]] for row in rows], manifest["quotas"])
    report.update(branch_identity=branch_manifest["identity"], complete=True, current_branch_invocation_seconds=time.perf_counter() - started)
    save_json(output / "report.json", report)
    for name in ("all", "held", "held/stalled", "ordinary"):
        result = report["groups"][name]["confirmation"]
        if result.get("pairs", 0):
            print(f"[confirmation:{name}] native={result['native_success']} K2={result['k2_success']} "
                  f"K4={result['k4_success']}/{result['pairs']} K4_vs_K2_rescued={result['k4_rescued_vs_k2']} "
                  f"broken={result['k4_broken_vs_k2']}", flush=True)
    if not rows:
        print("[coverage] No qualifying anchors. See screen_summary.json.", flush=True)
    print(f"[report] {output / 'report.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training_dir")
    parser.add_argument("--ckpt_path", default=CHECKPOINT, type=Path)
    parser.add_argument("--exclude_manifest", default=BASE, type=Path)
    parser.add_argument("--num_sources", default=240, type=int, help="Maximum training starts to screen")
    parser.add_argument("--target_nodes", default=60, type=int, help="Total planned anchor quota (multiple of 15)")
    parser.add_argument("--num_workers", default=4, type=int, help="Concurrent environments in paired branching")
    parser.add_argument("--discovery_repeats", default=3, type=int)
    parser.add_argument("--confirmation_repeats", default=3, type=int)
    parser.add_argument("--seed", default=421, type=int)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument("--screen_only", action="store_true", help="Stop after prescreening and record coverage")
    parser.add_argument("--smoke", action="store_true", help="Use eight starts and short episodes for integration checks")
    args = parser.parse_args()
    if (args.target_nodes < 15 or args.target_nodes % 15 or args.num_sources < args.target_nodes
            or args.num_workers < 1 or min(args.discovery_repeats, args.confirmation_repeats) < 2 or not 0 <= args.seed < 2**32):
        parser.error("Use a positive worker count, a target multiple of 15, enough screening sources, and at least two repeats per split")
    manifest = prepare(args)
    cfg = manifest["config"]
    target = sum(manifest["quotas"].values())
    maximum = target * cfg["candidates"] * (cfg["discovery_repeats"] + cfg["confirmation_repeats"])
    prefix = "smoke" if args.smoke else f"focused{target}_k2k4"
    output = (args.output_dir or HERE / "runs" / f"{prefix}_{manifest['identity'][:10]}").resolve()
    print(f"[plan] up to {len(manifest['screen_sources'])} sources, {manifest['quotas']}, at most {maximum} branches\n"
          f"[output] {output}", flush=True)
    if args.plan_only:
        return
    with RunLock(output):
        path = output / "manifest.json"
        if path.exists() and read(path) != manifest:
            raise ValueError("Output belongs to a different run. Use a new output directory.")
        save_json(path, manifest)
        screened = screen(output, manifest)
        if not args.screen_only:
            evaluate(output, manifest, screened, args.num_workers)


if __name__ == "__main__":
    main()
