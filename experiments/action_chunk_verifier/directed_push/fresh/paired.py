"""Compare fixed 12 and 12-/36-step set-downs at fresh push triggers."""
import argparse
from collections import defaultdict
from pathlib import Path
import time

from experiments.action_chunk_verifier.run import ROOT, read, seed
from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
from experiments.horizon_dataset.selection import key
from .paired_engine import collect


HERE = Path(__file__).resolve().parents[1]
SCREEN = HERE / "runs/fresh_screen_bb4068636b"
METHODS = ("fixed12", "set_down12", "set_down36")
COMPARISONS = (("fixed12", "set_down12"), ("fixed12", "set_down36"), ("set_down12", "set_down36"))
RESULT_FIELDS = ("after_12", "after_36", "terminal")


def prepare(screen, repeats):
    screen_manifest_path = screen / "manifest.json"
    summary_path = screen / "screen_summary.json"
    source_manifest, summary = read(screen_manifest_path), read(summary_path)
    cfg = source_manifest["config"]
    if (summary["status"] != "complete" or summary["identity"] != source_manifest["identity"]
            or summary["screened"] != len(source_manifest["rows"]) or cfg["horizon"] != 12):
        raise ValueError("A complete fixed-12 trigger screen is required")
    if sha256_file(cfg["ckpt_path"]) != source_manifest["checkpoint_sha256"]:
        raise ValueError("The checkpoint differs from the screen")
    dependencies = dict(source_manifest["code"])
    for name, digest in dependencies.items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError(f"Screen dependency changed: {name}")
    for path in (Path(__file__), Path(__file__).with_name("paired_engine.py"), HERE / "run.py",
                 HERE / "diagnostics/route_probe.py"):
        dependencies[path.relative_to(ROOT).as_posix()] = sha256_file(path)
    rows = []
    source_rows = {row["source_id"]: row for row in source_manifest["rows"]}
    for trigger in summary["triggers"]:
        row, phase = trigger["row"], trigger["step"]
        name = row["source_id"]
        path = screen / "screen" / f"{name}.json"
        saved = read(path)
        if (row != source_rows.get(name) or row != saved["row"] or saved["identity"] != summary["identity"]
                or saved["status"] != "triggered" or phase != saved["steps"] or phase % 12 != 0
                or phase <= 0 or phase > cfg["ep_len"] - 36 or len(saved["prefix_actions"]) != phase
                or len(saved["plan"]) != 12 or trigger["detection"] != saved["checks"][-1]):
            raise ValueError(f"Invalid first trigger: {name}")
        future = [seed("push_paired", summary["identity"], name, i) for i in range(repeats)]
        rows.append(dict(row, phase=phase, future_seeds=future, screen_sha256=sha256_file(path)))
    if (not rows or len(rows) != summary["counts"]["triggered"]
            or len({row["source_id"] for row in rows}) != len(rows)):
        raise ValueError("The trigger list is empty, incomplete or contains a duplicate")
    manifest = dict(config=cfg, screen_dir=str(screen), screen_identity=summary["identity"],
                    checkpoint_sha256=source_manifest["checkpoint_sha256"], code_sha256=dependencies,
                    screen_manifest_sha256=sha256_file(screen_manifest_path), summary_sha256=sha256_file(summary_path),
                    methods=dict(fixed12=0, set_down12=12, set_down36=36),
                    repeats=repeats, rows=rows)
    return dict(manifest, identity=key(manifest))


def check_result(value, row, manifest):
    if value["identity"] != manifest["identity"] or row != value["row"]:
        raise ValueError(f"Cached result identity mismatch: {row['source_id']}")
    if [r["seed"] for r in value["replays"]] != row["future_seeds"]:
        raise ValueError(f"Wrong paired seeds: {row['source_id']}")
    rng_hashes = []
    for replay in value["replays"]:
        results = replay["methods"]
        hashes = {result["rng_sha256"] for result in results.values()}
        if results.keys() != manifest["methods"].keys() or len(hashes) != 1:
            raise ValueError(f"Unmatched branches: {row['source_id']}")
        rng_hashes.extend(hashes)
        for name, outcome in results.items():
            steps = outcome["env_steps"]
            budget = manifest["config"]["ep_len"] - row["phase"]
            if (not 1 <= steps <= budget or (not outcome["success"] and steps != budget)
                    or outcome["after_12"]["step"] != min(steps, 12)
                    or outcome["after_36"]["step"] != min(steps, 36)
                    or outcome["executed_correction_steps"] != min(steps, manifest["methods"][name])):
                raise ValueError(f"Inconsistent rollout budget: {row['source_id']}/{name}")
    if len(set(rng_hashes)) != len(rng_hashes):
        raise ValueError(f"Repeated continuation RNG stream: {row['source_id']}")


def summarize(values):
    pair_count = sum(len(value["replays"]) for value in values)
    methods = {}
    for name in METHODS:
        outcomes = [pair["methods"][name] for value in values for pair in value["replays"]]
        methods[name] = dict(success=sum(o["success"] for o in outcomes),
                             success_during_correction=sum(
                                 o["success"] and o["env_steps"] == o["executed_correction_steps"] for o in outcomes),
                             reached_support=sum(o["first_support_step"] is not None for o in outcomes),
                             mean_steps=sum(o["env_steps"] for o in outcomes) / pair_count if pair_count else None,
                             **{f"support_{mark}": sum(o[mark]["on_original_support"] for o in outcomes)
                                for mark in RESULT_FIELDS})
    comparisons = {}
    for base, new in COMPARISONS:
        rescued = broken = better_nodes = worse_nodes = 0
        for value in values:
            deltas = [int(pair["methods"][new]["success"]) - int(pair["methods"][base]["success"])
                      for pair in value["replays"]]
            rescued += deltas.count(1)
            broken += deltas.count(-1)
            better_nodes += sum(deltas) > 0
            worse_nodes += sum(deltas) < 0
        comparisons[f"{new}_vs_{base}"] = dict(rescued=rescued, broken=broken, net=rescued-broken,
                                                improved_nodes=better_nodes, worsened_nodes=worse_nodes)
    return dict(nodes=len(values), recordings=len({v["row"]["recording"] for v in values}),
                paired_trials=pair_count, methods=methods, comparisons=comparisons)


def write_report(output, manifest, values):
    groups = defaultdict(list)
    for value in values:
        task = value["row"]["task"]
        recording = value["row"]["recording"]
        progress = "over_10cm" if value["anchor"]["progress_m"] > .10 else "up_to_10cm"
        for group in ("all", f"progress/{progress}", f"task/{task}", f"recording/{recording}"):
            groups[group].append(value)
    report = dict(identity=manifest["identity"],
                  status="complete" if len(values) == len(manifest["rows"]) else "partial",
                  planned_nodes=len(manifest["rows"]), completed_nodes=len(values),
                  completed_branches=sum(len(v["replays"]) * len(METHODS) for v in values),
                  groups={group: summarize(entries) for group, entries in groups.items()})
    save_json(output / "report.json", report)
    if values:
        total = report["groups"]["all"]
        for name, data in total["methods"].items():
            print(f"[result] {name} success={data['success']}/{total['paired_trials']} "
                  f"support_at_12={data['support_after_12']} support_at_36={data['support_after_36']}", flush=True)
    print(f"[report] {output / 'report.json'}", flush=True)


def run(output, manifest, screen, workers, limit):
    path = output / "manifest.json"
    if path.is_file() and read(path) != manifest:
        raise ValueError("Output directory belongs to a different experiment")
    save_json(path, manifest)
    results, pending = {}, []
    rows = manifest["rows"]
    for row in rows:
        name = row["source_id"]
        path = output / "sources" / f"{name}.json"
        if path.is_file():
            value = read(path)
            check_result(value, row, manifest)
            results[name] = value
        else:
            pending.append(row)
    pending = pending[:limit] if limit is not None else pending
    print(f"[resume] {len(results)}/{len(rows)} anchors saved; {len(pending)} scheduled", flush=True)
    started = time.perf_counter()

    def save_result(value):
        row = value["row"]
        name = row["source_id"]
        value["identity"] = manifest["identity"]
        check_result(value, row, manifest)
        save_json(output / "sources" / f"{name}.json", value)
        results[name] = value
        successes = {name: sum(r["methods"][name]["success"] for r in value["replays"]) for name in METHODS}
        print(f"[paired] {len(results)}/{len(rows)} {name} {row['task']} successes={successes} "
              f"elapsed={time.perf_counter() - started:.0f}s", flush=True)

    collect(manifest["config"], screen / "screen", pending, workers, save_result)
    if any(row["source_id"] not in results for row in pending):
        raise RuntimeError("Some scheduled anchors did not finish")
    write_report(output, manifest, [results[row["source_id"]] for row in rows if row["source_id"] in results])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen_dir", type=Path, default=SCREEN)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, help="Maximum new anchors to run")
    parser.add_argument("--plan_only", action="store_true")
    args = parser.parse_args()
    if min(args.num_workers, args.repeats) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Worker count, repeats, and anchor limit must be positive")
    screen = args.screen_dir.resolve()
    manifest = prepare(screen, args.repeats)
    output = HERE / "runs" / f"paired_recovery_{manifest['identity'][:10]}"
    count = len(manifest["rows"])
    print(f"[plan] {count} anchors x {args.repeats} matched seeds x {len(METHODS)} methods = "
          f"{count * args.repeats * len(METHODS)} branches; {args.num_workers} workers\n[output] {output}", flush=True)
    if not args.plan_only:
        with RunLock(output):
            run(output, manifest, screen, args.num_workers, args.limit)


if __name__ == "__main__":
    main()
