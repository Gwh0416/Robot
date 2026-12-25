"""Evaluate an observation-only grasp recovery module in complete CALVIN chains."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

from experiments.action_chunk_verifier.run import ROOT, TASK_CONFIG, read
from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
from experiments.horizon_dataset.selection import key
from .engine import collect
from .policy import task_family


HERE = Path(__file__).resolve().parent
BASELINE = ROOT / "eval_results/Swin_gated_cross_attention-D_D-12-ViT-B-32-reset-task-reset-v2-a0cb26ef3399.json"
COUNTS = ROOT / "第三创新点研究方案/留存数据/固定12逐序列计数.json"
SEQUENCES = ROOT / "eval_sequences_1000.pt"
FAMILIES = ("lift", "stack", "place")


def prepare():
    import torch

    baseline = read(BASELINE)
    meta = baseline["meta"]
    sequences = torch.load(SEQUENCES, map_location="cpu", weights_only=False)
    counts = {row["index"]: row for row in read(COUNTS)["sequences"]}
    if (meta["rollout_protocol"] != "calvin_task_reset" or meta["action_horizon"] != 12
            or meta["num_sequences"] != 1000 or len(sequences) != 1000
            or hashlib.sha256(json.dumps(sequences).encode()).hexdigest() != meta["sequences_sha256"]):
        raise ValueError("The original fixed-12 evaluation and sequences do not match")
    ckpt = (ROOT / meta["ckpt"]).resolve()
    if sha256_file(ckpt) != meta["ckpt_sha256"]:
        raise ValueError("The original fixed-12 checkpoint has changed")

    rows, failures, successes = [], defaultdict(list), []
    for index, (initial, tasks) in enumerate(sequences):
        steps = counts[index]["times"]["steps"]
        score = baseline["results"][str(index)]
        if score != counts[index]["completed"] or counts[index]["scene"] != key(initial):
            raise ValueError(f"Baseline count records do not match sequence {index}")
        family = task_family(tasks[score]) if score < len(tasks) else None
        row = dict(index=index, fixed12=score, steps=steps, predictions=counts[index]["predictions"],
                   baseline_stop_task=tasks[score] if score < len(tasks) else None)
        rows.append(row)
        if family in FAMILIES:
            failures[family].append(row)
        if score == 5 and any(task_family(task) for task in tasks):
            successes.append(row)

    def shuffled(entries):
        return sorted(entries, key=lambda row: key(("grasp_recovery_probe", row["index"])))

    # Include failure and success controls in the first run. The probe is a
    # deliberately enriched development check, with metrics separate from all 1000.
    probe = [row["index"] for family in FAMILIES for row in shuffled(failures[family])[:8]]
    median_steps = sorted(row["steps"] for row in successes)[len(successes) // 2]
    probe += [row["index"] for row in shuffled([row for row in successes if row["steps"] >= median_steps])[:12]]
    probe += [row["index"] for row in shuffled([row for row in successes if row["steps"] < median_steps])[:12]]
    probe.sort(key=lambda index: key(("recovery_dispatch", index)))
    check_indices = [shuffled(failures[family])[0]["index"] for family in FAMILIES]
    check_indices.append(shuffled(successes)[0]["index"])
    cfg = dict(ckpt_path=str(ckpt), dataset_path=meta["dataset_path"], seed=meta["seed"],
               ep_len=meta["ep_len"], speed_factor=meta["speed_factor"], task_config=str(TASK_CONFIG))
    dependencies = [*HERE.glob("*.py"), ROOT / "evaluation_runtime.py", ROOT / "evaluation_calvin.py",
                    ROOT / "eval_worker.py", ROOT / "SwinModel/inference/transformer_agent.py",
                    ROOT / "experiments/multimodal_horizon/rollouts.py", TASK_CONFIG]
    manifest = dict(config=cfg, rows=rows, probe=probe, calibration=check_indices,
                    sequences_sha256=meta["sequences_sha256"], checkpoint_sha256=meta["ckpt_sha256"],
                    baseline_sha256=sha256_file(BASELINE), baseline_counts_sha256=sha256_file(COUNTS),
                    code_sha256={str(path.relative_to(ROOT)): sha256_file(path) for path in dependencies})
    return dict(manifest, identity=key(manifest)), sequences


def validate(value, manifest, sequences):
    index = value["index"]
    row = manifest["rows"][index]
    records = value["tasks"]
    score = value["completed"]
    tasks = sequences[index][1]
    if (value["identity"] != manifest["identity"] or [t["task"] for t in records] != list(tasks[:len(records)])
            or len(records) != min(score + 1, 5)
            or [t["success"] for t in records] != [True] * score + [False] * (len(records) - score)
            or sum(t["steps"] for t in records) != value["steps"]
            or sum(t["predictions"] for t in records) != value["predictions"]):
        raise ValueError(f"Invalid result for sequence {index}")
    changed = False
    for record in records:
        event = record["recovery"]
        if not 1 <= record["steps"] <= manifest["config"]["ep_len"]:
            raise ValueError(f"Invalid task duration for sequence {index}")
        if event is not None:
            changed = True
            if (value["mode"] != "recovery" or task_family(record["task"]) not in FAMILIES
                    or record["correction_steps"] != min(12, record["steps"] - event["step"])
                    or record["correction_steps"] < 1):
                raise ValueError(f"Invalid recovery event for sequence {index}")
        elif record["correction_steps"] != 0:
            raise ValueError(f"Unexpected correction on sequence {index}")
    if not changed and (score, value["steps"], value["predictions"]) != (row["fixed12"], row["steps"], row["predictions"]):
        raise ValueError(f"Original fixed-12 behavior did not reproduce on sequence {index}: "
                         f"got {(score, value['steps'], value['predictions'])}, "
                         f"expected {(row['fixed12'], row['steps'], row['predictions'])}")


def metrics(row_pairs, sequences):
    size = len(row_pairs)
    if not size:
        return {}
    delta = [run["completed"] - base["fixed12"] for base, run in row_pairs]
    reasons, families, stops = Counter(), defaultdict(Counter), defaultdict(Counter)
    for base, run in row_pairs:
        for record in run["tasks"]:
            event = record["recovery"]
            if event is not None:
                reasons[event["reason"]] += 1
                stat = families[task_family(record["task"])]
                stat["triggered"] += 1
                stat["success_after_trigger"] += record["success"]
                stat["holding_at_trigger"] += event["holding"]
        if base["fixed12"] < 5:
            stops[base["baseline_stop_task"]]["baseline"] += 1
        if run["completed"] < 5:
            stops[sequences[run["index"]][1][run["completed"]]]["recovery"] += 1
    return dict(sequences=size, avg_len_fixed12=sum(base["fixed12"] for base, _ in row_pairs)/size,
                avg_len_recovery=sum(run["completed"] for _, run in row_pairs)/size,
                sr5_fixed12=sum(base["fixed12"] == 5 for base, _ in row_pairs)/size,
                sr5_recovery=sum(run["completed"] == 5 for _, run in row_pairs)/size,
                better=sum(v > 0 for v in delta), worse=sum(v < 0 for v in delta), equal=delta.count(0),
                complete_rescued=sum(base["fixed12"] < 5 and run["completed"] == 5 for base, run in row_pairs),
                complete_broken=sum(base["fixed12"] == 5 and run["completed"] < 5 for base, run in row_pairs),
                steps_fixed12=sum(base["steps"] for base, _ in row_pairs),
                steps_recovery=sum(run["steps"] for _, run in row_pairs),
                predictions_fixed12=sum(base["predictions"] for base, _ in row_pairs),
                predictions_recovery=sum(run["predictions"] for _, run in row_pairs),
                events=dict(reasons), intervention_tasks={k: dict(v) for k, v in families.items()},
                stop_tasks={k: dict(v) for k, v in stops.items()})


def execute(output, manifest, sequences, cohort, workers, limit):
    from experiments.multimodal_horizon.rollouts import runtime
    from threadpoolctl import threadpool_limits

    manifest_path = output / "manifest.json"
    if manifest_path.exists() and read(manifest_path) != manifest:
        raise ValueError("This directory belongs to a different experiment")
    save_json(manifest_path, manifest)
    selected = manifest["probe"] if cohort == "probe" else list(range(len(sequences)))
    results, checks, jobs = {}, {}, []
    for mode, indices in (("fixed12", manifest["calibration"]), ("recovery", selected)):
        for index in indices:
            path = output / mode / f"{index:04d}.json"
            if path.is_file():
                value = read(path)
                if (index, mode) != (value["index"], value["mode"]):
                    raise ValueError(f"Result file identity mismatch: {path}")
                validate(value, manifest, sequences)
                (checks if mode == "fixed12" else results)[index] = value
            else:
                jobs.append(dict(index=index, mode=mode, sequence=sequences[index]))

    baseline_jobs = [job for job in jobs if job["mode"] == "fixed12"]
    recovery_jobs = [job for job in jobs if job["mode"] == "recovery"][:limit]
    started = time.perf_counter()
    print(f"[resume] {len(checks)}/4 baseline checks, {len(results)}/{len(selected)} recovery chains saved; "
          f"{len(recovery_jobs)} scheduled", flush=True)

    def report():
        pairs = [(manifest["rows"][index], results[index]) for index in selected if index in results]
        groups = defaultdict(list)
        for base, run in pairs:
            family = task_family(base["baseline_stop_task"] or "")
            tag = "baseline_complete" if base["fixed12"] == 5 else f"baseline_stops/{family or 'other'}"
            groups[tag].append((base, run))
        value = dict(identity=manifest["identity"], cohort=cohort,
                     status="complete" if len(results) == len(selected) else "partial",
                     expected=len(selected), scope="full benchmark" if cohort == "full" else "failure-enriched chain probe",
                     executed_indices=sorted(results), **metrics(pairs, sequences),
                     groups={tag: metrics(values, sequences) for tag, values in groups.items()})
        save_json(output / f"report_{cohort}.json", value)

    def save_result(value):
        index, mode = value["index"], value["mode"]
        value["identity"] = manifest["identity"]
        validate(value, manifest, sequences)
        save_json(output / mode / f"{index:04d}.json", value)
        if mode == "fixed12":
            checks[index] = value
            print(f"[baseline] {len(checks)}/4 index={index} exact score, environment steps and predictions", flush=True)
        else:
            results[index] = value
            base = manifest["rows"][index]["fixed12"]
            events = [record["recovery"]["reason"] for record in value["tasks"] if record["recovery"]]
            print(f"[recovery] {len(results)}/{len(selected)} index={index} {base}->{value['completed']} "
                  f"events={events} elapsed={time.perf_counter()-started:.0f}s", flush=True)
            report()

    if baseline_jobs or recovery_jobs:
        with threadpool_limits(limits=1), runtime(manifest["config"], collecting=False, with_env=False) as (model, _, _):
            collect(model, manifest["config"], baseline_jobs, workers, save_result)
            if len(checks) != len(manifest["calibration"]):
                raise RuntimeError("Not all original-policy checks completed")
            collect(model, manifest["config"], recovery_jobs, workers, save_result)
    report()
    print(f"[report] {output / f'report_{cohort}.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("probe", "full"), default="full")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Maximum additional recovery sequences in this invocation")
    parser.add_argument("--plan_only", action="store_true")
    args = parser.parse_args()
    if args.num_workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Worker count and limit must be positive")
    manifest, sequences = prepare()
    output = HERE / "runs" / f"grasp_recovery_{manifest['identity'][:10]}"
    n = len(manifest["probe"]) if args.cohort == "probe" else len(sequences)
    print(f"[plan] {n} complete chains; seed {manifest['config']['seed']}; {args.num_workers} workers\n"
          f"[output] {output}", flush=True)
    if not args.plan_only:
        with RunLock(output):
            execute(output, manifest, sequences, args.cohort, args.num_workers, args.limit)


if __name__ == "__main__":
    main()
