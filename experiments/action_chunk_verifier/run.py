"""Collect paired fixed-length candidate branches on CALVIN training recordings."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np

from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
from experiments.horizon_dataset.selection import key
from .engine import collect
from .report import build_report


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "SwinModel/ckpt/Swin_gated_cross_attention/best_model-second-D_D-Swin-ViT-B-32.pt"
TASK_CONFIG = ROOT / "calvin_models/conf/callbacks/rollout/tasks/new_playtable_tasks.yaml"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def seed(*parts, bits=64):
    return int(key(parts)[:bits // 4], 16)


def task_balanced(rows, count, master_seed):
    buckets = defaultdict(list)
    for row in sorted(rows, key=lambda row: key((master_seed, "source_order", row["frame"]))):
        buckets[row["task"]].append(row)
    tasks = sorted(buckets, key=lambda task: key((master_seed, "task_order", task)))
    chosen = []
    while len(chosen) < count:
        if not any(buckets.values()):
            raise ValueError(f"Only {len(chosen)} sources available for the requested {count}")
        for task in tasks:
            if buckets[task]:
                chosen.append(buckets[task].pop())
            if len(chosen) == count:
                break
    return chosen


def prepare(args):
    dataset = Path(args.training_dir or Path(read(ROOT / "config_path.json")["CALVIN_dataset_path"]) / "task_D_D/training").resolve()
    if (dataset.parent.name, dataset.name) != ("task_D_D", "training"):
        raise ValueError("This feasibility run requires task_D_D/training")
    checkpoint = Path(args.ckpt_path).resolve()
    anns_path = dataset / "lang_annotations/auto_lang_ann.npy"
    ranges_path = dataset / "ep_start_end_ids.npy"
    anns = np.load(anns_path, allow_pickle=True).item()
    ranges = np.load(ranges_path)
    recordings = sorted((int(a) for a, _ in ranges), key=lambda k: key((args.seed, "recording", k)))
    held = set(recordings[::5])
    choices = {"train": [], "held": []}
    seen = set()
    for (a, b), task in zip(anns["info"]["indx"], anns["language"]["task"], strict=True):
        frame = int(a)
        if frame in seen:
            continue
        matches = [int(start) for start, end in ranges if start <= a <= b <= end]
        if len(matches) != 1:
            continue
        recording = matches[0]
        if not (dataset / f"episode_{frame:07d}.npz").is_file():
            continue
        seen.add(frame)
        choices["held" if recording in held else "train"].append(dict(frame=frame, recording=recording, task=str(task)))

    phases = (0, 12) if args.smoke else (0, 24, 60)
    count = 6 if args.smoke else args.num_sources
    discovery = 1 if args.smoke else args.discovery_repeats
    confirmation = 1 if args.smoke else args.confirmation_repeats
    held_per_phase = max(1, count // len(phases) // 5)
    train_per_phase = count // len(phases) - held_per_phase
    rows = []
    for split, per_phase in (("train", train_per_phase), ("held", held_per_phase)):
        selected = task_balanced(choices[split], per_phase * len(phases), args.seed)
        for index, row in enumerate(selected):
            frame = row["frame"]
            phase = phases[index % len(phases)]
            row.update(split=split, phase=phase, pilot=args.smoke or (split == "train" and index < len(phases)),
                       source_id=f"{split}_{frame:07d}", frame_sha256=sha256_file(dataset / f"episode_{frame:07d}.npz"),
                       environment_seed=seed(args.seed, "env", frame, bits=32),
                       policy_seed=seed(args.seed, "policy", frame),
                       alternative_seeds=[seed(args.seed, "proposal", frame, k) for k in range(1, args.candidates)],
                       future_seeds=[seed(args.seed, "future", frame, "discover", k) for k in range(discovery)] +
                                    [seed(args.seed, "future", frame, "confirm", k) for k in range(confirmation)],
                       random_candidate=seed(args.seed, "random_choice", frame) % args.candidates)
            rows.append(row)
    rows.sort(key=lambda row: (not row["pilot"], key((args.seed, "dispatch", row["source_id"]))))
    cfg = dict(collection_dir=str(dataset), ckpt_path=str(checkpoint), task_config=str(TASK_CONFIG),
               seed=args.seed, ep_len=36 if args.smoke else 360, smoke=args.smoke,
               candidates=args.candidates, discovery_repeats=discovery, confirmation_repeats=confirmation,
               speed_factor=1.0, horizon=12)
    hashed_paths = [*HERE.glob("*.py"), ROOT / "SwinModel/inference/transformer_agent.py",
                    ROOT / "SwinModel/models/fusion/ModalityFusioner.py", ROOT / "evaluation_calvin.py",
                    ROOT / "evaluation_runtime.py", ROOT / "experiments/denoising_horizon/node_agent.py",
                    ROOT / "experiments/multimodal_horizon/training_data.py",
                    ROOT / "experiments/multimodal_horizon/rollouts.py", TASK_CONFIG,
                    ROOT / "calvin_models/conf/annotations/new_playtable_validation.yaml"]
    hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(hashed_paths)}
    manifest = dict(config=cfg, sources=rows, checkpoint_sha256=sha256_file(checkpoint),
                    annotations_sha256=sha256_file(anns_path), recordings_sha256=sha256_file(ranges_path),
                    code_and_protocol_sha256=hashes)
    manifest["identity"] = key(manifest)
    return manifest


def check_result(value, row, manifest):
    cfg = manifest["config"]
    h = cfg["horizon"]
    if value["identity"] != manifest["identity"] or value["row"] != row:
        raise ValueError(f"Changed source identity: {row['source_id']}")
    if value["status"] == "ended_before_anchor" and 0 < value["steps"] <= row["phase"]:
        return
    plans = np.asarray(value.get("plans", []))
    condition = np.asarray(value.get("condition", []))
    if (value["status"] != "complete" or plans.shape != (cfg["candidates"], 16, 7)
            or condition.shape != (1536,) or not np.isfinite(plans).all() or not np.isfinite(condition).all()
            or (row["pilot"] and value["validation"].get("reversed_order") is not True)):
        raise ValueError(f"Invalid saved proposal set: {row['source_id']}")
    budget = cfg["ep_len"] - row["phase"]
    for trials, future_seed in zip(value["trials"], row["future_seeds"], strict=True):
        if len(trials) != cfg["candidates"] or len({v["future_rng_sha256"] for v in trials}) != 1:
            raise ValueError("Candidate branches are not paired")
        for trial in trials:
            steps = trial["env_steps"]
            if (trial["future_seed"] != future_seed or not 0 < steps <= budget
                    or not isinstance(trial["success"], bool) or (not trial["success"] and steps != budget)
                    or trial["executed_candidate_steps"] != min(h, steps)
                    or trial["later_predictions"] != (steps - 1) // h):
                raise ValueError("Invalid fixed-12 branch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt_path", default=str(CHECKPOINT))
    parser.add_argument("--training_dir")
    parser.add_argument("--num_sources", type=int, default=120)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--candidates", type=int, choices=(2, 4), default=2)
    parser.add_argument("--discovery_repeats", type=int, default=3)
    parser.add_argument("--confirmation_repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=416)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Six sources with a short environment budget for wiring checks")
    parser.add_argument("--plan_only", action="store_true", help="Show the collection plan without launching simulation")
    args = parser.parse_args()
    if args.num_workers < 1 or not 0 <= args.seed < 2**32:
        parser.error("num_workers must be positive and seed must fit uint32")
    if not args.smoke and (args.num_sources < 6 or args.num_sources % 3 or min(args.discovery_repeats, args.confirmation_repeats) < 2):
        parser.error("num_sources must be a multiple of 3 (at least 6), with at least 2 repeats per group")
    manifest = prepare(args)
    cfg = manifest["config"]
    rows = manifest["sources"]
    prefix = "smoke" if cfg["smoke"] else f"sources{len(rows)}_k{cfg['candidates']}"
    output = (args.output_dir or HERE / "runs" / f"{prefix}_{manifest['identity'][:10]}").resolve()
    maximum = sum(len(row["future_seeds"]) * cfg["candidates"] for row in rows)
    print(f"[plan] {len(rows)} sources, K={cfg['candidates']}, at most {maximum} paired branches, workers={args.num_workers}\n[output] {output}", flush=True)
    if args.plan_only:
        return

    with RunLock(output):
        manifest_path = output / "manifest.json"
        if manifest_path.is_file() and read(manifest_path) != manifest:
            raise ValueError("Output already belongs to a different experiment. Use a new output directory.")
        save_json(manifest_path, manifest)
        completed, pending = {}, []
        for row in rows:
            path = output / "sources" / f"{row['source_id']}.json"
            if path.is_file():
                value = read(path)
                check_result(value, row, manifest)
                completed[row["source_id"]] = value
            else:
                pending.append(row)
        print(f"[resume] {len(completed)}/{len(rows)} sources already saved", flush=True)
        started = time.perf_counter()

        def save_result(value):
            row = value["row"]
            value["identity"] = manifest["identity"]
            check_result(value, row, manifest)
            save_json(output / "sources" / f"{row['source_id']}.json", value)
            completed[row["source_id"]] = value
            print(f"[{len(completed)}/{len(rows)}] {row['source_id']} task={row['task']} step={row['phase']} {value['status']}", flush=True)

        collect(cfg, pending, args.num_workers, save_result)
        result = build_report(manifest, [completed[r["source_id"]] for r in rows if r["source_id"] in completed])
        result["current_invocation_seconds"] = time.perf_counter() - started
        save_json(output / "report.json", result)
        if not result["complete"] or not result["verified_pilots"]:
            raise RuntimeError("Collection incomplete or no reachable pilot was verified")
        for name, stats in result["confirmation_groups"].items():
            if stats["nodes"]:
                confirmation = stats["confirmation"]
                native, winner = confirmation["native"], confirmation["discovery_winner"]
                print(f"[confirmation:{name}] nodes={stats['nodes']} native={native['success']}/{native['trials']} "
                      f"discovery_winner={winner['success']}/{winner['trials']} rescued={winner['rescued']} broken={winner['broken']}")
        print(f"[report] {output / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
