# 用途：锁定互斥场景和数据身份，一键采集、训练、验证，并按阶段断点续跑。
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import traceback

import torch
from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
from experiments.horizon_dataset.run_dataset import ROOT, now, read
from experiments.horizon_dataset.selection import key
from .training_data import development_sources

HERE = Path(__file__).resolve().parent
PREVIOUS = ROOT / "experiments/horizon_dataset/runs/nodes150_r3_4e241736ab"


def benchmark_inputs(cfg):
    cache = torch.load(cfg["sequence_cache"], map_location="cpu", weights_only=False)
    if (len(cache) != 1000 or any(len(tasks) != 5 for _, tasks in cache)
            or hashlib.sha256(json.dumps(cache).encode()).hexdigest() != cfg["sequences_sha256"]):
        raise ValueError("Expected the verified cache of 1000 five-task chains")
    if sha256_file(cfg["ckpt_path"]) != cfg["ckpt_sha256"]:
        raise ValueError("Checkpoint differs from the existing node data")
    if any(importlib.metadata.version(k) != v for k, v in cfg["packages"].items()):
        raise ValueError("Activate the matching Robot environment")
    return cache


def prepare(args):
    prior = read(PREVIOUS / "experiment.json")
    base = prior["config"]
    cache = benchmark_inputs(base)
    for name, sha in prior["code_sha256"].items():
        if sha256_file(ROOT / name.replace("\\", "/")) != sha:
            raise ValueError(f"Collection code differs from existing data: {name}")
    training_dir = Path(read(ROOT / "config_path.json")["CALVIN_dataset_path"]) / "task_D_D/training"
    sources, plan, exclusions = development_sources(training_dir, args.smoke)
    closed_ids = [0] if args.smoke else list(range(len(cache)))
    n, repeats = (8, 1) if args.smoke else (args.new_nodes, args.repeats)
    if not 8 <= n <= len(plan)*3 or repeats < 1:
        raise ValueError(f"Invalid node/repeat counts: {n}, {repeats}")
    source_files = ("ep_start_end_ids.npy", "lang_annotations/auto_lang_ann.npy", ".hydra/merged_config.yaml")
    cfg = dict(base, num_nodes=n, repeats=repeats, pilot_nodes=min(3, n), selection_seed=41611,
               repeat_seed=41611, candidate_plan_sha256=key(plan), protocol="calvin_task_reset",
               collection_dir=str(training_dir.resolve()), training_files={f: sha256_file(training_dir / f) for f in source_files},
               split_policy="development from task_D_D/training, split by play recording; frozen selector on benchmark cache",
               sklearn=importlib.metadata.version("scikit-learn"), smoke=args.smoke)
    if args.smoke:
        cfg.update(phase_steps=[0], nodes_per_sequence=1, ep_len=24, min_remaining=15, pilot_nodes=1)
    cfg["closed_ep_len"] = base["ep_len"]
    code = dict(prior["code_sha256"])
    for path in HERE.glob("*.py"):
        code[str(path.relative_to(ROOT))] = sha256_file(path)
    identity = key((cfg, code, plan, closed_ids))
    output = HERE / "runs" / (("smoke" if args.smoke else f"nodes{n}_r{repeats}") + "_" + identity[:10])
    experiment = dict(identity=identity, config=cfg, code_sha256=code, exclusions=exclusions,
                      candidate_plan=plan, closed_indices=closed_ids, closed_scenes=sorted({key(cache[i][0]) for i in closed_ids}))
    return sources, cache, experiment, output


def trained_run(run_dir, smoke):
    if run_dir is None:
        pattern = "smoke_*/selector_report.json" if smoke else "nodes*_r*_*/selector_report.json"
        reports = [p for p in (HERE / "runs").glob(pattern)
                   if (p.parent / "selector.joblib").is_file() and (p.parent / "experiment.json").is_file()]
        if not reports:
            raise SystemExit("No completed training run found. Run train.sh first, or pass --run_dir.")
        run_dir = max(reports, key=lambda p: (p.stat().st_mtime_ns, p.parent.name)).parent
    if not all((run_dir / name).is_file() for name in ("experiment.json", "selector_report.json", "selector.joblib")):
        raise SystemExit(f"Missing completed training artifacts in {run_dir}. Finish train.sh first.")
    experiment = read(run_dir / "experiment.json")
    cfg = experiment["config"]
    if cfg["smoke"] != smoke or (not smoke and experiment["closed_indices"] != list(range(1000))):
        raise SystemExit("Inference requires a matching training run: formal runs evaluate all 1000 indices; smoke runs require --smoke.")
    if cfg["sklearn"] != importlib.metadata.version("scikit-learn"):
        raise SystemExit("Use the training run's scikit-learn version to load its selector.")
    return run_dir, experiment


def main():
    parser = argparse.ArgumentParser(description="Frozen SwinRobo multimodal execution-horizon experiment")
    parser.add_argument("--stage", choices=("all", "train", "infer"), default="all")
    parser.add_argument("--run_dir", type=Path, help="infer from this completed training run (default: most recently trained)")
    parser.add_argument("--new_nodes", type=int, default=450)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=4, help="closed-loop environment processes sharing one GPU model")
    parser.add_argument("--plan_only", action="store_true", help="check inputs and splits without loading the policy")
    parser.add_argument("--smoke", action="store_true", help="engineering check only: eight training starts and one pilot chain")
    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error("--num_workers must be positive")
    if args.run_dir is not None:
        if args.stage != "infer":
            parser.error("--run_dir applies only to inference")
        args.run_dir = args.run_dir.resolve()
    os.chdir(ROOT)
    if args.stage == "infer":
        output, experiment = trained_run(args.run_dir, args.smoke)
        benchmark = benchmark_inputs(experiment["config"])
    else:
        sources, benchmark, experiment, output = prepare(args)
    cfg = experiment["config"]
    plan = dict(stage=args.stage, output=str(output), selector=str(output / "selector.joblib"))
    if args.stage != "infer":
        plan.update(training_source=cfg["collection_dir"], new_nodes=cfg["num_nodes"],
                    new_branches=cfg["num_nodes"]*cfg["repeats"]*3,
                    candidate_training_starts=len(experiment["candidate_plan"]))
    if args.stage != "train":
        plan.update(closed_scenes=len(experiment["closed_scenes"]), closed_sequences=len(experiment["closed_indices"]),
                    num_workers=args.num_workers)
    print(json.dumps(plan, indent=2), flush=True)
    if args.plan_only:
        return
    with RunLock(output):
        path = output / "experiment.json"
        if path.exists() and read(path) != experiment:
            raise ValueError("Existing run has a different identity")
        if not path.exists():
            save_json(path, experiment)
        def progress(stage, **extra):
            save_json(output / "status.json", dict(stage=stage, updated=now(), **extra))
        try:
            if args.stage != "infer":
                if not (output / "summary.json").exists() or not read(output / "summary.json")["complete"]:
                    from .rollouts import collect
                    collect(output, experiment, sources, progress)
                if not (output / "selector_report.json").exists() or not (output / "selector.joblib").exists():
                    from .selector import train
                    progress("training")
                    train(output)
                    progress("trained")
                print("[held-out nodes]", json.dumps(read(output / "selector_report.json")["models"]["state_action"]["held"]), flush=True)
                print(f"[TRAINED] {output / 'selector.joblib'}", flush=True)
                if args.stage == "train":
                    return
            report_path = output / "closed_loop.json"
            report = read(report_path) if report_path.exists() else {}
            if (report.get("experiment_identity") != experiment["identity"]
                    or report.get("selector_sha256") != sha256_file(output / "selector.joblib")):
                from .rollouts import closed_loop
                progress("closed_loop")
                report = closed_loop(output, experiment, benchmark, progress, num_workers=args.num_workers)
            print("[closed-loop]", json.dumps(report), flush=True)
            progress("complete")
            print(f"[DONE] {output}", flush=True)
        except Exception:
            progress("failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
