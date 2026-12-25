"""Separate whole-task data collection/training and full-benchmark inference."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import traceback

import torch
from omegaconf import OmegaConf

from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
from experiments.horizon_dataset.run_dataset import ROOT, now, read
from experiments.horizon_dataset.selection import key
from experiments.multimodal_horizon.training_data import development_sources
from .features import SCHEMA
from .policy import MODES

HERE = Path(__file__).resolve().parent
SEQUENCE_SHA = "840cb992c69ce9b6d59f6020966b6300c15233f8e0b9667b6486c1962424d308"


def code_hashes():
    paths = set(HERE.glob("*.py"))
    for folder in ("experiments/multimodal_horizon", "experiments/denoising_horizon",
                   "experiments/horizon_dataset", "experiments/horizon_repeats"):
        paths.update((ROOT / folder).glob("*.py"))
    for name in ("evaluation_runtime.py", "evaluation_calvin.py", "eval_worker.py",
                 "SwinModel/inference/transformer_agent.py", "SwinModel/inference/horizon_config.py",
                 "SwinModel/models/fusion/ModalityFusioner.py"):
        paths.add(ROOT / name)
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(paths)}


def benchmark_inputs(cfg):
    sequences = torch.load(cfg["sequence_cache"], map_location="cpu", weights_only=False)
    if (len(sequences) != 1000 or any(len(tasks) != 5 for _, tasks in sequences)
            or hashlib.sha256(json.dumps(sequences).encode()).hexdigest() != cfg["sequences_sha256"]):
        raise ValueError("Expected the verified full cache of 1000 five-task chains")
    if sha256_file(cfg["ckpt_path"]) != cfg["ckpt_sha256"]:
        raise ValueError("Frozen robot checkpoint changed")
    for name, version in cfg["packages"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Package version changed: {name}; activate the training environment")
    return sequences


def prepare(args):
    dataset = Path(read(ROOT / "config_path.json")["CALVIN_dataset_path"])
    training = dataset / "task_D_D/training"
    _, candidates, _ = development_sources(training, args.smoke)
    count, repeats = (8, 1) if args.smoke else (args.num_starts, args.repeats)
    if not 8 <= count <= len(candidates) or repeats < 1:
        raise ValueError(f"Invalid counts: {count} starts (available {len(candidates)}), {repeats} repeats")
    plan = [dict(row, start_id=f"start_{i:05d}") for i, row in enumerate(candidates[:count])]
    for row in plan:
        row["frame_sha256"] = sha256_file(training / f"episode_{row['frame']:07d}.npz")
    train_groups = {r["recording"] for r in plan if r["split"] == "train"}
    held_groups = {r["recording"] for r in plan if r["split"] == "validation"}
    if len(train_groups) < 5 or not held_groups or train_groups & held_groups:
        raise ValueError("Increase starts to obtain at least 5 training recordings and independent validation recordings")
    checkpoint = ROOT / "SwinModel/ckpt/Swin_gated_cross_attention/best_model-second-D_D-Swin-ViT-B-32.pt"
    cfg = dict(seed=416, num_starts=count, repeats=repeats, pilot_starts=1 if args.smoke else 2,
        smoke=args.smoke, ep_len=24 if args.smoke else 360, closed_ep_len=360, cost_weight=0.05,
        protocol="calvin_task_reset", speed_factor=1.0, collection_dir=str(training.resolve()),
        dataset_path=str((dataset / "task_ABC_D").resolve()), sequence_cache=str(ROOT / "eval_sequences_1000.pt"),
        sequences_sha256=SEQUENCE_SHA, ckpt_path=str(checkpoint), ckpt_sha256=sha256_file(checkpoint),
        feature_schema=SCHEMA,
        vocabulary=sorted(OmegaConf.load(ROOT / "calvin_models/conf/annotations/new_playtable_validation.yaml").keys()),
        packages={n: importlib.metadata.version(n) for n in ("torch", "numpy", "diffusers", "pybullet", "scikit-learn")},
        training_files={n: sha256_file(training / n) for n in
                        ("ep_start_end_ids.npy", "lang_annotations/auto_lang_ann.npy", ".hydra/merged_config.yaml")},
        split_policy="Whole source play recordings split before data collection; no benchmark labels used for training",
        branch_policy="Choose 9/12/15 at task start and keep it for the whole task; environment seed fixed per start, policy seed paired per repeat")
    if any(r["first_task"] not in cfg["vocabulary"] for r in plan):
        raise ValueError("Training task is absent from the policy task vocabulary")
    benchmark = benchmark_inputs(cfg)
    indices = [0] if args.smoke else list(range(1000))
    code = code_hashes()
    identity = key((cfg, code, plan, indices, MODES))
    experiment = dict(identity=identity, config=cfg, code_sha256=code, candidate_plan=plan,
                      closed_indices=indices, modes=list(MODES))
    output = HERE / "runs" / (("smoke" if args.smoke else f"starts{count}_r{repeats}") + "_" + identity[:10])
    return experiment, output, benchmark


def trained_run(run_dir, smoke):
    if run_dir is None:
        pattern = "smoke_*/selector_report.json" if smoke else "starts*_r*_*/selector_report.json"
        reports = [p for p in (HERE / "runs").glob(pattern)
                   if (p.parent / "selector.joblib").is_file() and (p.parent / "experiment.json").is_file()]
        if not reports:
            raise SystemExit("No trained task-level selector. Run train.sh first or specify --run_dir.")
        run_dir = max(reports, key=lambda p: p.stat().st_mtime_ns).parent
    experiment = read(run_dir / "experiment.json")
    cfg = experiment["config"]
    if cfg["smoke"] != smoke or (not smoke and experiment["closed_indices"] != list(range(1000))):
        raise ValueError("Formal inference requires a formal training run and all 1000 indices")
    if experiment["code_sha256"] != code_hashes():
        raise ValueError("Experiment code changed since training; do not mix cached labels/weights with new semantics")
    report = read(run_dir / "selector_report.json")
    if report["identity"] != experiment["identity"] or report["selector_sha256"] != sha256_file(run_dir / "selector.joblib"):
        raise ValueError("Training report and selector identity do not match")
    return run_dir, experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train", "infer", "all"), default="train")
    parser.add_argument("--num_starts", type=int, default=900, help="distinct annotated training task starts")
    parser.add_argument("--repeats", type=int, default=3, help="paired policy seeds per task start and candidate")
    parser.add_argument("--num_workers", type=int, default=4, help="parallel inference environments sharing one GPU model")
    parser.add_argument("--run_dir", type=Path, help="infer from this trained run; otherwise latest matching formal run")
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="isolated wiring check; never a formal result")
    args = parser.parse_args()
    if args.num_workers < 1 or (args.run_dir is not None and args.stage != "infer"):
        parser.error("num_workers must be positive; run_dir is only supported for inference")
    os.chdir(ROOT)
    if args.stage == "infer":
        output, experiment = trained_run(args.run_dir.resolve() if args.run_dir else None, args.smoke)
        benchmark = benchmark_inputs(experiment["config"])
    else:
        experiment, output, benchmark = prepare(args)
    cfg = experiment["config"]
    overview = dict(stage=args.stage, output=str(output), starts=cfg["num_starts"],
        branches=cfg["num_starts"] * cfg["repeats"] * 3, training_source=cfg["collection_dir"],
        splits=dict(Counter(r["split"] for r in experiment["candidate_plan"])),
        modes=experiment["modes"], sequences_per_mode=len(experiment["closed_indices"]), num_workers=args.num_workers)
    print(json.dumps(overview, ensure_ascii=False, indent=2), flush=True)
    if args.plan_only:
        return
    with RunLock(output):
        path = output / "experiment.json"
        if path.exists() and read(path) != experiment:
            raise ValueError("Existing output identity differs")
        save_json(path, experiment)
        def progress(stage, **fields):
            save_json(output / "status.json", dict(stage=stage, updated=now(), **fields))
        try:
            if args.stage != "infer":
                from .collection import collect
                from .selector import train
                if not (output / "summary.json").exists() or not read(output / "summary.json")["complete"]:
                    collect(output, experiment, progress)
                if not (output / "selector_report.json").exists() or not (output / "selector.joblib").exists():
                    progress("training")
                    train(output, experiment)
                report = read(output / "selector_report.json")
                progress("trained")
                print("[held-out whole tasks]", json.dumps(report["models"], ensure_ascii=False), flush=True)
                print(f"[TRAINED] {output / 'selector.joblib'}", flush=True)
                if args.stage == "train":
                    return
            from .evaluation import closed_loop
            report = closed_loop(output, experiment, benchmark, progress, args.num_workers)
            progress("complete")
            print("[DONE]", json.dumps(report, ensure_ascii=False), flush=True)
        except Exception:
            progress("failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
