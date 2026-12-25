"""Parallel training entry point, compatible with the original serial run identity."""
import argparse
import json
import os
from pathlib import Path
import traceback


def main():
    # Keep heavy policy imports out of multiprocessing worker initialization.
    from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
    from experiments.horizon_dataset.run_dataset import ROOT, now, read
    from experiments.task_horizon import run as original

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train",), default="train")
    parser.add_argument("--num_starts", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--num_workers", type=int, default=4, help="parallel collection environments; one shared GPU model")
    parser.add_argument("--run_dir", type=Path, help="continue an existing serial or parallel training directory")
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error("num_workers must be positive")
    os.chdir(ROOT)
    if args.run_dir is None:
        args.num_starts = args.num_starts if args.num_starts is not None else 900
        args.repeats = args.repeats if args.repeats is not None else 3
        experiment, output, _ = original.prepare(args)
    else:
        output = args.run_dir.resolve()
        experiment = read(output / "experiment.json")
        cfg = experiment["config"]
        if cfg["smoke"] != args.smoke or experiment["code_sha256"] != original.code_hashes():
            raise ValueError("Original experiment semantics changed; cannot mix cached training branches")
        if (args.num_starts is not None and args.num_starts != cfg["num_starts"]
                or args.repeats is not None and args.repeats != cfg["repeats"]):
            raise ValueError("Cannot change data size/repeats when resuming an existing directory")
        for name, sha in cfg["training_files"].items():
            if sha256_file(Path(cfg["collection_dir"]) / name) != sha:
                raise ValueError(f"Training source changed: {name}")
        original.benchmark_inputs(cfg)
    cfg = experiment["config"]
    print(json.dumps(dict(stage="train", output=str(output), starts=cfg["num_starts"],
        branches=cfg["num_starts"] * cfg["repeats"] * 3, num_workers=args.num_workers,
        resume_compatible_with_original=True), indent=2), flush=True)
    if args.plan_only:
        return
    with RunLock(output):
        path = output / "experiment.json"
        if path.exists() and read(path) != experiment:
            raise ValueError("Existing run has a different identity")
        if not path.exists():
            save_json(path, experiment)
        save_json(output / "collection_runtime.json", dict(updated=now(), num_workers=args.num_workers,
            engine="shared_gpu_independent_environment_v1", original_identity=experiment["identity"],
            code_sha256={str(p.relative_to(ROOT)): sha256_file(p) for p in Path(__file__).parent.glob("*.py")}))
        def progress(stage, **fields):
            save_json(output / "status.json", dict(stage=stage, updated=now(), **fields))
        try:
            summary_path = output / "summary.json"
            if not summary_path.exists() or not read(summary_path)["complete"]:
                if args.num_workers == 1:
                    from experiments.task_horizon.collection import collect
                    collect(output, experiment, progress)
                else:
                    from .dataset import collect
                    collect(output, experiment, progress, args.num_workers)
            if not (output / "selector_report.json").exists() or not (output / "selector.joblib").exists():
                from experiments.task_horizon.selector import train
                progress("training")
                train(output, experiment)
            report = read(output / "selector_report.json")
            if report["identity"] != experiment["identity"] or report["selector_sha256"] != sha256_file(output / "selector.joblib"):
                raise ValueError("Selector and training report do not match")
            progress("trained")
            print("[held-out whole tasks]", json.dumps(report["models"], ensure_ascii=False), flush=True)
            print(f"[TRAINED] {output / 'selector.joblib'}", flush=True)
        except Exception:
            progress("failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
