"""Run two selectors over all 1000 sequences, reusing historical fixed12."""
import argparse
import json
import os
from pathlib import Path
import traceback

from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
from experiments.horizon_dataset.run_dataset import ROOT, now
from experiments.task_horizon.run import trained_run, benchmark_inputs
from .baseline import DEFAULT_BASELINE, load_baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--baseline_run", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument("--stage", choices=("infer",), default="infer")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error("num_workers must be positive")
    os.chdir(ROOT)
    output, experiment = trained_run(args.run_dir.resolve() if args.run_dir else None, args.smoke)
    sequences = benchmark_inputs(experiment["config"])
    if args.smoke:
        from experiments.task_horizon.evaluation import closed_loop
        baseline = None
    else:
        from .evaluation import closed_loop
        baseline = load_baseline(args.baseline_run, experiment, sequences)
    print(json.dumps(dict(output=str(output), modes_to_run=experiment["modes"] if args.smoke else
        ["task_lookup", "task_multimodal"], sequences_per_mode=len(experiment["closed_indices"]),
        total_to_run=3 if args.smoke else 2000, reused_fixed12=0 if args.smoke else 1000,
        baseline_source=None if args.smoke else str(args.baseline_run.resolve()),
        num_workers=args.num_workers), ensure_ascii=False, indent=2), flush=True)
    if args.plan_only:
        return
    with RunLock(output):
        save_json(output / "inference_runtime.json", dict(engine="historical_fixed12_reuse_v1",
            code_sha256={p.name: sha256_file(p) for p in Path(__file__).parent.glob("*.py")}))
        def progress(stage, **fields):
            save_json(output / "status.json", dict(stage=stage, updated=now(), **fields))
        try:
            if args.smoke:
                report = closed_loop(output, experiment, sequences, progress, args.num_workers)
            else:
                report = closed_loop(output, experiment, sequences, progress, args.num_workers, baseline)
            progress("complete", done=3 if args.smoke else 2000,
                     total=3 if args.smoke else 2000, reused_fixed12=0 if args.smoke else 1000)
            print("[DONE]", json.dumps(report, ensure_ascii=False), flush=True)
        except Exception:
            progress("failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
