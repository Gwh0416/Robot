"""Evaluate standard Flow SwinRobo on the 1,000 canonical CALVIN chains."""

import argparse
from contextlib import chdir
import json
from pathlib import Path

import torch

import evaluation_calvin as calvin
from experiments.denoising_horizon.node_io import RunLock, fingerprint, save_json, sha256_file
from experiments.depth_state_scratch.evaluate import (
    ACTION_HORIZON, HISTORICAL_BASELINE, NUM_SEQUENCES, ROOT, checkpoint_tag, evaluate_one,
    historical_fixed12, paired_comparison, training_for_evaluation,
)
from SwinModel.inference.transformer_agent import GPTAgent

from .flow_matching import EULER_STEPS, OBJECTIVE, EulerScheduler
from .train import output_dir


class FlowAgent(GPTAgent):
    def __init__(self, bundle):
        super().__init__(bundle, speed_factor=1, action_horizon=ACTION_HORIZON, horizon_options={"mode": "fixed"})
        self.num_diffusion_iters = EULER_STEPS
        self.noise_scheduler = EulerScheduler(self.device)

    def step(self, obs, language):
        return super().step(obs, language).clip(-1, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--checkpoint", choices=("best", "last"), default="last")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error("Expected at least one worker")
    torch.set_num_threads(2)
    run = output_dir(args.run_dir, args.smoke)
    try:
        report, weights = training_for_evaluation(run, "flow", args.smoke, checkpoint=args.checkpoint)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    if report["options"].get("objective") != OBJECTIVE:
        parser.error("Expected a standard Flow Matching training run")
    dataset_root = json.loads((ROOT / "config_path.json").read_text(encoding="utf-8"))["CALVIN_dataset_path"]
    dataset = Path(dataset_root) / "task_ABC_D"
    revision = fingerprint([sha256_file(Path(__file__)), sha256_file(Path(__file__).with_name("flow_matching.py"))])
    with chdir(ROOT), RunLock(run / "evaluation_lock"):
        baseline = None if args.smoke else historical_fixed12(dataset)
        print(f"[flow] {EULER_STEPS} Euler steps per prediction, execute {ACTION_HORIZON}", flush=True)
        results, checkpoint = evaluate_one("flow", report, weights, dataset, args.num_workers, args.smoke,
                                           agent_factory=FlowAgent, rollout_revision=revision)
        if args.smoke:
            return
        if len(results) != NUM_SEQUENCES:
            raise RuntimeError("The full 1,000-chain result is incomplete")
        comparison = dict(
            arms={name: calvin._summarize(dict(enumerate(values)))
                  for name, values in (("historical_fixed12", baseline), ("flow", results))},
            checkpoints={"flow": checkpoint}, objective=OBJECTIVE, euler_steps=EULER_STEPS,
            paired=paired_comparison(baseline, results),
            reference=dict(cache=str(HISTORICAL_BASELINE), sha256=sha256_file(HISTORICAL_BASELINE)),
        )
        path = run / f"comparison_historical_{checkpoint_tag(checkpoint)}.json"
        save_json(path, comparison)
        print(f"[comparison] {path}", flush=True)
        print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
