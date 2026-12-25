"""Evaluate contact-phase Flow against the saved standard Flow and fixed-12 runs."""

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
from experiments.flow_scratch.evaluate import FlowAgent
from experiments.flow_scratch.flow_matching import EULER_STEPS
from .prior import OBJECTIVE, TASKS, TASK_INDEX, PhasePrior, robot_features
from .train import output_dir


STANDARD_FLOW_REFERENCE = ROOT / (
    "experiments/flow_scratch/runs/b32_stage_batch/flow/evaluation_last_epoch15_update217560_af792648a614.json"
)
PROTOCOL_KEYS = ("protocol_version", "seed", "num_sequences", "dataset_path", "sequences_sha256",
                 "action_horizon", "ep_len", "speed_factor", "fusion_mode", "rollout_protocol",
                 "model_reset", "slider_extra_steps", "language_condition")


class ContactFlowAgent(FlowAgent):
    def __init__(self, bundle):
        super().__init__(bundle)
        if bundle["condition_schema"] != OBJECTIVE:
            raise ValueError("Expected a contact-phase Flow checkpoint")
        self.phase_prior = PhasePrior().to(self.device).eval()
        self.phase_prior.load_state_dict(bundle["condition_state_dict"], strict=True)

    def _initial_action_sample(self, obs, language, condition):
        noise = super()._initial_action_sample(obs, language, condition)
        task = TASK_INDEX.get(language, 0)
        if task == 0:
            return noise
        state = torch.as_tensor(robot_features(obs["robot_obs"]), device=self.device)[None]
        logits = self.phase_prior.phase_logits(condition, state)
        task = torch.tensor([task], dtype=torch.long, device=self.device)
        return self.phase_prior.initial_sample(noise, task, logits)


def standard_flow_scores(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    baseline = json.loads(HISTORICAL_BASELINE.read_text(encoding="utf-8"))
    if report["meta"].get("arm") != "flow" or any(report["meta"].get(k) != baseline["meta"][k] for k in PROTOCOL_KEYS):
        raise ValueError(f"Standard Flow reference does not use the fixed-12 protocol: {path}")
    scores = {int(index): score for index, score in report["results"].items()}
    if sorted(scores) != list(range(NUM_SEQUENCES)) or any(type(s) is not int or not 0 <= s <= 5 for s in scores.values()):
        raise ValueError(f"Standard Flow reference does not contain all {NUM_SEQUENCES} chains: {path}")
    return [scores[i] for i in range(NUM_SEQUENCES)]


def compare_push_tasks(reference, candidate, sequences):
    stats = {task: dict(reached_by_both=0, gained=0, lost=0) for task in TASKS[1:]}
    for old, new, (_, tasks) in zip(reference, candidate, sequences, strict=True):
        for index, task in enumerate(tasks):
            if min(old, new) < index:
                break
            if task in stats:
                stats[task]["reached_by_both"] += 1
                stats[task]["gained"] += new > index and old == index
                stats[task]["lost"] += old > index and new == index
    return {"total": {key: sum(row[key] for row in stats.values())
                      for key in ("reached_by_both", "gained", "lost")}, "by_task": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--flow_reference", type=Path, default=STANDARD_FLOW_REFERENCE)
    parser.add_argument("--checkpoint", choices=("best", "last"), default="last")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error("Expected at least one worker")
    torch.set_num_threads(2)
    run = output_dir(args.run_dir, args.smoke)
    reference = args.flow_reference.resolve()
    try:
        report, weights = training_for_evaluation(run, "contact_flow", args.smoke, checkpoint=args.checkpoint)
        standard = None if args.smoke else standard_flow_scores(reference)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    if report["options"].get("objective") != OBJECTIVE:
        parser.error("Expected a contact-phase Flow training run")

    dataset_root = json.loads((ROOT / "config_path.json").read_text(encoding="utf-8"))["CALVIN_dataset_path"]
    dataset = Path(dataset_root) / "task_ABC_D"
    revision = fingerprint([sha256_file(path) for path in (
        Path(__file__), Path(__file__).with_name("prior.py"), ROOT / "SwinModel/inference/transformer_agent.py")])
    with chdir(ROOT), RunLock(run / "evaluation_lock"):
        baseline = None if args.smoke else historical_fixed12(dataset)
        print(f"[contact_flow] {EULER_STEPS} Euler steps per prediction, execute {ACTION_HORIZON}", flush=True)
        results, checkpoint = evaluate_one("contact_flow", report, weights, dataset, args.num_workers, args.smoke,
                                           agent_factory=ContactFlowAgent, rollout_revision=revision,
                                           smoke_task="push_red_block_right")
        if args.smoke:
            return
        if len(results) != NUM_SEQUENCES:
            raise RuntimeError("The full 1,000-chain result is incomplete")
        sequences = calvin._load_or_cache_sequences(NUM_SEQUENCES)
        comparison = dict(
            arms={name: calvin._summarize(dict(enumerate(values))) for name, values in (
                ("historical_fixed12", baseline), ("standard_flow", standard), ("contact_flow", results))},
            checkpoints={"contact_flow": checkpoint}, objective=OBJECTIVE, euler_steps=EULER_STEPS,
            paired_vs_standard_flow=paired_comparison(standard, results),
            paired_vs_historical_fixed12=paired_comparison(baseline, results),
            push_vs_standard_flow=compare_push_tasks(standard, results, sequences),
            push_vs_historical_fixed12=compare_push_tasks(baseline, results, sequences),
            references={"standard_flow": dict(path=str(reference), sha256=sha256_file(reference)),
                        "historical_fixed12": dict(path=str(HISTORICAL_BASELINE), sha256=sha256_file(HISTORICAL_BASELINE))},
        )
        path = run / f"comparison_{checkpoint_tag(checkpoint)}.json"
        save_json(path, comparison)
        print(f"[comparison] {path}", flush=True)
        print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
