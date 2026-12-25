"""Run one selected policy on all 1,000 chains against the archived fixed-12 policy."""
import argparse
from contextlib import chdir
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import time

import torch

import evaluation_calvin as calvin
from evaluation_runtime import CALVIN_TASK_RESET_ROLLOUT, configure_determinism, make_env
from experiments.denoising_horizon.node_io import RunLock, fingerprint, save_json, sha256_file
from experiments.depth_state_scratch.evaluate import (
    ACTION_HORIZON, CONF, EP_LEN, HISTORICAL_BASELINE, NUM_SEQUENCES, ROOT, checkpoint_tag,
    baseline_agent, historical_fixed12, paired_comparison, smoke_rollout, training_for_evaluation,
)
from SwinModel.inference.transformer_agent import GPTAgent
from . import ARM, ARMS, model, output_dir

# The Motion rollout is unchanged. Preserve its original cache identity across the
# addition of the plain DDPM option. Bump this if MotionAgent or its rollout changes.
MOTION_ROLLOUT = "17fb8d304b3814dbcedf348fbb8e16ca80e7e5cef538a27939256024a576fc4d"


class MotionAgent(GPTAgent):
    def __init__(self, bundle):
        if bundle.get("motion_schema") != model.SCHEMA:
            raise ValueError("Incompatible object-relative motion checkpoint")
        base, head = model.split_motion_state(bundle["model_state_dict"])
        super().__init__(dict(bundle, model_state_dict=base), speed_factor=1,
                         action_horizon=ACTION_HORIZON, horizon_options={"mode": "fixed"})
        net = model.attach_motion(self.actor["noise_pred_net"])
        net.motion.load_state_dict(head, strict=True)
        self.actor["noise_pred_net"] = net.eval()
        self.checkpoint = None
        # GPTAgent computes fusion exactly once for each fresh action chunk.
        self.actor["modality_fusioner"].register_forward_hook(self.motion_condition)

    def motion_condition(self, module, inputs, fused):
        return self.actor["noise_pred_net"].prepare_condition(fused)


def run_policy(report, weights, dataset, workers, smoke, revision):
    configure_determinism(0)
    arm = report["arm"]
    complete = "second" in report
    # An epoch can finish while inference is starting. Load and hash the same snapshot.
    # A plain copy also works on Windows volumes that do not allow hard links.
    with TemporaryDirectory(dir=weights.parent, prefix=".eval-", ignore_cleanup_errors=True) as tmp:
        snapshot = Path(tmp) / weights.name
        copyfile(weights, snapshot)
        bundle = torch.load(snapshot, map_location="cpu", weights_only=True, mmap=True)
        if (bundle["experiment"] != report["experiment"] or bundle["arm"] != arm
                or bundle["stage"] != "second" or bundle.get("next_batch", 0) != 0
                or (complete and bundle["shared_initial_sha256"] != report["second"]["shared_initial_sha256"])):
            raise ValueError(f"Wrong checkpoint: {weights}")
        checkpoint = dict(path=str(weights), kind=weights.stem, epoch=int(bundle["epoch"]),
                          train_loss=float(bundle["train_loss"]), training_complete=complete)
        if weights.stem == "last":
            checkpoint["update"] = int(bundle["update"])
        bundle.pop("optimizer", None)
        agent = MotionAgent(bundle) if arm == ARM else baseline_agent(bundle)
        del bundle
        if not smoke:
            meta = calvin._eval_cache_meta(snapshot, agent.fusion_mode, 1, NUM_SEQUENCES, dataset, seed=0,
                                           action_horizon=ACTION_HORIZON, ep_len=EP_LEN,
                                           rollout_protocol=CALVIN_TASK_RESET_ROLLOUT,
                                           execution_horizon=agent.horizon_config.cache_identity())
    if smoke:
        return smoke_rollout(agent, dataset, arm, task="lift_red_block_table"), checkpoint
    meta.update(ckpt=str(weights), arm=arm, experiment=report["experiment"], evaluation_sha256=revision)
    checkpoint["sha256"] = meta["ckpt_sha256"]
    cache = weights.parents[1] / f"evaluation_{checkpoint_tag(checkpoint)}.json"
    settings = dict(cache_path=cache, cache_meta=meta, seed=0, num_sequences=NUM_SEQUENCES,
                    ep_len=EP_LEN, auto_start=True, rollout_protocol=CALVIN_TASK_RESET_ROLLOUT)
    print(f"[{arm}] {weights.stem} epoch={checkpoint['epoch']} fixed={ACTION_HORIZON} cache={cache}", flush=True)
    if workers > 1:
        return calvin.evaluate_policy_parallel(agent, dataset, CONF, workers, False, **settings), checkpoint
    env = make_env(dataset, show_gui=False)
    try:
        return calvin.evaluate_policy(agent, env, CONF, **settings), checkpoint
    finally:
        env.close()
        env.ownsPhysicsClient = False


def task_deltas(reference, candidate, sequences):
    rows = {}
    for old, new, (_, tasks) in zip(reference, candidate, sequences, strict=True):
        for index, task in enumerate(tasks):
            row = rows.setdefault(task, dict(reached_by_both=0, gained=0, lost=0, chain_delta=0))
            if index <= min(old, new):
                row["reached_by_both"] += 1
                row["gained"] += int(old == index and new > index)
                row["lost"] += int(new == index and old > index)
                if index == min(old, new):
                    row["chain_delta"] += new - old
    return dict(sorted(rows.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, default=ARM)
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error("Expected at least one worker")
    torch.set_num_threads(2)
    run = output_dir(args.run_dir, args.smoke)
    try:
        report, weights = training_for_evaluation(run, args.arm, args.smoke, checkpoint=args.checkpoint)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    if report["options"].get("objective") != (model.SCHEMA if args.arm == ARM else "ddpm"):
        parser.error(f"Unexpected training objective for {args.arm}")
    cfg = json.loads((ROOT / "config_path.json").read_text(encoding="utf-8"))
    dataset = Path(cfg["CALVIN_dataset_path"]) / "task_ABC_D"
    entry = MOTION_ROLLOUT if args.arm == ARM else sha256_file(__file__)
    revision = fingerprint([entry] + [sha256_file(path) for path in (
        Path(model.__file__), ROOT / "SwinModel/inference/transformer_agent.py",
        ROOT / "SwinModel/models/diffusion/diffusion_modules_Swin.py",
        ROOT / "evaluation_calvin.py", ROOT / "evaluation_runtime.py", ROOT / "eval_worker.py")])
    with chdir(ROOT), RunLock(run / "evaluation_lock"):
        reference = None if args.smoke else historical_fixed12(dataset)
        if not args.smoke:
            print(f"[{args.arm}] Reusing stored fixed-12 baseline, evaluating only {NUM_SEQUENCES} chains", flush=True)
        start = time.monotonic()
        scores, checkpoint = run_policy(report, weights, dataset, args.num_workers, args.smoke, revision)
        if args.smoke:
            return
        if len(scores) != NUM_SEQUENCES or any(not 0 <= n <= 5 for n in scores):
            raise RuntimeError("Incomplete CALVIN evaluation, rerun to resume")
        comparison = dict(
            protocol=dict(dataset="task_ABC_D/validation", seed=0, num_sequences=NUM_SEQUENCES,
                          action_horizon=ACTION_HORIZON, ddpm_steps=10, ep_len=EP_LEN,
                          speed_factor=1, rollout=CALVIN_TASK_RESET_ROLLOUT),
            arms={key: calvin._summarize(dict(enumerate(values))) for key, values in (
                ("historical_fixed12", reference), (args.arm, scores))},
            checkpoint=checkpoint, invocation_seconds=time.monotonic() - start,
            reference=dict(path=str(HISTORICAL_BASELINE), sha256=sha256_file(HISTORICAL_BASELINE)),
            paired=paired_comparison(reference, scores),
            by_task=task_deltas(reference, scores, calvin._load_or_cache_sequences(NUM_SEQUENCES)))
        path = run / f"comparison_{checkpoint_tag(checkpoint)}.json"
        save_json(path, comparison)
        print(f"[comparison] {path}", flush=True)
        print(json.dumps({k: comparison[k] for k in ("arms", "paired")}, indent=2))


if __name__ == "__main__":
    main()
