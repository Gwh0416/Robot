"""Evaluate one outcome-weighted DDPM checkpoint on the full CALVIN test set."""

import argparse
from contextlib import chdir
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch

import evaluation_calvin as calvin
from evaluation_runtime import CALVIN_TASK_RESET_ROLLOUT, configure_determinism, make_env
from experiments.denoising_horizon.node_io import RunLock, fingerprint, save_json, sha256_file
from experiments.depth_state_scratch.evaluate import (
    ACTION_HORIZON, CONF, EP_LEN, HISTORICAL_BASELINE, NUM_SEQUENCES, ROOT, baseline_agent,
    checkpoint_tag, historical_fixed12, paired_comparison, smoke_rollout, training_for_evaluation,
)
from .train import output_dir, training_root


DDPM_STEPS = 10


def fixed12_agent(bundle, expected_initial):
    if expected_initial is not None and bundle["shared_initial_sha256"] != expected_initial:
        raise ValueError("The evaluated checkpoint was not initialized from the archived fixed-12 policy.")
    agent = baseline_agent(bundle)
    scheduler = agent.noise_scheduler.config
    if (agent.num_diffusion_iters != DDPM_STEPS or scheduler.num_train_timesteps != DDPM_STEPS
            or scheduler.prediction_type != "epsilon" or scheduler.beta_schedule != "squaredcos_cap_v2"):
        raise ValueError("Expected the original 10-step CALVIN DDPM scheduler.")
    return agent


def evaluate_checkpoint(arm, report, weights, dataset, workers, smoke, initial_sha, revision):
    configure_determinism(0)
    training_complete = "second" in report
    # Copy the epoch-end file to a portable snapshot. Some Windows volumes deny hard links.
    with TemporaryDirectory(dir=weights.parent, prefix=".eval-", ignore_cleanup_errors=True) as directory:
        snapshot = Path(directory) / weights.name
        copyfile(weights, snapshot)
        bundle = torch.load(snapshot, map_location="cpu", weights_only=True, mmap=True)
        if (bundle["experiment"] != report["experiment"] or bundle["stage"] != "second" or bundle["arm"] != arm
                or bundle["next_batch"] != 0
                or (training_complete and bundle["shared_initial_sha256"] != report["second"]["shared_initial_sha256"])):
            raise ValueError(f"Wrong epoch-end checkpoint for {arm}: {weights}")
        checkpoint = dict(path=str(weights), kind=weights.stem, epoch=int(bundle["epoch"]),
                          update=int(bundle["update"]), train_loss=float(bundle["train_loss"]),
                          training_complete=training_complete)
        bundle.pop("optimizer", None)
        model = fixed12_agent(bundle, initial_sha)
        model.checkpoint = None
        del bundle
        if not smoke:
            meta = calvin._eval_cache_meta(snapshot, model.fusion_mode, 1, NUM_SEQUENCES, dataset, seed=0,
                                          action_horizon=ACTION_HORIZON, ep_len=EP_LEN,
                                          rollout_protocol=CALVIN_TASK_RESET_ROLLOUT,
                                          execution_horizon=model.horizon_config.cache_identity())
    if smoke:
        return smoke_rollout(model, dataset, arm), checkpoint

    meta.update(ckpt=str(weights), arm=arm, experiment=report["experiment"], evaluation_sha256=revision)
    checkpoint["sha256"] = meta["ckpt_sha256"]
    cache = weights.parents[1] / f"evaluation_{checkpoint_tag(checkpoint)}.json"
    settings = dict(cache_path=cache, cache_meta=meta, seed=0, num_sequences=NUM_SEQUENCES,
                    ep_len=EP_LEN, auto_start=True, rollout_protocol=CALVIN_TASK_RESET_ROLLOUT)
    print(f"[{arm}] {weights.stem} epoch={checkpoint['epoch']}, {NUM_SEQUENCES} chains, "
          f"fixed {ACTION_HORIZON}, cache={cache}", flush=True)
    if workers > 1:
        return calvin.evaluate_policy_parallel(model, dataset, CONF, workers, False, **settings), checkpoint
    env = make_env(dataset, show_gui=False)
    try:
        return calvin.evaluate_policy(model, env, CONF, **settings), checkpoint
    finally:
        env.close()
        env.ownsPhysicsClient = False


def compare_tasks(reference, candidate, sequences):
    stats = {}
    for old, new, (_, tasks) in zip(reference, candidate, sequences, strict=True):
        for index, task in enumerate(tasks):
            counts = stats.setdefault(task, dict(reached_by_both=0, gained=0, lost=0))
            if min(old, new) >= index:
                counts["reached_by_both"] += 1
                counts["gained"] += old == index and new > index
                counts["lost"] += new == index and old > index
    return dict(sorted(stats.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--mode", choices=("weighted", "uniform"), default="weighted")
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error("Expected at least one worker")
    torch.set_num_threads(2)
    run = training_root(output_dir(args.run_dir, args.smoke), args.smoke)
    try:
        report, weights = training_for_evaluation(run, args.mode, args.smoke, checkpoint=args.checkpoint)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    options = json.loads((ROOT / "config_path.json").read_text(encoding="utf-8"))
    dataset = Path(options["CALVIN_dataset_path"]) / "task_ABC_D"
    if not (dataset / "validation").is_dir():
        parser.error(f"Missing CALVIN split at {dataset / 'validation'}")
    revision = fingerprint([sha256_file(ROOT / filename) for filename in (
        "SwinModel/inference/transformer_agent.py", "evaluation_calvin.py", "evaluation_runtime.py", "eval_worker.py",
    )])
    with chdir(ROOT), RunLock(run / args.mode / "evaluation_lock"):
        reference = None
        initial_sha = None
        if not args.smoke:
            reference = historical_fixed12(dataset)
            initial_sha = json.loads(HISTORICAL_BASELINE.read_text(encoding="utf-8"))["meta"]["ckpt_sha256"]
        results, checkpoint = evaluate_checkpoint(
            args.mode, report, weights, dataset, args.num_workers, args.smoke, initial_sha, revision,
        )
        if args.smoke:
            return
        if len(results) != NUM_SEQUENCES:
            raise RuntimeError("The full 1,000-chain result is incomplete")
        comparison = dict(
            protocol=dict(dataset="task_ABC_D/validation", seed=0, num_sequences=NUM_SEQUENCES,
                          action_horizon=ACTION_HORIZON, ddpm_steps=DDPM_STEPS, ep_len=EP_LEN,
                          speed_factor=1, rollout=CALVIN_TASK_RESET_ROLLOUT),
            arms={name: calvin._summarize(dict(enumerate(values))) for name, values in (
                ("historical_fixed12", reference), (args.mode, results),
            )},
            checkpoint=checkpoint,
            reference=dict(cache=str(HISTORICAL_BASELINE), sha256=sha256_file(HISTORICAL_BASELINE),
                           checkpoint_sha256=initial_sha),
            paired=paired_comparison(reference, results),
            by_task=compare_tasks(reference, results, calvin._load_or_cache_sequences(NUM_SEQUENCES)),
        )
        path = run / args.mode / f"comparison_{checkpoint_tag(checkpoint)}.json"
        save_json(path, comparison)
        for name, summary in comparison["arms"].items():
            rates = " ".join(f"SR{index}={summary[f'task{index}_success']:.1%}" for index in range(1, 6))
            print(f"[{name}] AvgLen={summary['avg_length']:.3f} {rates}", flush=True)
        paired = comparison["paired"]
        print(f"[paired] improved={paired['chains_improved']} regressed={paired['chains_regressed']} "
              f"SR5 rescued={paired['sr5_rescued']} lost={paired['sr5_lost']}", flush=True)
        print(f"[comparison] {path}", flush=True)


if __name__ == "__main__":
    main()
