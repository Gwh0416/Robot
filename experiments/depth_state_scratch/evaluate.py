"""Compare the depth and state policy with fixed-12 results on 1,000 CALVIN chains."""

import argparse
import gc
import json
from contextlib import chdir
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch

import evaluation_calvin as calvin
from evaluation_runtime import CALVIN_TASK_RESET_ROLLOUT, configure_determinism, make_env
from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
from SwinModel.inference.horizon_config import resolve_vision_encoder
from SwinModel.inference.transformer_agent import GPTAgent
from SwinModel.models.fusion.ModalityFusioner import DEFAULT_FUSION_MODE
from .condition import DepthStateCondition, SCHEMA, encode_observation
from .train import ARMS, DEFAULT_VISION_ENCODER, ROOT, VISION_ENCODERS, output_dir


NUM_SEQUENCES = 1000
ACTION_HORIZON = 12
EP_LEN = 360
CONF = ROOT / "calvin_models/conf"
HISTORICAL_BASELINE = ROOT / (
    "eval_results/Swin_gated_cross_attention-D_D-12-ViT-B-32-reset-task-reset-v2-a0cb26ef3399.json"
)
PREVIOUS_DEPTH = Path(__file__).resolve().parent / (
    "runs/b32_train_loss/depth_state/evaluation_last_epoch15_update217560_16a79413b44e.json"
)
# Preserve rollout caches across changes to comparison and reporting. Bump if rollouts change.
ROLLOUT_REVISION = "5dc5cb04e195cfd6cc579858d2a99d7de0769c3ba5afa1ea8b3eeeee85d88dd1"


class DepthStateAgent(GPTAgent):
    def __init__(self, bundle):
        super().__init__(bundle, speed_factor=1, action_horizon=ACTION_HORIZON,
                         horizon_options={"mode": "fixed"})
        if bundle["condition_schema"] != SCHEMA:
            raise ValueError("Incompatible depth and robot-state encoding")
        self.adapter = DepthStateCondition().to(self.device).eval()
        self.adapter.load_state_dict(bundle["condition_state_dict"], strict=True)
        self.current = None
        self.actor["modality_fusioner"].register_forward_hook(self.condition_with_geometry)

    def condition_with_geometry(self, _module, _inputs, fused):
        return self.adapter(fused, *self.current)

    @torch.no_grad()
    def step(self, obs, language):
        if self.action_output_num == 0:
            depths = obs["depth_obs"]
            encoded = encode_observation(depths["depth_static"], depths["depth_gripper"], obs["robot_obs"])
            self.current = tuple(torch.as_tensor(value, device=self.device)[None] for value in encoded)
        try:
            return super().step(obs, language)
        finally:
            self.current = None


def training_for_evaluation(run, arm, smoke, require_complete=False, checkpoint="best"):
    arm_dir = run / arm
    weights = arm_dir / "second" / f"{checkpoint}.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"No stage-2 {checkpoint} checkpoint for {arm} at {weights}.")
    status = arm_dir / "complete.json"
    if not status.is_file():
        if require_complete:
            raise RuntimeError(f"The matched comparison requires completed training for {arm}. Missing {status}.")
        status = arm_dir / "training.json"
    report = json.loads(status.read_text(encoding="utf-8"))
    if report["options"]["smoke"] != smoke or report["arm"] != arm:
        raise ValueError(f"The training mode does not match this evaluation: {status}")
    return report, weights


def historical_fixed12(dataset):
    stored = json.loads(HISTORICAL_BASELINE.read_text(encoding="utf-8"))
    expected = calvin._eval_cache_meta(stored["meta"]["ckpt"], DEFAULT_FUSION_MODE, 1, NUM_SEQUENCES, dataset,
                                      seed=0, action_horizon=ACTION_HORIZON, ep_len=EP_LEN,
                                      rollout_protocol=CALVIN_TASK_RESET_ROLLOUT)
    scores, _, _ = calvin._load_eval_cache(HISTORICAL_BASELINE, expected)
    if sorted(scores) != list(range(NUM_SEQUENCES)) or any(not 0 <= score <= 5 for score in scores.values()):
        raise ValueError(f"Historical fixed-12 results do not cover the 1,000 matching chains: {HISTORICAL_BASELINE}")
    return [scores[index] for index in range(NUM_SEQUENCES)]


def previous_depth_scores():
    """Use the previous Depth + State run only for the same fixed-12 chains."""
    if not PREVIOUS_DEPTH.is_file():
        return None
    # historical_fixed12 has already verified this reference against the current dataset.
    meta = json.loads(HISTORICAL_BASELINE.read_text(encoding="utf-8"))["meta"]
    expected = {key: value for key, value in meta.items() if key not in ("ckpt", "ckpt_sha256", "updated")}
    expected.update(arm="depth_state", evaluation_sha256=ROLLOUT_REVISION,
                    ckpt_sha256="16a79413b44e3d1c72f4a6ae1fb7ecd142210b2ae5d8cef6a60d0d243ebba510")
    scores, _, _ = calvin._load_eval_cache(PREVIOUS_DEPTH, expected)
    if sorted(scores) != list(range(NUM_SEQUENCES)) or any(not 0 <= score <= 5 for score in scores.values()):
        return None
    return [scores[index] for index in range(NUM_SEQUENCES)]


def checkpoint_tag(checkpoint):
    epoch = f"epoch{checkpoint['epoch']:02d}"
    if checkpoint["kind"] == "last":
        epoch = f"last_{epoch}_update{checkpoint['update']}"
    return f"{epoch}_{checkpoint['sha256'][:12]}"


def baseline_agent(bundle):
    return GPTAgent(bundle, speed_factor=1, action_horizon=ACTION_HORIZON, horizon_options={"mode": "fixed"})


def evaluate_one(arm, report, weights, dataset, workers, smoke, *, agent_factory=None,
                 rollout_revision=ROLLOUT_REVISION, smoke_task=None):
    configure_determinism(0)
    training_complete = "second" in report
    # Windows 上临时快照的硬链接偶尔会被杀毒/索引等进程短暂占用，删除时会报 WinError 32。
    # 清理失败不应中断评测；上次残留的目录在本次评测开始前清掉。
    for stale in weights.parent.glob(".eval-*"):
        shutil.rmtree(stale, ignore_errors=True)
    with TemporaryDirectory(dir=weights.parent, prefix=".eval-", ignore_cleanup_errors=True) as directory:
        snapshot = Path(directory) / weights.name
        # Training replaces saved checkpoints atomically. Load and hash the same snapshot.
        try:
            os.link(weights, snapshot)
        except OSError:
            # Some Windows volumes or accounts do not allow hard links.
            shutil.copyfile(weights, snapshot)
        bundle = torch.load(snapshot, map_location="cpu", weights_only=True)
        if (bundle["experiment"] != report["experiment"] or bundle["stage"] != "second" or bundle["arm"] != arm
                or (training_complete and bundle["shared_initial_sha256"] != report["second"]["shared_initial_sha256"])):
            raise ValueError(f"Wrong checkpoint for {arm}: {weights}")
        if "vision_encoder" in report["options"]:
            resolve_vision_encoder(bundle, report["options"]["vision_encoder"])
        checkpoint = dict(path=str(weights), kind=weights.stem, epoch=int(bundle["epoch"]),
                          training_complete=training_complete)
        if weights.stem == "last":
            completed_epochs = checkpoint["epoch"]
            next_batch = int(bundle["next_batch"])
            checkpoint.update(epoch=completed_epochs + int(next_batch > 0), completed_epochs=completed_epochs,
                              next_batch=next_batch, update=int(bundle["update"]))
            bundle.pop("optimizer", None)
        if "train_loss" in bundle:
            checkpoint["train_loss"] = float(bundle["train_loss"])
        elif weights.stem == "best":
            checkpoint["held_loss"] = float(bundle["held_loss"])
        if agent_factory is None:
            agent_factory = DepthStateAgent if arm == "depth_state" else baseline_agent
        model = agent_factory(bundle)
        del bundle
        if not smoke:
            meta = calvin._eval_cache_meta(snapshot, model.fusion_mode, 1, NUM_SEQUENCES, dataset,
                                          seed=0, action_horizon=ACTION_HORIZON, ep_len=EP_LEN,
                                          rollout_protocol=CALVIN_TASK_RESET_ROLLOUT,
                                          execution_horizon=model.horizon_config.cache_identity())
    if smoke:
        return smoke_rollout(model, dataset, arm, smoke_task), checkpoint

    meta.update(ckpt=str(weights), arm=arm, experiment=report["experiment"], evaluation_sha256=rollout_revision)
    checkpoint["sha256"] = meta["ckpt_sha256"]
    cache = weights.parents[1] / "evaluation.json"
    checkpoint_cache = cache.with_name(f"evaluation_{checkpoint_tag(checkpoint)}.json")
    if weights.stem == "last" or not training_complete or checkpoint_cache.exists():
        cache = checkpoint_cache
    settings = dict(cache_path=cache, cache_meta=meta, seed=0, num_sequences=NUM_SEQUENCES,
                    ep_len=EP_LEN, auto_start=True, rollout_protocol=CALVIN_TASK_RESET_ROLLOUT)
    progress = f"epoch={checkpoint['epoch']}"
    if weights.stem == "last":
        progress += f", next_batch={checkpoint['next_batch']}, update={checkpoint['update']}"
    print(f"[{arm}] stage 2 {weights.stem} {progress}, training_complete={training_complete}, "
          f"{NUM_SEQUENCES} chains, fixed {ACTION_HORIZON}, cache={cache}", flush=True)
    if workers > 1:
        return calvin.evaluate_policy_parallel(model, dataset, CONF, workers, False, **settings), checkpoint
    env = make_env(dataset, show_gui=False)
    try:
        return calvin.evaluate_policy(model, env, CONF, **settings), checkpoint
    finally:
        env.close()
        env.ownsPhysicsClient = False


def smoke_rollout(model, dataset, arm, task=None):
    annotations = OmegaConf.load(CONF / "annotations/new_playtable_validation.yaml")
    oracle = hydra.utils.instantiate(OmegaConf.load(CONF / "callbacks/rollout/tasks/new_playtable_tasks.yaml"))
    sequences = calvin._load_or_cache_sequences(NUM_SEQUENCES)
    sequence = next((row for row in sequences if task is None or row[1][0] == task), None)
    if sequence is None:
        raise ValueError(f"No smoke sequence starts with {task}")
    initial, tasks = sequence
    model.precompute_text_features([tasks[0]])
    env = make_env(dataset, show_gui=False)
    try:
        completed, _ = calvin.evaluate_sequence(env, model, oracle, initial, tasks[:1], annotations, {},
                                                seed=0, ep_len=24, rollout_protocol=CALVIN_TASK_RESET_ROLLOUT)
        print(f"[smoke/{arm}] real CALVIN rollout completed, task={tasks[0]}, successful tasks={completed}", flush=True)
    finally:
        env.close()
        env.ownsPhysicsClient = False


def paired_comparison(base, enhanced):
    base, enhanced = np.asarray(base), np.asarray(enhanced)
    delta = enhanced - base
    passed_delta = (enhanced == 5).astype(int) - (base == 5)
    rng = np.random.default_rng(0)
    resamples = rng.integers(len(base), size=(10000, len(base)), dtype=np.int32)
    return dict(avg_length_difference=float(delta.mean()), sr5_difference=float(passed_delta.mean()),
                avg_length_difference_ci95=np.percentile(delta[resamples].mean(axis=1), [2.5, 97.5]).tolist(),
                sr5_difference_ci95=np.percentile(passed_delta[resamples].mean(axis=1), [2.5, 97.5]).tolist(),
                chains_improved=int((delta > 0).sum()), chains_regressed=int((delta < 0).sum()),
                sr5_rescued=int((passed_delta == 1).sum()), sr5_lost=int((passed_delta == -1).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--dataset", choices=("D_D", "ABC_D"), default="D_D",
                        help="Training split of the checkpoint. Evaluation always uses task_ABC_D/validation.")
    parser.add_argument("--vision_encoder", choices=VISION_ENCODERS, default=DEFAULT_VISION_ENCODER)
    parser.add_argument("--arm", choices=("historical", "both", *ARMS),
                        help="historical evaluates depth_state and reuses the archived fixed-12 result")
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best",
                        help="Select the stage-2 best weights or latest saved training checkpoint")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    has_reference = args.dataset == "D_D" and args.vision_encoder == DEFAULT_VISION_ENCODER
    if args.arm is None:
        args.arm = "historical" if has_reference else "depth_state"
    if args.arm == "historical" and not has_reference:
        parser.error("The historical reference is for D_D with ViT-B-32 only.")
    if args.num_workers < 1:
        parser.error("Expected at least one worker")
    torch.set_num_threads(2)
    run = output_dir(args.run_dir, args.smoke, args.dataset, args.vision_encoder)
    use_historical = args.arm == "historical"
    arms = ARMS if args.arm == "both" else ("depth_state" if use_historical else args.arm,)
    try:
        training = {arm: training_for_evaluation(run, arm, args.smoke, require_complete=args.arm == "both",
                                                 checkpoint=args.checkpoint)
                    for arm in arms}
    except (FileNotFoundError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    for report, weights in training.values():
        trained_on = report["options"].get("dataset")
        if trained_on != f"task_{args.dataset}/training":
            parser.error(f"{weights} was trained on {trained_on}, expected task_{args.dataset}/training.")
        encoder = report["options"].get("vision_encoder", DEFAULT_VISION_ENCODER)
        if encoder != args.vision_encoder:
            parser.error(f"{weights} was trained with {encoder}, expected {args.vision_encoder}.")
        print(f"[eval] {encoder} {trained_on} -> task_ABC_D/validation, checkpoint={weights}", flush=True)
    if args.arm == "both":
        base, enhanced = (training[arm][0] for arm in ARMS)
        if base["experiment"] != enhanced["experiment"] or any(
                base[stage][key] != enhanced[stage][key]
                for stage in ("first", "second") for key in ("shared_initial_sha256", "split_sha256")):
            raise ValueError("The two policies did not use the same initialization, split and training settings")
    dataset_root = json.loads((ROOT / "config_path.json").read_text(encoding="utf-8"))["CALVIN_dataset_path"]
    dataset = Path(dataset_root) / "task_ABC_D"
    results = {}
    checkpoints = {}
    with chdir(ROOT), RunLock(run / "evaluation_lock"):
        if use_historical and not args.smoke:
            results["historical_fixed12"] = historical_fixed12(dataset)
        for arm, (report, weights) in training.items():
            results[arm], checkpoints[arm] = evaluate_one(arm, report, weights, dataset, args.num_workers, args.smoke)
            gc.collect()
            torch.cuda.empty_cache()
        if args.smoke:
            return
        if any(len(values) != NUM_SEQUENCES for values in results.values()):
            raise RuntimeError("The full 1,000-chain result is incomplete")
        summaries = {arm: calvin._summarize(dict(enumerate(values))) for arm, values in results.items()}
        if args.arm in ("historical", "both"):
            reference_arm = "historical_fixed12" if use_historical else "baseline"
            comparison = dict(arms=summaries, checkpoints=checkpoints,
                              paired=paired_comparison(results[reference_arm], results["depth_state"]))
            comparison_name = "comparison"
            if use_historical:
                comparison["reference"] = dict(cache=str(HISTORICAL_BASELINE), sha256=sha256_file(HISTORICAL_BASELINE))
                comparison_name = "comparison_historical"
                if training["depth_state"][0]["options"].get("recipe") == "paper_fabric_v1":
                    previous = previous_depth_scores()
                    if previous is not None:
                        comparison["arms"]["previous_depth_state"] = calvin._summarize(dict(enumerate(previous)))
                        comparison["previous_depth_reference"] = dict(cache=str(PREVIOUS_DEPTH),
                                                                      sha256=sha256_file(PREVIOUS_DEPTH))
                        comparison["paired_vs_previous_depth"] = paired_comparison(previous, results["depth_state"])
                    else:
                        print("[comparison] No matching previous Depth + State cache. Skipping that reference.")
            current = checkpoints["depth_state"]
            if current["kind"] == "last" or not current["training_complete"]:
                comparison_name += f"_{checkpoint_tag(current)}"
            filename = f"{comparison_name}.json"
            save_json(run / filename, comparison)
            print(f"[comparison] {run / filename}", flush=True)
            print(json.dumps(comparison, indent=2))
        else:
            print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
