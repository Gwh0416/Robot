"""Fine-tune only the paper policy's DDPM denoiser using paired outcomes and demos."""

import argparse
from bisect import bisect_right
from contextlib import chdir
import json
import math
from pathlib import Path

import numpy as np
import open_clip
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from experiments.action_chunk_verifier.run import CHECKPOINT
from experiments.denoising_horizon.node_io import RunLock, fingerprint, save_json, save_torch, sha256_file
from experiments.depth_state_scratch.train import (
    SWIN, TrainingDataset, VISUAL_KEYS, batches, ddpm_target, save_loss_log,
)
from SwinModel.inference.horizon_config import resolve_vision_encoder
from SwinModel.models.common.my_utils import remove_prefix
from SwinModel.models.fusion.ModalityFusioner import DiffusionActionModel
from .data import load_data


HERE = Path(__file__).resolve().parent
DEVICE = "cuda:0"
SEED = 416
MODES = ("weighted", "uniform")


def output_dir(run_dir, smoke):
    return Path(run_dir).resolve() if run_dir else HERE / "runs" / ("smoke" if smoke else "b32")


def training_root(run, smoke):
    # Keep the original smoke checkpoints and reuse their six-source collection.
    return run / "feedback_v2" if smoke else run


def load_policy():
    # The original project checkpoint contains NumPy objects in its training metadata.
    # Load this trusted local file, then save only tensors and primitive metadata in our checkpoints.
    source = torch.load(CHECKPOINT, map_location="cpu", mmap=True, weights_only=False)
    vision = resolve_vision_encoder(source)
    clip, _, processor = open_clip.create_model_and_transforms(
        vision, pretrained=str(SWIN / "clip_ckpt" / vision / "open_clip_pytorch_model.bin")
    )
    policy = DiffusionActionModel(clip.visual, have_connector=True)
    policy.nets.load_state_dict(remove_prefix(source["model_state_dict"], isEval=True), strict=True)
    policy.requires_grad_(False).eval().to(DEVICE)
    policy.nets["noise_pred_net"].requires_grad_(True).train()
    config = dict(policy_config=dict(vision_encoder=vision, pred_horizon=16, obs_horizon=2),
                  fusion_mode=policy.fusion_mode)
    return policy, processor, config


def demo_windows(dataset, manifest, limit):
    dataset_dir = Path(dataset.file_prefix).resolve()
    if dataset_dir != Path(manifest["config"]["collection_dir"]).resolve():
        raise ValueError("Demonstration windows and collection must use the same training dataset")
    recordings = sorted(map(tuple, np.load(dataset_dir / "ep_start_end_ids.npy").tolist()))
    starts = [start for start, _ in recordings]
    held = set(manifest["held_recordings"])
    eligible = []
    for index, sample in enumerate(dataset.samples_lookup):
        recording = bisect_right(starts, sample["pred_start_idx"]) - 1
        if (recording >= 0 and starts[recording] not in held
                and sample["pred_end_idx"] <= recordings[recording][1]):
            eligible.append(index)
    if not eligible:
        raise ValueError("No demonstration windows outside the held recordings")
    if limit is None:
        return eligible
    selection = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(SEED))
    return [eligible[i] for i in selection[:limit].tolist()]


def feedback_indices(count, draws, epoch):
    """Visit every informative state once before drawing the next shuffled pass."""
    if count < 1 or draws < count:
        raise ValueError("Each epoch must include every eligible state at least once")
    generator = torch.Generator().manual_seed(SEED + 1000003 + epoch)
    indices = []
    while len(indices) < draws:
        indices.extend(torch.randperm(count, generator=generator).tolist())
    return indices[:draws]


@torch.no_grad()
def encode_demos(policy, batches_iter, count):
    # Keep only the frozen features and actions, never a full update's worth of images.
    conditions, targets = [], []
    for _ in range(count):
        images, text, actions = next(batches_iter)
        visuals = [images[name].to(DEVICE, non_blocking=True) for name in VISUAL_KEYS]
        text = policy.nets["language_connecter"](text.to(DEVICE, non_blocking=True))
        conditions.append(policy.nets["modality_fusioner"](*visuals, text))
        targets.append(actions.to(DEVICE, non_blocking=True))
    return torch.cat(conditions), torch.cat(targets)


def outcome_loss(frame_loss, coverage, weights):
    candidate_loss = (frame_loss * coverage).sum(dim=-1) / coverage.sum(dim=-1)
    # The weights already sum to the group's success-rate range. Only average over states.
    return (candidate_loss * weights).sum(dim=-1).mean()


def joint_losses(policy, group, demo_condition, demo_actions):
    condition, actions, coverage, weights = (
        group[name].to(DEVICE, non_blocking=True) for name in ("condition", "actions", "coverage", "weights")
    )
    states, candidates = actions.shape[:2]
    # Pair candidates under the same timestep and epsilon within a state.
    noise = torch.randn_like(actions[:, :1]).expand_as(actions).reshape(-1, 16, 7)
    scheduler = policy.noise_scheduler
    steps = torch.randint(scheduler.config.num_train_timesteps, (states,), device=DEVICE)
    steps = steps.repeat_interleave(candidates)
    noisy = scheduler.add_noise(actions.flatten(0, 1), noise, steps)
    demo_noisy, demo_steps, demo_noise = ddpm_target(policy, demo_actions, None)
    # The denoiser operates independently on each sequence. Share one forward/backward.
    inputs = torch.cat((noisy, demo_noisy))
    times = torch.cat((steps, demo_steps))
    conditions = torch.cat((condition.repeat_interleave(candidates, 0), demo_condition))
    with torch.autocast("cuda", dtype=torch.float16):
        prediction = policy.nets["noise_pred_net"](inputs, times, global_cond=conditions)
    paired, demo = prediction.float().split((len(noise), len(demo_noise)))
    frame_loss = (paired - noise).square().mean(dim=-1).reshape_as(coverage)
    return outcome_loss(frame_loss, coverage, weights), F.mse_loss(demo, demo_noise)


def train(args, run):
    arm = training_root(run, args.smoke) / args.mode
    stage = arm / "second"
    if not (run / "collection" / "report.json").is_file():
        raise FileNotFoundError(f"Run collect.ps1 first. Missing collection report in {run / 'collection'}")
    initial_hash = sha256_file(CHECKPOINT)
    print(f"[data] Reading paired outcomes in {run / 'collection'}", flush=True)
    outcomes = load_data(run, mode=args.mode, expected_checkpoint_sha256=initial_hash)
    if outcomes.manifest["config"]["smoke"] != args.smoke:
        raise ValueError("Collection mode differs from training mode. Follow the same -Smoke setting for both.")
    counts = outcomes.summary["train"]
    print(f"[data] feedback={counts['informative']}/{counts['complete']} "
          f"tasks={len(outcomes.summary['training_tasks'])} all_success={counts['all_success']} "
          f"all_fail={counts['all_fail']} other_ties={counts['other_ties']}", flush=True)
    if outcomes.summary["ties_only"]:
        print("[smoke] All candidates tie. Only demonstrations contribute gradients.", flush=True)
    options = dict(
        smoke=args.smoke, epochs=args.epochs, state_batch_size=args.state_batch_size,
        demo_batch_size=args.demo_batch_size, demo_weight=args.demo_weight, lr=args.learning_rate,
        outcome_weight=args.outcome_weight, objective="informative_gap_v2",
        seed=SEED, mode=args.mode, collection=outcomes.fingerprint,
        source_checkpoint=str(CHECKPOINT), source_checkpoint_sha256=initial_hash,
        trainer_files={name: sha256_file(HERE / name) for name in ("train.py", "data.py")},
    )
    with RunLock(arm):
        status = arm / "training.json"
        if status.is_file():
            saved_options = json.loads(status.read_text(encoding="utf-8"))["options"]
            if saved_options != options:
                raise ValueError(f"Training settings or data changed. Use a separate run directory: {arm}")
        done = arm / "complete.json"
        last_path, best_path = stage / "last.pt", stage / "best.pt"
        if done.is_file():
            if json.loads(done.read_text(encoding="utf-8"))["options"] != options:
                raise ValueError(f"The completed training belongs to a different experiment: {arm}")
            if not last_path.is_file() or not best_path.is_file():
                raise FileNotFoundError(f"Training is marked complete but best.pt or last.pt is missing: {stage}")
            print(f"[training] Already complete. Weights: {stage}")
            return

        print(f"[model] Initializing from {CHECKPOINT}", flush=True)
        policy, processor, policy_config = load_policy()
        with chdir(SWIN):
            demos = TrainingDataset(processor, "second", False, SEED, crc_log=arm / "crc_errors.jsonl")
        # Filtering ties must not collapse the original optimizer budget or enlarge demo batches.
        budget = len(outcomes) if args.smoke else counts["complete"]
        updates_per_epoch = math.ceil(budget / args.state_batch_size)
        draws = updates_per_epoch * args.state_batch_size
        demo_limit = updates_per_epoch * args.demo_batch_size if args.smoke else None
        demo_indices = demo_windows(demos, outcomes.manifest, demo_limit)
        if demo_limit is not None and len(demo_indices) != demo_limit:
            raise ValueError(f"Need {demo_limit} non-held demonstration windows, found {len(demo_indices)}")
        experiment = fingerprint((options, demo_indices))
        demo_order, demo_loader = batches(
            demos, demo_indices, argparse.Namespace(batch_size=args.demo_batch_size, num_workers=args.num_workers)
        )
        demo_batches = len(demo_loader)
        if demo_batches < updates_per_epoch:
            raise ValueError("Use a smaller demo batch size to supply at least one demo batch per outcome update.")
        report = dict(arm=args.mode, experiment=experiment, options=options,
                      outcomes=outcomes.summary, demonstration_windows=len(demo_indices),
                      updates_per_epoch=updates_per_epoch, state_draws_per_epoch=draws)
        save_json(status, report)
        parameters = policy.nets["noise_pred_net"].parameters()
        optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=1e-6, fused=True)
        scaler = torch.amp.GradScaler("cuda")

        best, best_epoch, start_epoch, update = math.inf, 0, 0, 0
        losses = []
        log_path = stage / "train_loss.log"
        if last_path.is_file():
            resume = torch.load(last_path, map_location="cpu", mmap=True, weights_only=True)
            if resume["experiment"] != experiment or resume["next_batch"] != 0:
                raise ValueError(f"Checkpoint does not match this training run: {last_path}")
            policy.nets.load_state_dict(resume["model_state_dict"], strict=True)
            optimizer.load_state_dict(resume["optimizer"])
            scaler.load_state_dict(resume["scaler"])
            start_epoch, update, losses = resume["epoch"], resume["update"], resume["loss_history"]
            best, best_epoch = resume["best"], resume["best_epoch"]
            if best_epoch == start_epoch:
                # Repair an interrupted commit between the last and best writes.
                saved_best = torch.load(best_path, map_location="cpu", mmap=True, weights_only=True) if best_path.is_file() else {}
                repair = saved_best.get("epoch") != start_epoch or saved_best.get("experiment") != experiment
                del saved_best
                if repair:
                    save_torch(best_path, {k: v for k, v in resume.items() if k not in ("optimizer", "scaler")})
            elif not best_path.is_file():
                raise FileNotFoundError(f"The best checkpoint from epoch {best_epoch} is missing: {best_path}")
            del resume
            save_loss_log(log_path, losses)
            print(f"[resume] {start_epoch}/{args.epochs} epochs complete", flush=True)

        print(f"[training] {args.mode}, {draws} state draws, {len(demo_indices)} demo windows, "
              f"{updates_per_epoch} updates per epoch", flush=True)
        for epoch in range(start_epoch, args.epochs):
            torch.manual_seed(SEED + epoch)
            order = feedback_indices(len(outcomes), draws, epoch)
            shuffled = DataLoader(outcomes, batch_size=args.state_batch_size, sampler=order, pin_memory=True,
                                  generator=torch.Generator().manual_seed(SEED + epoch))
            demo_order.epoch = epoch
            totals = torch.zeros(3, device=DEVICE)
            demo_batches_iter = iter(demo_loader)
            with tqdm(shuffled, total=updates_per_epoch, unit="batch",
                      miniters=1, mininterval=0.2, desc=f"[{args.mode}] epoch {epoch + 1}/{args.epochs}") as bar:
                for batch_index, group in enumerate(bar):
                    optimizer.zero_grad(set_to_none=True)
                    demo_start = batch_index * demo_batches // updates_per_epoch
                    demo_end = (batch_index + 1) * demo_batches // updates_per_epoch
                    conditions, actions = encode_demos(policy, demo_batches_iter, demo_end - demo_start)
                    paired, demo_loss = joint_losses(policy, group, conditions, actions)
                    loss = args.outcome_weight * paired + args.demo_weight * demo_loss
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    update += 1
                    totals += torch.stack((loss.detach(), paired.detach(), demo_loss.detach()))
                    if update == 1 or update % 25 == 0:
                        bar.set_postfix(loss=f"{loss.item():.5f}", refresh=False)

            score, paired_score, demo_score = (totals / updates_per_epoch).tolist()
            if not all(math.isfinite(value) for value in (score, paired_score, demo_score)):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch + 1}.")
            losses.append(score)
            improved = score < best
            if improved:
                best, best_epoch = score, epoch + 1
            bundle = dict(
                model_state_dict=policy.nets.state_dict(), arm=args.mode, stage="second", experiment=experiment,
                shared_initial_sha256=initial_hash, epoch=epoch + 1, next_batch=0, update=update, train_loss=score,
                loss_history=losses, best=best, best_epoch=best_epoch, **policy_config,
            )
            save_torch(last_path, dict(bundle, optimizer=optimizer.state_dict(), scaler=scaler.state_dict()))
            if improved:
                save_torch(best_path, bundle)
            save_loss_log(log_path, losses)
            print(f"[{args.mode}] epoch {epoch + 1}/{args.epochs} loss={score:.6f} "
                  f"outcome={paired_score:.6f} demo={demo_score:.6f} best={best:.6f}", flush=True)

        save_json(done, dict(report, second=dict(shared_initial_sha256=initial_hash, epochs=args.epochs,
                                                best_epoch=best_epoch, best_train_loss=best)))
        print(f"[weights] {stage}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--mode", choices=MODES, default="weighted")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--state_batch_size", type=int, default=4)
    parser.add_argument("--demo_batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--demo_weight", type=float, default=1)
    parser.add_argument("--outcome_weight", type=float, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if (min(args.epochs, args.state_batch_size, args.demo_batch_size) < 1 or args.num_workers < 0
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
            or not math.isfinite(args.demo_weight) or args.demo_weight <= 0
            or not math.isfinite(args.outcome_weight) or args.outcome_weight <= 0):
        parser.error("Expected positive epochs, batch sizes, learning rate and loss weights, and nonnegative workers.")
    if args.smoke:
        args.epochs = 1
        args.state_batch_size = 1
        args.demo_batch_size = 2
        args.num_workers = 0
    if not torch.cuda.is_available():
        parser.error("This experiment needs the Robot CUDA environment.")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    train(args, output_dir(args.run_dir, args.smoke))


if __name__ == "__main__":
    main()
