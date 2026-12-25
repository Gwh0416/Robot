"""Paper-style Fabric training for SwinRobo, with optional motion supervision."""
import argparse
from contextlib import chdir, redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import random
from shutil import copyfile
import sys

import numpy as np
import open_clip
import torch
from diffusers.optimization import get_scheduler
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from experiments.datasets.calvin import SEED, VISUAL_KEYS, TrainingDataset
from experiments.denoising_horizon.node_io import RunLock, fingerprint, save_json, save_torch, sha256_file
from experiments.depth_state_scratch.train import CLIP, ROOT, SWIN, load_weights
from SwinModel.datasets.calvin.data_random import CalvinDataset
from SwinModel.models.fusion.ModalityFusioner import DiffusionActionModel
from . import ARM, ARMS, labels, model, output_dir


class MotionDataset(TrainingDataset):
    def __init__(self, processor, stage, directory, targets):
        # Same PIL conversion, augmentation, text sampling and CRC retries as the baseline.
        super().__init__(processor, stage, False, SEED, crc_log=directory / "crc_errors.jsonl")
        self.motion = targets

    def __getitem__(self, index):
        # Use the paper's language and augmentation RNG streams. Dynamic dispatch
        # still calls TrainingDataset._load_image_frame for guarded CRC recovery.
        sample = CalvinDataset.__getitem__(self, index)
        if self.motion is None:
            return sample
        row = self.samples_lookup[index]
        target, valid = self.motion.lookup(row["task_id"], row["pred_start_idx"])
        return (*sample, target, valid)

    def split(self, smoke):
        if self.motion is None:
            return (Subset(self, range(min(len(self), 64))) if smoke else self), 0
        mask = np.fromiter((self.motion.object_ids[row["task_id"]] >= 0 for row in self.samples_lookup),
                           dtype=bool, count=len(self))
        valid = int(mask.sum())
        if valid != self.motion.stats["retained_windows"]:
            raise ValueError("Motion labels do not align with the original training windows")
        if smoke:
            ids = sorted(np.flatnonzero(mask)[:32].tolist() + np.flatnonzero(~mask)[:32].tolist())
            return Subset(self, ids), int(mask[ids].sum())
        return self, valid


def paper_loader(dataset, batch_size, workers):
    # Fabric installs its worker seeding hook. No custom generator, sampler or
    # persistent workers: every new iterator draws its seed from the parent RNG.
    return DataLoader(dataset, batch_size=batch_size, num_workers=workers, shuffle=False,
                      pin_memory=True, prefetch_factor=1 if workers > 0 else None)


class MotionPolicy(DiffusionActionModel):
    """Run the whole forward through Fabric's mixed-precision wrapper."""

    def forward(self, rgb_static, rgb_gripper, depth_static, depth_gripper, actions, text):
        if self.have_connector:
            text = self.nets["language_connecter"](text)
        cond = self.nets["modality_fusioner"](rgb_static, rgb_gripper, depth_static, depth_gripper, text)
        noise = torch.randn_like(actions)
        steps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps,
                              (len(actions),), device=actions.device)
        sample = self.noise_scheduler.add_noise(actions, noise, steps)
        pred, motion = self.nets["noise_pred_net"](sample, steps, cond, return_motion=True)
        return pred, noise, motion


def motion_errors(prediction, target, valid):
    # Per-example sums for each branch, no division by this batch's valid count.
    errors = F.smooth_l1_loss(prediction.float(), target, reduction="none")
    return (errors.reshape(len(valid), 3, 2, 3).mean((1, 3)) * valid[:, None]).sum(0)


def batch_loss(policy, batch, scale, weight, fraction):
    obs, _, text, _, action_space = batch[:5]
    actions = action_space["rel_actions"]
    result = policy(*(obs[name] for name in VISUAL_KEYS), actions, text)
    ddpm = F.mse_loss(result[0], result[1])
    if scale is None:
        return ddpm, None
    # Future measured states are targets only. Fabric already moved the batch.
    measured, valid = batch[5:]
    errors = motion_errors(result[2], measured / scale, valid)
    # Use the full split's fraction so a lone valid item gets no extra weight on a sparse batch.
    loss = ddpm + weight * errors.mean() / (len(actions) * fraction)
    totals = torch.stack((ddpm.detach(), *errors.detach(), valid.sum()))
    return loss, totals


def write_log(directory, history):
    path = directory / "train_loss.log"
    tmp = path.with_suffix(".tmp")
    fields = tuple(history[0])
    lines = ["epoch\t" + "\t".join(fields)]
    for epoch, row in enumerate(history, 1):
        lines.append(f"{epoch}\t" + "\t".join(f"{row[key]:.7f}" for key in fields))
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def check_checkpoint(bundle, stage, experiment, arm):
    schema = model.SCHEMA if arm == ARM else None
    if (bundle["experiment"], bundle["arm"], bundle["stage"], bundle.get("motion_schema")) != (
            experiment, arm, stage, schema):
        raise ValueError(f"Checkpoint does not belong to this {stage} stage")


def rng_state():
    # Serialize NumPy's legacy state as primitives for weights_only=True.
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, has_gauss, cached),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state["python"])
    name, keys, *rest = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state_all(state["cuda"])


def train_stage(stage, args, directory, targets, experiment):
    # Don't import Lightning in each Windows DataLoader worker.
    from lightning.fabric import Fabric

    arm = args.arm
    folder = directory / stage
    done = folder / "complete.json"
    last, best = folder / "last.pt", folder / "best.pt"
    if done.is_file() and best.is_file():
        status = json.loads(done.read_text(encoding="utf-8"))
        if status["experiment"] != experiment:
            raise ValueError(f"Different experiment in {folder}")
        print(f"[{arm}/{stage}] already completed, best epoch {status['best_epoch']}", flush=True)
        return status

    epochs = getattr(args, f"{stage}_epochs")
    size = getattr(args, f"{stage}_batch_size")
    workers = getattr(args, f"{stage}_num_workers")
    fabric = Fabric(accelerator="cuda", precision="16-mixed")
    fabric.seed_everything(SEED)
    print(f"[{arm}/{stage}] loading CLIP and training windows", flush=True)
    clip, _, processor = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained=str(CLIP / "ViT-B-32/open_clip_pytorch_model.bin"))
    with chdir(SWIN), redirect_stdout(io.StringIO()):
        dataset = MotionDataset(processor, stage, directory, targets)
    split, valid_count = dataset.split(args.smoke)
    loader = paper_loader(split, size, workers)
    if not len(loader):
        raise RuntimeError("No training windows")
    print(f"[{arm}/{stage}] windows={len(split)} supervised={valid_count} epochs={epochs} "
          f"batch={size} workers={workers} shuffle=False prefetch={loader.prefetch_factor}", flush=True)

    with fabric.init_module():
        policy_cls = MotionPolicy if targets is not None else DiffusionActionModel
        policy = policy_cls(clip.visual, have_connector=stage == "second")
        del clip
        if stage == "first":
            initial = fingerprint(policy.nets.state_dict())
        if targets is not None:
            # Adding the head must not change the base network or the loader/noise RNG stream.
            with torch.random.fork_rng(devices=[fabric.device.index]):
                policy.nets["noise_pred_net"] = model.attach_motion(policy.nets["noise_pred_net"])
        policy.requires_grad_(True)
        if stage == "first":
            policy.nets["modality_fusioner"].configure_vision_encoder_trainability(1)
        else:
            base = torch.load(directory / "first/best.pt", map_location="cpu", weights_only=True)
            check_checkpoint(base, "first", experiment, arm)
            load_weights(base, policy, None, allow_connector=True)
            initial = base["shared_initial_sha256"]
            print(f"[{arm}/second] initialized from first/best.pt epoch {base['epoch']}", flush=True)
            del base

    optimizer = torch.optim.AdamW(policy.parameters(), lr=2e-5, weight_decay=1e-6)
    wrapped, optimizer = fabric.setup(policy, optimizer, move_to_device=True)
    loader = fabric.setup_dataloaders(loader)
    scheduler = get_scheduler(name="cosine", optimizer=optimizer, num_warmup_steps=500,
                              num_training_steps=epochs * len(loader))
    precision = fabric.strategy.precision
    if args.smoke:
        # Only a handful of smoke batches are available to exercise an actual update.
        precision.load_state_dict(dict(precision.state_dict(), scale=1024.0))

    history, update = [], 0
    scale = None
    metadata = dict(arm=arm, stage=stage, experiment=experiment, shared_initial_sha256=initial,
                    fusion_mode=policy.fusion_mode,
                    policy_config=dict(vision_encoder="ViT-B-32", obs_horizon=2, pred_horizon=16))
    if targets is not None:
        scale = torch.as_tensor(targets.scale, device=fabric.device)
        metadata.update(motion_schema=model.SCHEMA, motion_scale_m=targets.scale.tolist())
    if last.is_file():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        check_checkpoint(saved, stage, experiment, arm)
        history, update = saved["history"], saved["update"]
        if not history or saved["epoch"] != len(history) or update != len(history) * len(loader):
            raise ValueError(f"Not an epoch-end checkpoint: {last}")
        if saved["shared_initial_sha256"] != initial:
            raise ValueError(f"Initial model differs from {last}")
        load_weights(saved, policy, None)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        precision.load_state_dict(saved["precision"])
        previous_best = None
        if best.is_file():
            snapshot = torch.load(best, map_location="cpu", weights_only=True, mmap=True)
            check_checkpoint(snapshot, stage, experiment, arm)
            previous_best = snapshot["epoch"]
            del snapshot
        if saved["best_epoch"] == len(history) and previous_best != len(history):
            save_torch(best, dict(metadata, epoch=len(history), train_loss=saved["train_loss"],
                                  model_state_dict=policy.nets.state_dict()))
        elif previous_best != saved["best_epoch"]:
            raise RuntimeError(f"Expected epoch {saved['best_epoch']} in {best}")
        write_log(folder, history)
        restore_rng(saved["rng"])
        del saved
        print(f"[{arm}/{stage}] resuming after {len(history)} complete epochs", flush=True)

    for epoch in range(len(history), epochs):
        wrapped.train()
        dataset.epoch = epoch + 1
        sums = torch.zeros(4, device=fabric.device, dtype=torch.float64)
        losses = []
        title = f"[{arm}/{stage}] epoch {epoch+1}/{epochs}"
        with tqdm(loader, total=len(loader), desc=title, unit="batch",
                  mininterval=0, miniters=1, file=sys.stdout) as bar:
            for batch in bar:
                loss, totals = batch_loss(wrapped, batch, scale, args.motion_weight, valid_count / len(split))
                if totals is not None:
                    sums.add_(totals)
                fabric.backward(loss)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                update += 1
                losses.append(loss.item())
                bar.set_postfix(loss=f"{losses[-1]:.5f}", refresh=False)
        # Match SwinModel/runners/train.py, including its equal weight for the last partial batch.
        score = float(np.mean(losses))
        if not math.isfinite(score):
            raise RuntimeError(f"Nonfinite train loss in {title}")
        row = dict(train_loss=score)
        if targets is not None:
            noise_sum, obj_sum, rel_sum, seen = sums.tolist()
            if seen != valid_count or not seen:
                raise RuntimeError(f"Expected {valid_count} supervised windows, got {seen}")
            row.update(ddpm=noise_sum / len(losses), object=obj_sum / seen, relative=rel_sum / seen)
            if args.smoke and not policy.nets["noise_pred_net"].motion.inject.weight.count_nonzero().item():
                raise RuntimeError("Motion injection did not receive an optimizer update")
        history.append(row)
        best_index = min(range(len(history)), key=lambda i: history[i]["train_loss"])
        bundle = dict(metadata, model_state_dict=policy.nets.state_dict(), epoch=epoch+1, train_loss=score)
        save_torch(last, dict(bundle, history=history, update=update, next_batch=0, best_epoch=best_index+1,
                              optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                              precision=precision.state_dict(), rng=rng_state()))
        if best_index == epoch:
            save_torch(best, bundle)
        write_log(folder, history)
        print(f"{title} train_loss={score:.6f} best={history[best_index]['train_loss']:.6f}", flush=True)

    best_index = min(range(len(history)), key=lambda i: history[i]["train_loss"])
    report = dict(experiment=experiment, shared_initial_sha256=initial, stage=stage, epochs=epochs,
                  train_windows=len(split), supervised_windows=valid_count, best_epoch=best_index + 1,
                  best_train_loss=history[best_index]["train_loss"])
    save_json(done, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, default=ARM)
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--motion_weight", type=float, default=.02)
    for stage, size, workers in (("first", 32, 8), ("second", 16, 6)):
        parser.add_argument(f"--{stage}_epochs", type=int, default=15)
        parser.add_argument(f"--{stage}_batch_size", type=int, default=size)
        parser.add_argument(f"--{stage}_num_workers", type=int, default=workers)
    args = parser.parse_args()
    if args.smoke:
        args.first_epochs = args.second_epochs = 1
    if min(args.first_epochs, args.second_epochs, args.first_batch_size, args.second_batch_size) < 1:
        parser.error("Epoch and batch counts must be positive")
    if min(args.first_num_workers, args.second_num_workers) < 0 or not 0 <= args.motion_weight < math.inf:
        parser.error("Expected nonnegative worker counts and a finite nonnegative motion weight")
    if os.environ.get("PYTHONHASHSEED") != str(SEED):
        os.environ["PYTHONHASHSEED"] = str(SEED)
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    torch.set_float32_matmul_precision("medium")
    config = json.loads((ROOT / "config_path.json").read_text(encoding="utf-8"))
    root = Path(config["CALVIN_dataset_path"]) / "task_D_D" / "training"
    directory = output_dir(args.run_dir, args.smoke) / args.arm
    with RunLock(directory):
        manifest = directory / "training.json"
        previous = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else None
        if previous is not None and previous["options"]["smoke"] != args.smoke:
            parser.error("Smoke tests and full training must use separate run directories")
        if previous and previous["options"].get("recipe") != "paper_fabric_v1":
            parser.error("This directory uses the earlier training recipe. Omit --run_dir for a new Fabric run.")
        print(f"[{args.arm}] training directory: {directory}", flush=True)
        targets = None
        options = {key: value for key, value in vars(args).items() if key != "run_dir"}
        if args.arm == ARM:
            # Reuse only the measured labels. load_or_build_labels verifies the
            # annotation and frame metadata before accepting this copied cache.
            cache = directory / "motion_labels.npz"
            prior = Path(__file__).parent / "runs/b32/motion/motion_labels.npz"
            if not args.smoke and not cache.exists() and prior.is_file():
                copyfile(prior, cache)
            targets = labels.load_or_build_labels(root, cache, smoke=args.smoke)
            print(f"[motion] labeled {targets.stats['retained_windows']} windows", flush=True)
            options.update(objective=model.SCHEMA, motion_labels=targets.fingerprint)
        else:
            options.pop("motion_weight")
            options.update(objective="ddpm")
        options.update(seed=SEED, recipe="paper_fabric_v1", precision="16-mixed", shuffle=False,
                       prefetch_factor=1, dataset="task_D_D/training", checkpoint_metric="train_loss",
                       action_sha256=sha256_file(Path(config["dataset_wo_image_path"]) / "dataset_wo_image_D_D.pkl"),
                       code={Path(f).name: sha256_file(f) for f in (__file__, model.__file__, labels.__file__)})
        experiment = fingerprint(options)
        identity = dict(experiment=experiment, arm=args.arm, options=options,
                        label_stats=targets.stats if targets is not None else None)
        if previous is not None and previous != identity:
            parser.error(f"Training settings or data changed. Choose another --run_dir to preserve {directory}")
        save_json(manifest, identity)
        first = train_stage("first", args, directory, targets, experiment)
        torch.cuda.empty_cache()
        second = train_stage("second", args, directory, targets, experiment)
        save_json(directory / "complete.json", dict(identity, first=first, second=second))
        print(f"[complete] {directory / 'second/best.pt'}", flush=True)


if __name__ == "__main__":
    main()
