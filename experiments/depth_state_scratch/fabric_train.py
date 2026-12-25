"""Train Depth + State or plain DDPM with the paper's sequential Fabric recipe."""

import argparse
from contextlib import chdir, redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import open_clip
import torch
from diffusers.optimization import get_scheduler
from torch.nn import functional as F
from torch.utils.data import Subset
from tqdm import tqdm

from experiments.calvin_preprocess.cache import FrameCache, SMOKE_WINDOWS, cache_path
from experiments.datasets.calvin import SEED, VISUAL_KEYS, TrainingDataset
from experiments.denoising_horizon.node_io import RunLock, fingerprint, save_json, save_torch, sha256_file
from experiments.object_relative_motion.train import paper_loader, restore_rng, rng_state
from SwinModel.datasets.calvin.data_random import CalvinDataset
from SwinModel.inference.horizon_config import resolve_vision_encoder
from SwinModel.models.fusion.ModalityFusioner import DiffusionActionModel
from .condition import DepthStateCondition, SCHEMA, encode_observation
from .epoch_checkpoint import (CheckpointWindows, check_progress, save_batches, save_interval,
                               supports_batch_checkpoints)
from .train import (ARMS, CLIP, DEFAULT_VISION_ENCODER, ROOT, SWIN, VISION_ENCODERS,
                    fabric_experiment, load_weights, output_dir, save_loss_log, weight_bundle)


class DepthDataset(TrainingDataset):
    """Use the paper's augmentation stream and the shared CRC-protected frame reader."""

    def compact_index(self):
        # Windows spawns fresh workers every epoch. Avoid copying hundreds of
        # thousands of nested Python dictionaries into each ABC loader process.
        fields = ("task_id", "pred_start_idx", "pred_end_idx", "obs_start_idx", "obs_end_idx")
        windows = np.fromiter((tuple(row[key] for key in fields) for row in self.samples_lookup),
                              dtype=[(key, np.int32) for key in fields], count=len(self.samples_lookup))
        # CalvinDataset indexes by absolute frame id and copies actions into float32 tensors.
        actions = np.empty(int(windows["pred_end_idx"].max()) + 1, dtype=[("rel_actions", np.float32, 7)])
        values = actions["rel_actions"]
        values.fill(np.nan)
        for frame, item in self.dataset_wo_image.items():
            if 0 <= frame < len(values):
                values[frame] = item["rel_actions"][:7]
        valid = np.isfinite(values).all(axis=1)
        for start, end in self.anns["info"]["indx"]:
            if end - start + 1 >= self.pred_horizon and not valid[start:end+1].all():
                raise ValueError(f"Missing or invalid ABC_D action in frames {start} to {end}")
        self.samples_lookup = windows
        self.dataset_wo_image = actions

    def __getitem__(self, index):
        # The parent tuple-index path reseeds every sample. Here Fabric seeds the
        # workers, while the inherited frame reader still needs the latest frame id.
        self.current_index = self.samples_lookup[index]["obs_end_idx"]
        self.current_frame = None
        sample = CalvinDataset.__getitem__(self, index)
        if self.condition_encoder is not None:
            if self.current_frame is None:
                raise RuntimeError(f"Missing depth/state at frame {self.current_index}")
            sample[0]["metric_depth"], sample[0]["proprioception"] = self.current_frame
        return sample


class CachedDepthDataset(DepthDataset):
    """Replace only the deterministic frame fetch, before the original augmentations."""

    def __init__(self, *args, frame_cache, **kwargs):
        super().__init__(*args, **kwargs)
        if Path(self.file_prefix).resolve() != frame_cache.training:
            raise ValueError("Observation cache does not match the training dataset")
        self.frame_cache = frame_cache

    def _load_image_frame(self, frame_idx):
        need_condition = self.condition_encoder is not None and frame_idx == self.current_index
        images, current = self.frame_cache.read(frame_idx, need_condition)
        if need_condition:
            self.current_frame = current
        return images


def training_cache(training, source, smoke):
    if source == "npz":
        return None
    # A full cache also contains the smoke windows. Never use a smoke cache for training.
    tiny = smoke and (cache_path(training, True) / "manifest.json").is_file()
    if source == "auto" and not (cache_path(training, tiny) / "manifest.json").is_file():
        return None
    return FrameCache(training, smoke=tiny)


class DepthPolicy(DiffusionActionModel):
    """Keep the adapter inside the model wrapped by Fabric, outside the base nets checkpoint."""

    def __init__(self, vision_encoder, have_connector, device):
        super().__init__(vision_encoder, have_connector=have_connector)
        # The extra layers must not shift the loader seeds or DDPM noise stream.
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
            self.adapter = DepthStateCondition()

    def forward(self, rgb_static, rgb_gripper, depth_static, depth_gripper, actions, text, depth, state):
        if self.have_connector:
            text = self.nets["language_connecter"](text)
        condition = self.nets["modality_fusioner"](rgb_static, rgb_gripper, depth_static, depth_gripper, text)
        condition = self.adapter(condition, depth, state)
        noise = torch.randn_like(actions)
        steps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (len(actions),),
                              device=actions.device)
        sample = self.noise_scheduler.add_noise(actions, noise, steps)
        return self.nets["noise_pred_net"](sample, steps, global_cond=condition), noise


def batch_loss(wrapped, batch, with_depth):
    obs, _, text, _, actions = batch
    extra = (obs["metric_depth"], obs["proprioception"]) if with_depth else ()
    prediction, noise = wrapped(*(obs[name] for name in VISUAL_KEYS), actions["rel_actions"], text, *extra)
    return F.mse_loss(prediction, noise)


def check_checkpoint(bundle, arm, stage, experiment, vision_encoder=None):
    if (bundle["arm"], bundle["stage"], bundle["experiment"]) != (arm, stage, experiment):
        raise ValueError(f"Checkpoint does not belong to this {arm}/{stage} run")
    if bundle["condition_schema"] != (SCHEMA if arm == "depth_state" else None):
        raise ValueError("Unexpected depth/state checkpoint schema")
    resolve_vision_encoder(bundle, vision_encoder)


def train_stage(stage, args, directory, experiment):
    # Avoid importing Lightning at module scope in Windows DataLoader workers.
    from lightning.fabric import Fabric

    arm = args.arm
    with_depth = arm == "depth_state"
    folder = directory / stage
    done, best, last = folder / "complete.json", folder / "best.pt", folder / "last.pt"
    if done.is_file() and best.is_file():
        status = json.loads(done.read_text(encoding="utf-8"))
        if status["experiment"] != experiment or status["arm"] != arm or status["stage"] != stage:
            raise ValueError(f"Unexpected training record in {folder}")
        print(f"[{arm}/{stage}] already completed, best epoch {status['best_epoch']}", flush=True)
        return status

    size = getattr(args, f"{stage}_batch_size")
    workers = getattr(args, f"{stage}_num_workers")
    epochs = getattr(args, f"{stage}_epochs")
    fabric = Fabric(accelerator="cuda", precision="16-mixed")
    fabric.seed_everything(SEED)
    print(f"[{arm}/{stage}] loading CLIP {args.vision_encoder} and task_{args.dataset}/training", flush=True)
    clip, _, processor = open_clip.create_model_and_transforms(
        args.vision_encoder, pretrained=str(CLIP / args.vision_encoder / "open_clip_pytorch_model.bin"))
    with chdir(SWIN), redirect_stdout(io.StringIO()):
        common = (processor, stage, encode_observation if with_depth else None, SEED)
        kwargs = dict(crc_log=directory / "crc_errors.jsonl", dataset_name=args.dataset)
        if args.frame_cache is not None:
            dataset = CachedDepthDataset(*common, frame_cache=args.frame_cache, **kwargs)
        else:
            dataset = DepthDataset(*common, **kwargs)
    if not len(dataset):
        raise RuntimeError(f"No training windows in {dataset.file_prefix}")
    if args.dataset == "ABC_D":
        dataset.compact_index()
    # The first optimizer step has zero warmup LR. Smoke needs two batches at ABC's batch size 64.
    smoke_windows = SMOKE_WINDOWS if args.dataset == "ABC_D" else 64
    split = Subset(dataset, range(min(smoke_windows, len(dataset)))) if args.smoke else dataset
    loader = paper_loader(split, size, workers)
    total = len(loader)
    interval = getattr(args, f"{stage}_save_every_batches", None)
    marks = save_batches(args.dataset, stage, total, interval)
    save_at = set(marks)
    print(f"[{arm}/{stage}] windows={len(split)} epochs={epochs} batch={size} workers={workers} "
          f"shuffle=False prefetch={loader.prefetch_factor}", flush=True)

    with fabric.init_module():
        if with_depth:
            policy = DepthPolicy(clip.visual, have_connector=stage == "second", device=fabric.device)
        else:
            policy = DiffusionActionModel(clip.visual, have_connector=stage == "second")
        del clip
        adapter = getattr(policy, "adapter", None)
        policy.requires_grad_(True)
        if stage == "first":
            initial = fingerprint(policy.nets.state_dict())
            policy.nets["modality_fusioner"].configure_vision_encoder_trainability(1)
        else:
            base = torch.load(directory / "first/best.pt", map_location="cpu", weights_only=True)
            check_checkpoint(base, arm, "first", experiment, args.vision_encoder)
            load_weights(base, policy, adapter, allow_connector=True)
            initial = base["shared_initial_sha256"]
            print(f"[{arm}/second] initialized from first/best.pt epoch {base['epoch']}", flush=True)
            del base

    optimizer = torch.optim.AdamW(policy.parameters(), lr=2e-5, weight_decay=1e-6)
    wrapped, optimizer = fabric.setup(policy, optimizer, move_to_device=True)
    scheduler = get_scheduler(name="cosine", optimizer=optimizer, num_warmup_steps=500,
                              num_training_steps=epochs * total)
    precision = fabric.strategy.precision
    if args.smoke:
        precision.load_state_dict(dict(precision.state_dict(), scale=1024.0))

    # Both arms see the same ordered CALVIN windows, including the partial final batch.
    split_hash = fingerprint(np.asarray([(s["task_id"], s["pred_start_idx"])
                                         for s in dataset.samples_lookup[:len(split)]], dtype=np.int64))
    log = folder / "train_loss.log"
    history, update, skip = [], 0, 0
    losses, worker_states, epoch_cpu_rng = [], {}, None

    def checkpoint(score):
        bundle = weight_bundle(policy, adapter, arm, stage, experiment, initial,
                               vision_encoder=args.vision_encoder)
        return dict(bundle, fusion_mode=policy.fusion_mode, epoch=len(history),
                    train_loss=score, split_sha256=split_hash)

    def save_last(bundle, next_batch=0, **progress):
        save_torch(last, dict(bundle, next_batch=next_batch, update=update,
                              loss_history=history, best_epoch=best_epoch, best=min(history, default=math.inf),
                              optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                              precision=precision.state_dict(), rng=rng_state(), **progress))

    best_epoch = 0
    if last.is_file():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        check_checkpoint(saved, arm, stage, experiment, args.vision_encoder)
        check_progress(saved, args.dataset, total, epochs, split_hash, initial)
        history, update = saved["loss_history"], saved["update"]
        best_epoch, skip = saved["best_epoch"], saved["next_batch"]
        if skip:
            losses, worker_states = saved["batch_losses"], saved["worker_states"]
            epoch_cpu_rng = saved["epoch_cpu_rng"]
        load_weights(saved, policy, adapter)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        precision.load_state_dict(saved["precision"])
        # Repair an interruption between committing last.pt and best.pt.
        previous_best = 0
        if best.is_file():
            snapshot = torch.load(best, map_location="cpu", weights_only=True, mmap=True)
            check_checkpoint(snapshot, arm, stage, experiment, args.vision_encoder)
            previous_best = snapshot["epoch"]
            del snapshot
        if not skip and best_epoch == len(history) and previous_best != len(history):
            save_torch(best, checkpoint(history[-1]))
        elif previous_best != best_epoch:
            raise RuntimeError(f"Expected epoch {best_epoch} in {best}")
        save_loss_log(log, history)
        restore_rng(saved["rng"])
        del saved
        print(f"[{arm}/{stage}] resuming after {len(history)} complete epochs and {skip}/{total} batches", flush=True)

    if marks:
        schedule = (f"at batches {(*marks, total)}" if len(marks) <= 10
                    else f"every {interval} ({len(marks)} intermediate saves) and at batch {total}")
        print(f"[{arm}/{stage}] last.pt {schedule} of each epoch", flush=True)
    else:
        if supports_batch_checkpoints(args.dataset, args.vision_encoder):
            print(f"[{arm}/{stage}] last.pt at epoch end only (batch {total})", flush=True)
        loader = fabric.setup_dataloaders(loader)
    for epoch in range(len(history), epochs):
        wrapped.train()
        dataset.epoch = epoch + 1
        batches = loader
        if marks or skip:
            windows = CheckpointWindows(split, size, workers, marks, skip, worker_states)
            raw = paper_loader(windows, size, workers)
            raw.collate_fn = windows.collate
            if skip:
                # Recreate the original worker seeds without advancing the restored main RNG.
                raw.generator = torch.Generator().set_state(epoch_cpu_rng)
            else:
                epoch_cpu_rng = torch.get_rng_state()
            batches = windows.batches(fabric.setup_dataloaders(raw))
        title = f"[{arm}/{stage}] epoch {epoch+1}/{epochs}"
        with tqdm(batches, total=total, initial=skip, desc=title, unit="batch",
                  mininterval=0, miniters=1, file=sys.stdout) as bar:
            for batch in bar:
                loss = batch_loss(wrapped, batch, with_depth)
                fabric.backward(loss)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                update += 1
                losses.append(loss.item())
                bar.set_postfix(loss=f"{losses[-1]:.5f}", refresh=False)
                if len(losses) in save_at:
                    score = float(np.mean(losses))
                    if not math.isfinite(score):
                        raise RuntimeError(f"Nonfinite loss in {title}")
                    save_last(checkpoint(score), next_batch=len(losses), batch_losses=losses,
                              epoch_cpu_rng=epoch_cpu_rng, worker_states=windows.states)
                    bar.write(f"{title} saved last.pt at batch {len(losses)}/{total}", file=sys.stdout)
        if len(losses) != total:
            raise RuntimeError(f"Incomplete epoch in {title}: {len(losses)}/{total} batches")
        score = float(np.mean(losses))
        if not math.isfinite(score):
            raise RuntimeError(f"Nonfinite loss in {title}")
        if args.smoke and with_depth and not adapter.output[-1].weight.count_nonzero().item():
            raise RuntimeError("Depth/state adapter did not receive an optimizer update")
        history.append(score)
        best_epoch = history.index(min(history)) + 1
        bundle = checkpoint(score)
        save_last(bundle)
        if best_epoch == epoch+1:
            save_torch(best, bundle)
        save_loss_log(log, history)
        print(f"{title} train_loss={score:.6f} best={min(history):.6f}", flush=True)
        skip, losses, worker_states = 0, [], {}

    status = dict(experiment=experiment, arm=arm, stage=stage, epochs=epochs,
                  shared_initial_sha256=initial, split_sha256=split_hash, train_windows=len(split),
                  best_train_loss=min(history), best_epoch=history.index(min(history))+1, updates=update)
    save_json(done, status)
    return status


def can_reset_workers(directory, previous, requested):
    """Only a manifest left before the first checkpoint may adopt new worker counts."""
    if any(path.name not in {".run.lock", "training.json", "crc_errors.jsonl"}
           for path in directory.iterdir()):
        return False
    updated = dict(previous, first_num_workers=requested["first_num_workers"],
                   second_num_workers=requested["second_num_workers"])
    return fabric_experiment(updated) == fabric_experiment(requested)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, default="depth_state")
    parser.add_argument("--dataset", choices=("D_D", "ABC_D"), default="D_D")
    parser.add_argument("--vision_encoder", choices=VISION_ENCODERS, default=DEFAULT_VISION_ENCODER)
    parser.add_argument("--data_source", choices=("auto", "cache", "npz"),
                        help="ABC_D requires the prepared cache by default. D_D uses it when available.")
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--num_workers", type=int, help="Override both stages unless specified separately")
    for stage, size in (("first", 32), ("second", 16)):
        parser.add_argument(f"--{stage}_epochs", type=int, default=15)
        parser.add_argument(f"--{stage}_batch_size", type=int, default=size)
        parser.add_argument(f"--{stage}_num_workers", type=int)
        parser.add_argument(f"--{stage}_save_every_batches", type=save_interval,
                            help="last.pt interval per epoch: batch count, percent, or 0 for epoch end only")
    args = parser.parse_args()
    if ((args.first_save_every_batches or args.second_save_every_batches)
            and not supports_batch_checkpoints(args.dataset, args.vision_encoder)):
        parser.error("Batch checkpoint intervals are supported for ABC_D and D_D with ViT-B-16")
    for stage, default in (("first", 8), ("second", 6)):
        key = f"{stage}_num_workers"
        if getattr(args, key) is None:
            setattr(args, key, default if args.num_workers is None else args.num_workers)
    if args.smoke:
        args.first_epochs = args.second_epochs = 1
    if (min(args.first_epochs, args.second_epochs, args.first_batch_size, args.second_batch_size) < 1
            or min(args.first_num_workers, args.second_num_workers) < 0):
        parser.error("Expected positive epoch and batch counts and nonnegative worker counts")
    if os.environ.get("PYTHONHASHSEED") != str(SEED):
        os.environ["PYTHONHASHSEED"] = str(SEED)
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    torch.set_float32_matmul_precision("medium")
    directory = output_dir(args.run_dir, args.smoke, args.dataset, args.vision_encoder) / args.arm
    # The explicit paired evaluation checks the same experiment identity for both arms.
    # Changing when last.pt is written does not change the training recipe.
    options = {k: v for k, v in vars(args).items()
               if k not in ("arm", "run_dir", "num_workers", "data_source",
                            "first_save_every_batches", "second_save_every_batches")}
    config = ROOT / "config_path.json"
    data = json.loads(config.read_text(encoding="utf-8"))
    options.update(recipe="paper_fabric_v1", seed=SEED, precision="16-mixed", shuffle=False,
                   prefetch_factor=1, checkpoint_metric="train_loss", dataset=f"task_{args.dataset}/training",
                   schema=SCHEMA, config_sha256=sha256_file(config),
                   action_sha256=sha256_file(Path(data["dataset_wo_image_path"]) / f"dataset_wo_image_{args.dataset}.pkl"),
                   code={name: sha256_file(Path(__file__).with_name(name))
                         for name in ("fabric_train.py", "condition.py")})
    root = Path(data["CALVIN_dataset_path"]) / options["dataset"]
    if args.dataset == "ABC_D":
        options["annotations_sha256"] = sha256_file(root / "lang_annotations/auto_lang_ann.npy")
    experiment = fabric_experiment(options)
    identity = dict(arm=args.arm, experiment=experiment, options=options)
    with RunLock(directory):
        print(f"[{args.arm}] training directory: {directory}", flush=True)
        args.frame_cache = None
        if not all((directory / stage / file).is_file()
                   for stage in ("first", "second") for file in ("best.pt", "complete.json")):
            source = args.data_source or ("cache" if args.dataset == "ABC_D" else "auto")
            args.frame_cache = training_cache(root, source, args.smoke)
            print(f"[observations] {args.frame_cache.folder if args.frame_cache else root}", flush=True)
        manifest = directory / "training.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            if previous["arm"] != args.arm or fabric_experiment(previous["options"]) != previous["experiment"]:
                parser.error(f"Inconsistent training record in {directory}")
            if previous["experiment"] == experiment:
                identity = previous
            elif can_reset_workers(directory, previous["options"], options):
                print("[training] No saved progress. Using the requested worker counts.", flush=True)
                save_json(manifest, identity)
            else:
                parser.error(f"Training settings differ in {directory}. Choose a fresh --run_dir.")
        else:
            save_json(manifest, identity)
        first = train_stage("first", args, directory, experiment)
        torch.cuda.empty_cache()
        second = train_stage("second", args, directory, experiment)
        save_json(directory / "complete.json", dict(identity, first=first, second=second))
        print(f"[complete] {directory / 'second/best.pt'}", flush=True)
