"""Train a matched SwinRobo pair without loading a previous policy."""

import argparse
from contextlib import chdir
import json
import math
import os
from pathlib import Path
import sys

import open_clip
import torch
from torch.nn import functional as F
from tqdm import tqdm

# Preserve the public imports used by existing Motion and Outcome training runs.
from experiments.datasets import calvin
from experiments.datasets.calvin import SEED, VISUAL_KEYS, TrainingDataset, batches
from experiments.denoising_horizon.node_io import RunLock, fingerprint, save_json, save_torch, sha256_file
from SwinModel.models.fusion.ModalityFusioner import DiffusionActionModel
from .condition import DepthStateCondition, SCHEMA, encode_observation


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SWIN = ROOT / "SwinModel"
CLIP = SWIN / "clip_ckpt"
DEVICE = "cuda:0"
ARMS = ("baseline", "depth_state")
DEFAULT_VISION_ENCODER = "ViT-B-32"
VISION_ENCODERS = (DEFAULT_VISION_ENCODER, "ViT-B-16")
# Bump the checkpoint identity when data or optimization semantics change.
TRAINER_REVISION = "full_train_epoch_loss_v2"
# The move to experiments.datasets and the Windows CRC recovery change only I/O.
# Keep old run identities for these exact revisions, never for unknown readers.
OLD_READER_SHA256 = "415ebdd834662bb4a2a576b65192ed4c8802f79ebbe48cd0edf51a92aaf4b440"
MOVED_READER_SHA256 = "d710b9f95dcdea93ec91cccee9c93b7d9fedeae8553a237639c892725c3af6f7"
UNCACHED_READER_SHA256 = "d0c1aeb6e3af988a3b656861bb18da8746067a36c1fb3978a685eca0d121777b"
SPLIT_READER_SHA256 = "ac74f3427a3a434d72911563c0adb0016e6cc23b1ab0ab2ad510e65cbff747ca"


def reader_identity(current, previous):
    if previous is not None and current in (UNCACHED_READER_SHA256, SPLIT_READER_SHA256):
        saved = previous["options"]["code"].get("data.py")
        if saved in (OLD_READER_SHA256, MOVED_READER_SHA256, UNCACHED_READER_SHA256):
            return saved
    return current


def output_dir(run_dir, smoke, dataset="D_D", vision_encoder=DEFAULT_VISION_ENCODER):
    if run_dir:
        return Path(run_dir).resolve()
    if vision_encoder == "ViT-B-16":
        name = "smoke_b16_fabric" if smoke else "b16_fabric"
    else:
        name = "smoke_fabric" if smoke else "b32_fabric"
    return HERE / "runs" / (name + "_abc_d" if dataset == "ABC_D" else name)


def fabric_experiment(options):
    # Only these known I/O revisions share the original full-training recipe.
    # New manifests still record the actual file hash. ABC smoke changed size.
    code = options["code"]
    revision = code.get("fabric_train.py")
    with_b16_intervals = "9c38fcb785864d8624f9affddbefa51067a1e355dbe735eef4a94374d5c85302"
    with_encoder_choice = "7ea8e203e376eb7a44a4a4faa5424dfd45096805d2e9fa1bd98d27a3c05a1de9"
    with_save_intervals = "294d6a2173ce7fe4b2018d6c1c00da570bbdb564a4c90afc1cab3ae1251e46b4"
    with_mid_epoch = "9323ed04fb49f0520bfe71525cb56f320a8ffb7db052db62c1ccaa9f8abd24d4"
    with_cache = "f3f3c9ec4a31c750b8d30fa31b4d2980ba9593a54710ab0d3d40eac53bbfd0cc"
    with_abc = "e14f8d559652f626b8ff1b871a12de05a0696d54ad7ff183de0e0f5777131001"
    if revision == with_b16_intervals:
        revision = with_encoder_choice
    # B/32 was implicit in the previous recipe. B/16 must retain its own identity.
    if revision == with_encoder_choice and options.get("vision_encoder") == DEFAULT_VISION_ENCODER:
        options = {k: v for k, v in options.items() if k != "vision_encoder"}
        revision = with_save_intervals
    if revision in (with_mid_epoch, with_save_intervals):
        revision = with_cache
    if revision == with_cache and not (options.get("smoke") and options["dataset"] == "task_ABC_D/training"):
        revision = with_abc
    if revision == with_abc and options["dataset"] == "task_D_D/training":
        revision = "f2b1dc3d34dab7aa7f55ddcc48df82badf09b71458769507747282657febfd60"
    if revision != code.get("fabric_train.py"):
        options = dict(options, code={**code, "fabric_train.py": revision})
    return fingerprint(options)


def ddpm_target(policy, actions, generator):
    noise = torch.randn(actions.shape, device=DEVICE, generator=generator)
    scheduler = policy.noise_scheduler
    steps = torch.randint(scheduler.config.num_train_timesteps, (len(actions),),
                          device=DEVICE, generator=generator)
    return scheduler.add_noise(actions, noise, steps), steps, noise


def loss_for_batch(policy, adapter, batch, generator=None, *, target_fn=ddpm_target):
    observations, text, actions = batch
    text = text.to(DEVICE, non_blocking=True)
    actions = actions.to(DEVICE, non_blocking=True)
    visuals = [observations[name].to(DEVICE, non_blocking=True) for name in VISUAL_KEYS]
    with torch.autocast("cuda", dtype=torch.float16):
        if policy.have_connector:
            text = policy.nets["language_connecter"](text)
        condition = policy.nets["modality_fusioner"](*visuals, text)
        if adapter is not None:
            depth = observations["metric_depth"].to(DEVICE, non_blocking=True)
            state = observations["proprioception"].to(DEVICE, non_blocking=True)
            condition = adapter(condition, depth, state)
        sample, steps, target = target_fn(policy, actions, generator)
        predicted = policy.nets["noise_pred_net"](sample, steps, global_cond=condition)
    return F.mse_loss(predicted.float(), target)


def weight_bundle(policy, adapter, arm, stage, experiment, initial_hash, *, vision_encoder=DEFAULT_VISION_ENCODER):
    return dict(arm=arm, stage=stage, experiment=experiment, shared_initial_sha256=initial_hash,
                model_state_dict=policy.nets.state_dict(),
                condition_state_dict=adapter.state_dict() if adapter is not None else None,
                condition_schema=getattr(adapter, "schema", SCHEMA) if adapter is not None else None,
                policy_config=dict(vision_encoder=vision_encoder, pred_horizon=16, obs_horizon=2))


def load_weights(bundle, policy, adapter, allow_connector=False):
    missing, unexpected = policy.nets.load_state_dict(bundle["model_state_dict"], strict=not allow_connector)
    if allow_connector and (unexpected or any(not name.startswith("language_connecter.") for name in missing)):
        raise ValueError("Unexpected difference between first and second stage weights")
    if adapter is not None:
        adapter.load_state_dict(bundle["condition_state_dict"], strict=True)


def save_loss_log(path, losses):
    temporary = path.with_suffix(".tmp")
    rows = ["epoch\ttrain_loss\n"]
    rows.extend(f"{epoch}\t{loss:.6f}\n" for epoch, loss in enumerate(losses, 1))
    temporary.write_text("".join(rows), encoding="utf-8")
    os.replace(temporary, path)


def train_stage(stage, epochs, arm_dir, args, experiment, *, batch_loss=loss_for_batch, prepare_variant=None):
    stage_dir = arm_dir / stage
    status_path = stage_dir / "complete.json"
    best_path = stage_dir / "best.pt"
    if status_path.exists() and best_path.exists():
        return json.loads(status_path.read_text(encoding="utf-8"))

    print(f"[{args.arm}/{stage}] Loading dataset and model", flush=True)
    torch.manual_seed(SEED + (stage == "second"))
    clip, _, processor = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained=str(CLIP / "ViT-B-32/open_clip_pytorch_model.bin"))
    with chdir(SWIN):
        dataset = TrainingDataset(processor, stage, encode_observation if args.arm == "depth_state" else None, SEED,
                                  crc_log=arm_dir / "crc_errors.jsonl")
    policy = DiffusionActionModel(clip.visual, have_connector=stage == "second")
    del clip
    if stage == "first":
        policy.nets["modality_fusioner"].configure_vision_encoder_trainability(1)
    adapter = DepthStateCondition() if args.arm == "depth_state" else None
    if prepare_variant is not None:
        dataset, adapter = prepare_variant(dataset, arm_dir)
    if stage == "second":
        bundle = torch.load(arm_dir / "first/best.pt", map_location="cpu", weights_only=True)
        if bundle["experiment"] != experiment or bundle["arm"] != args.arm or bundle["stage"] != "first":
            raise ValueError("The first stage checkpoint belongs to a different experiment")
        load_weights(bundle, policy, adapter, allow_connector=True)
        initial_hash = bundle["shared_initial_sha256"]
        del bundle
    else:
        initial_hash = fingerprint(policy.nets.state_dict())
    policy.to(DEVICE)
    if adapter is not None:
        adapter.to(DEVICE)

    train_ids = list(range(len(dataset)))
    if args.smoke:
        train_ids = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(SEED))[:16].tolist()
    if not train_ids:
        raise ValueError("No training windows found in task_D_D/training")
    order, train_loader = batches(dataset, train_ids, args)
    report = dict(experiment=experiment, arm=args.arm, stage=stage, epochs=epochs,
                  train_windows=len(train_ids), split_sha256=fingerprint(train_ids), shared_initial_sha256=initial_hash)
    print(f"[{args.arm}/{stage}] epochs={epochs} train={len(train_ids)} "
          f"batch_size={args.batch_size} num_workers={args.num_workers}", flush=True)

    parameters = list(policy.parameters()) + (list(adapter.parameters()) if adapter is not None else [])
    optimizer = torch.optim.AdamW([p for p in parameters if p.requires_grad], lr=2e-5,
                                  weight_decay=1e-6, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    torch.manual_seed(SEED + 2)
    start_epoch, update = 0, 0
    best = float("inf")
    best_epoch = 0
    loss_history = []
    log_path = stage_dir / "train_loss.log"
    last_path = stage_dir / "last.pt"
    if last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        if (saved["experiment"] != experiment or saved["arm"] != args.arm or saved["stage"] != stage
                or saved["split_sha256"] != report["split_sha256"]):
            raise ValueError("The resume checkpoint uses different data or settings")
        start_epoch, update = saved["epoch"], saved["update"]
        loss_history = saved["loss_history"]
        if saved["next_batch"] != 0 or len(loss_history) != start_epoch:
            raise ValueError("Expected an epoch-end checkpoint with a complete training loss history")
        load_weights(saved, policy, adapter)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], DEVICE)
        best, best_epoch = saved["best"], saved["best_epoch"]
        del saved
        # Repair a best checkpoint interrupted after last.pt was committed.
        if best_epoch == start_epoch:
            stored_epoch = None
            if best_path.is_file():
                saved_best = torch.load(best_path, map_location="cpu", mmap=True, weights_only=True)
                stored_epoch = saved_best["epoch"]
                del saved_best
            if stored_epoch != best_epoch:
                checkpoint = weight_bundle(policy, adapter, args.arm, stage, experiment, initial_hash)
                save_torch(best_path, dict(checkpoint, train_loss=best, epoch=best_epoch))
        save_loss_log(log_path, loss_history)
        print(f"Resuming after {start_epoch}/{epochs} completed epochs", flush=True)

    batch_count = len(order)
    total_updates = batch_count * epochs
    warmup = min(500, max(1, total_updates // 20))
    for epoch in range(start_epoch, epochs):
        policy.train()
        if adapter is not None:
            adapter.train()
        order.epoch = epoch
        loss_sum = torch.zeros((), device=DEVICE)
        label = f"[{args.arm}/{stage}] epoch {epoch+1}/{epochs}"
        with tqdm(train_loader, total=batch_count, desc=label,
                  unit="batch", mininterval=0, miniters=1, file=sys.stdout) as bar:
            for batch in bar:
                loss = batch_loss(policy, adapter, batch)
                loss_sum.add_(loss.detach(), alpha=len(batch[-1]))
                scaler.scale(loss).backward()
                progress = max(0, update - warmup) / max(1, total_updates - warmup)
                factor = (update + 1) / warmup if update < warmup else .5 * (1 + math.cos(math.pi * progress))
                optimizer.param_groups[0]["lr"] = 2e-5 * factor
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                update += 1
                if update == 1 or update % 100 == 0:
                    bar.set_postfix(loss=f"{loss.item():.5f}", refresh=False)

        score = loss_sum.item() / len(train_ids)
        if not math.isfinite(score):
            raise RuntimeError(f"Non-finite training loss on epoch {epoch+1}")
        loss_history.append(score)
        checkpoint = weight_bundle(policy, adapter, args.arm, stage, experiment, initial_hash)
        improved = score < best
        if improved:
            best, best_epoch = score, epoch + 1
        save_torch(last_path, dict(checkpoint, epoch=epoch + 1, next_batch=0, update=update, best=best,
                                   best_epoch=best_epoch, split_sha256=report["split_sha256"],
                                   train_loss=score, loss_history=loss_history,
                                   optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                                   cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(DEVICE)))
        if improved:
            save_torch(best_path, dict(checkpoint, train_loss=best, epoch=best_epoch))
        save_loss_log(log_path, loss_history)
        print(f"{label} train_loss={score:.6f} best={best:.6f}", flush=True)

    report.update(best_train_loss=best, best_epoch=best_epoch, updates=update)
    save_json(status_path, report)
    return report


def train_from_cli(parser, run_directory, *, default_first_batch_size, batch_loss=loss_for_batch,
                   objective=None, prepare_variant=None):
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--first_epochs", type=int, default=15)
    parser.add_argument("--second_epochs", type=int, default=15)
    parser.add_argument("--first_batch_size", type=int, default=default_first_batch_size)
    parser.add_argument("--second_batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--first_num_workers", type=int, help="Workers per loader in the first training stage")
    parser.add_argument("--second_num_workers", type=int, help="Workers per loader in the second training stage")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    first_workers = args.num_workers if args.first_num_workers is None else args.first_num_workers
    second_workers = args.num_workers if args.second_num_workers is None else args.second_num_workers
    if args.smoke:
        args.first_epochs = args.second_epochs = 1
    if (min(args.first_epochs, args.second_epochs, args.first_batch_size, args.second_batch_size) < 1
            or min(first_workers, second_workers) < 0):
        parser.error("Expected positive epoch and batch counts and nonnegative workers")
    if os.environ.get("PYTHONHASHSEED") != str(SEED):
        os.environ["PYTHONHASHSEED"] = str(SEED)
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
    if not torch.cuda.is_available():
        parser.error("An available CUDA GPU is required")
    torch.set_num_threads(2)
    torch.cuda.set_device(DEVICE)
    options = {name: getattr(args, name) for name in
               ("first_epochs", "second_epochs", "first_batch_size", "second_batch_size", "smoke")}
    options.update(seed=SEED, schema=SCHEMA, dataset="task_D_D/training", checkpoint_metric="train_loss",
                   config_sha256=sha256_file(ROOT / "config_path.json"),
                   code={"train.py": TRAINER_REVISION, "data.py": sha256_file(calvin.__file__),
                         "condition.py": sha256_file(HERE / "condition.py")})
    if objective is not None:
        options["objective"] = objective
    arm_dir = run_directory(args.run_dir, args.smoke) / args.arm
    with RunLock(arm_dir):
        manifest = arm_dir / "training.json"
        previous = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else None
        options["code"]["data.py"] = reader_identity(options["code"]["data.py"], previous)
        experiment = fingerprint(options)
        identity = dict(experiment=experiment, arm=args.arm, options=options)
        if previous is not None and previous != identity:
            parser.error(f"Use a different --run_dir for changed training settings. Existing run: {arm_dir}")
        save_json(manifest, identity)
        first_args = argparse.Namespace(arm=args.arm, smoke=args.smoke,
                                        batch_size=args.first_batch_size, num_workers=first_workers)
        first = train_stage("first", args.first_epochs, arm_dir, first_args, experiment,
                            batch_loss=batch_loss, prepare_variant=prepare_variant)
        torch.cuda.empty_cache()
        second_args = argparse.Namespace(arm=args.arm, smoke=args.smoke,
                                         batch_size=args.second_batch_size, num_workers=second_workers)
        second = train_stage("second", args.second_epochs, arm_dir, second_args, experiment,
                             batch_loss=batch_loss, prepare_variant=prepare_variant)
        save_json(arm_dir / "complete.json", dict(identity, first=first, second=second))
        print(f"[complete] {arm_dir / 'second/best.pt'}", flush=True)


def main():
    # Flow and Contact Flow still import train_from_cli with their own objectives.
    # Only this entry point switches to the original SwinRobo Fabric recipe.
    from .fabric_train import main as train_depth_state
    train_depth_state()


if __name__ == "__main__":
    main()
