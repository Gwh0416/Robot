import os
import sys
import time
import argparse
from datetime import datetime
from pathlib import Path
import yaml
import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from tensorboardX import SummaryWriter
import open_clip
from diffusers.optimization import get_scheduler

from lightning.fabric import Fabric

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from SwinModel.datasets.calvin.data_enhence import my_mixup
from SwinModel.datasets.calvin.data_random import CalvinDataset
from SwinModel.models.fusion.ModalityFusioner import (
    DEFAULT_FUSION_MODE,
    FUSION_MODES,
    DiffusionActionModel,
    resolve_fusion_mode,
)
from SwinModel.models.common.my_utils import get_parameter_number, remove_prefix
from SwinModel.inference.horizon_config import (
    add_horizon_arguments, horizon_overrides, resolve_horizon_config,
)

torch.set_float32_matmul_precision('medium')


def save_rng_state():
    state = {
        "random_state": random.getstate(),
        "numpy_state": np.random.get_state(),
        "torch_state": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_state_all"] = torch.cuda.get_rng_state_all()
    return state


def load_rng_state(state):
    try:
        random.setstate(state["random_state"])
        np.random.set_state(state["numpy_state"])
        torch.random.set_rng_state(state["torch_state"])
        if torch.cuda.is_available() and "cuda_state_all" in state:
            torch.cuda.set_rng_state_all(state["cuda_state_all"])
    except Exception as e:
        print(f"[WARN] Failed to restore RNG state: {e}")



def train(args):
    horizon_options = horizon_overrides(args)
    horizon_config = resolve_horizon_config(overrides=horizon_options)
    # Fabric 初始化
    fabric = Fabric(accelerator=args.accelerator, precision=args.precision)
    fabric.seed_everything(args.seed)

    print("it is DDP training")
    start_epoch = -1
    start_batch_idx = 0

    # 模型与图像处理器（CLIP）
    clip_vision_encoder_path: str = args.clip_vision_encoder_path
    clip_pretrained_path: str = args.clip_pretrained_path
    clip_encoder, _, image_processor = open_clip.create_model_and_transforms(
        clip_vision_encoder_path,
        pretrained=clip_pretrained_path
    )
    vision_encoder = clip_encoder.visual
    print(image_processor)

    # 配置（改为从 args 读取）
    pred_horizon = args.pred_horizon
    obs_horizon = args.obs_horizon
    action_horizon = args.action_horizon
    obs_dim = args.obs_dim
    action_dim = args.action_dim

    training_mode = args.training_mode
    dataset_name = args.dataset_name

    if dataset_name not in {"ABC_D", "ABCD_D", "D_D"}:
        raise ValueError("dataset_name error")

    # 训练轮数
    num_epochs = args.num_epochs

    # 数据集
    if training_mode in ("first", "second"):
        dataset = CalvinDataset(
            dataset_name=dataset_name,
            image_processor=image_processor,
            obs_horizon=obs_horizon,
            pred_horizon=pred_horizon,
            training_mode=training_mode
        )
    else:
        raise NotImplementedError("pretrain 模式的数据集在本例中未实现")

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=args.shuffle,
        pin_memory=args.pin_memory,
        # 每个 worker 仅预取一批，降低主机内存占用。
        prefetch_factor=1 if args.num_workers > 0 else None,
    )

    # 模型构建
    with fabric.init_module():
        model = DiffusionActionModel(
            vision_encoder=vision_encoder,
            pred_horizon=pred_horizon,
            obs_horizon=obs_horizon,
            obs_dim=obs_dim,
            action_dim=action_dim,
            have_connector=True if training_mode == "second" else False,
            diffusion_model=args.diffusion_model,
            fusion_mode=args.fusion_mode,
        )

        if training_mode == "first":
            model.requires_grad_(True)
            modality_fusioner = model.nets["modality_fusioner"]
            modality_fusioner.configure_vision_encoder_trainability(
                trainable_last_n_blocks=1
            )

        if training_mode == "second" and args.continue_ckpt is None and args.checkpoint is not None:
            checkpoint = fabric.load(args.checkpoint)
            horizon_config = resolve_horizon_config(checkpoint, horizon_options)
            resolve_fusion_mode(args.fusion_mode, checkpoint)
            model_state_dict = remove_prefix(checkpoint['model_state_dict'])
            msg0 = model.load_state_dict(model_state_dict, strict=False)
            model.requires_grad_(True)
            print(get_parameter_number(model))
            print(msg0)

    # 优化器（lr、weight_decay 改为从 args）
    optimizer = torch.optim.AdamW(
        params=model.parameters(),
        lr=2e-5,
        weight_decay=1e-6
    )

    # Fabric setup
    model, optimizer = fabric.setup(model, optimizer, move_to_device=True)
    dataloader = fabric.setup_dataloaders(dataloader)

    # 学习率调度
    steps_per_epoch = len(dataloader)
    if steps_per_epoch == 0:
        raise RuntimeError("Empty dataloader. Check dataset or batch size.")

    num_training_steps_total = steps_per_epoch * num_epochs
    num_warmup_steps = args.num_warmup_steps
    scheduler_name = args.scheduler_name

    lr_scheduler = get_scheduler(
        name=scheduler_name,
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps_total
    )

    # 可能的恢复
    best_loss = float("inf")
    global_step = 0
    rng_state = None
    start_batch_idx = 0
    resume_same_epoch = False
    start_from_epoch = start_epoch + 1

    if args.continue_ckpt is not None:
        print("loading checkpoint for resume training...")
        checkpoint = fabric.load(args.continue_ckpt)
        horizon_config = resolve_horizon_config(checkpoint, horizon_options)
        resolve_fusion_mode(args.fusion_mode, checkpoint)
        model_state_dict = remove_prefix(checkpoint['model_state_dict'])
        missing_unexpected = model.load_state_dict(model_state_dict, strict=False)
        print(f"[INFO] Loaded model. missing/unexpected: {missing_unexpected}")

        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("[INFO] Optimizer state loaded.")
        elif 'optimizer_statedict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_statedict'])
            print("[INFO] Optimizer state loaded. (legacy key)")

        if 'lr_scheduler_state_dict' in checkpoint:
            if 'num_training_steps_total' in checkpoint:
                num_training_steps_total = int(checkpoint['num_training_steps_total'])
                lr_scheduler = get_scheduler(
                    name=checkpoint.get('scheduler_name', scheduler_name),
                    optimizer=optimizer,
                    num_warmup_steps=int(checkpoint.get('num_warmup_steps', num_warmup_steps)),
                    num_training_steps=num_training_steps_total
                )
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler_state_dict'])
            print("[INFO] LR scheduler state loaded.")
        else:
            print("[WARN] lr_scheduler_state_dict not found in checkpoint; LR schedule will restart.")

        start_epoch = int(checkpoint.get('epoch', -1))
        global_step = int(checkpoint.get('global_step', 0))
        best_loss = float(checkpoint.get('best_loss', float("inf")))
        start_batch_idx = int(checkpoint.get('start_batch_idx', 0))
        if start_batch_idx > 0:
            resume_same_epoch = True
            print(f"[INFO] Batch-level resume: continuing epoch {start_epoch} from batch {start_batch_idx}.")

        if 'rng_state' in checkpoint:
            rng_state = checkpoint['rng_state']
            load_rng_state(rng_state)
            print("[INFO] RNG state restored.")

        start_from_epoch = start_epoch if resume_same_epoch else start_epoch + 1
        print(f"[INFO] Resuming from epoch {start_from_epoch} (batch {start_batch_idx}), "
              f"global_step={global_step}, best_loss={best_loss}")

    # batch 级续训的采样器级跳过：shuffle=False 时把 DataLoader 直接构建成
    # "从 start_batch_idx 对应样本开始"的截断版，被跳过的 batch 完全不加载
    skip_in_loop = False
    batch_offset = 0  # 本轮启动时跳过的 batch 数（截断加载器的 batch_idx 要加上它才是 epoch 内真实位置）
    if resume_same_epoch:
        if args.shuffle:
            print("[WARN] shuffle=True: batch-level resume falls back to skip-by-iteration "
                  "(skipped batches are still loaded from disk).")
            skip_in_loop = True
        else:
            start_sample = start_batch_idx * args.batch_size
            batch_offset = start_batch_idx
            trimmed_loader = torch.utils.data.DataLoader(
                torch.utils.data.Subset(dataset, range(start_sample, len(dataset))),
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                shuffle=False,
                pin_memory=args.pin_memory,
                prefetch_factor=1 if args.num_workers > 0 else None,
            )
            dataloader = fabric.setup_dataloaders(trimmed_loader)
            print(f"[INFO] Sampler-level skip: dataloader starts at sample {start_sample} "
                  f"(batch {start_batch_idx}), no loading overhead for skipped batches.")

    # 日志与模型保存目录（支持覆盖）
    if horizon_config.mode == "autohorizon" and (
        args.diffusion_model != "Swin" or args.pred_horizon != 16 or args.obs_horizon != 2
    ):
        raise ValueError("AutoHorizon-Swin evaluation requires Swin, pred_horizon=16, obs_horizon=2")
    print(f"[execution settings] {horizon_config.to_dict()} (checkpoint metadata only; noise-MSE training)")
    # 运行目录以「扩散头_融合方式」命名，first/second 两阶段共用一个文件夹
    run_name = f"{args.diffusion_model}_{args.fusion_mode}"
    ckpt_folder_path = args.ckpt_root or os.path.join("./ckpt", run_name)
    os.makedirs(ckpt_folder_path, exist_ok=True)

    log_tag = datetime.strftime(datetime.now(), '%Y-%m-%d-%H-%M-%S')
    log_root = args.log_root or os.path.join("./log", run_name)

    # 续训时复用该阶段最近一次的 log 文件夹（不新建），TensorBoard 曲线得以连续
    stage_prefix = f"{training_mode}-{args.save_name}"
    if args.continue_ckpt and os.path.isdir(log_root):
        existing_logs = sorted(
            d for d in os.listdir(log_root)
            if os.path.isdir(os.path.join(log_root, d)) and d.startswith(f"{stage_prefix}-")
        )
    else:
        existing_logs = []
    if existing_logs:
        log_dir = os.path.join(log_root, existing_logs[-1])
        print(f"[INFO] Resume run: appending logs to existing dir {log_dir}")
    else:
        log_dir = os.path.join(log_root, f"{stage_prefix}-{log_tag}")

    writer = SummaryWriter(log_dir=log_dir)

    # 训练
    seed_bias = 0
    if training_mode == "second":
        seed_bias = 100

    scheduler_meta = {
        "scheduler_name": scheduler_name,
        "num_warmup_steps": num_warmup_steps,
        "num_training_steps_total": num_training_steps_total
    }

    last_ckpt_path = os.path.join(
        ckpt_folder_path,
        f"last_model-{training_mode}-{dataset_name}-{args.save_name}.pt"
    )

    def build_ckpt_payload(epoch_idx, next_batch_idx, best_loss_value):
        payload = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'lr_scheduler_state_dict': lr_scheduler.state_dict(),
            'epoch': epoch_idx,
            'start_batch_idx': next_batch_idx,
            'global_step': global_step,
            'best_loss': best_loss_value,
            'rng_state': save_rng_state(),
            'save_time': datetime.strftime(datetime.now(), '%Y-%m-%d %H:%M:%S'),
            'fusion_mode': args.fusion_mode,
            'execution_horizon_config': horizon_config.to_dict(),
            'policy_config': dict(vision_encoder=args.clip_vision_encoder_path,
                                  pred_horizon=args.pred_horizon, obs_horizon=args.obs_horizon),
        }
        payload.update(scheduler_meta)
        return payload

    total = sum(p.numel() for p in model.parameters())
    print(f"model total params: {total} ({total / 1e6:.3f}M)")

    window_losses = []  # 步级 loss 的滑动窗口（跨 epoch 共用）

    with tqdm(range(start_from_epoch, num_epochs), desc='Epoch', ncols=100) as tglobal:
        for epoch_idx in tglobal:
            epoch_loss_list = []
            with tqdm(dataloader, desc='Batch', leave=False, ncols=100) as tepoch:
                for batch_idx, nbatch in enumerate(tepoch):
                    if skip_in_loop and epoch_idx == start_epoch and batch_idx < start_batch_idx:
                        continue  # 回退路径（shuffle=True）：数据照常加载，仅跳过训练

                    observe_space, task, language_x, padding_mask, action_space = nbatch
                    rgb_static = observe_space["rgb_static"]
                    rgb_gripper = observe_space["rgb_gripper"]
                    depth_static = observe_space["depth_static"]
                    depth_gripper = observe_space["depth_gripper"]
                    rel_actions = action_space["rel_actions"]
                    language_x = language_x

                    # Mixup 开关
                    if training_mode == "second" and dataset_name == "ABC_D" and args.mixup_enabled:
                        rgb_static, rgb_gripper, depth_static, depth_gripper, rel_actions, language_x = my_mixup(
                            [rgb_static, rgb_gripper, depth_static, depth_gripper, rel_actions, language_x]
                        )

                    noise_pred, noise = model(rgb_static, rgb_gripper, depth_static, depth_gripper, rel_actions, language_x)
                    loss = F.mse_loss(noise_pred, noise)

                    fabric.backward(loss)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                    lr_scheduler.step()

                    loss_val = float(loss.item())
                    epoch_loss_list.append(loss_val)
                    window_losses.append(loss_val)
                    if len(window_losses) >= args.log_every_steps:
                        # 步级 loss：每 N 步记录一个窗口均值，横轴为 global_step
                        writer.add_scalar(tag="step_loss",
                                          scalar_value=float(np.mean(window_losses)),
                                          global_step=global_step)
                        window_losses.clear()
                    tepoch.set_postfix(loss=loss_val)
                    global_step += 1

                    if args.save_last_steps > 0 and global_step % args.save_last_steps == 0:
                        # batch_offset + batch_idx + 1 = epoch 内真实下一个 batch 位置
                        fabric.save(last_ckpt_path, build_ckpt_payload(epoch_idx, batch_offset + batch_idx + 1, best_loss))

            avg_loss = float(np.mean(epoch_loss_list)) if len(epoch_loss_list) > 0 else float("nan")
            partial_epoch = resume_same_epoch and epoch_idx == start_epoch
            writer.add_scalar(tag="epoch_loss", scalar_value=avg_loss, global_step=epoch_idx)
            tglobal.set_postfix(loss=avg_loss)

            # 每 epoch 末保存 last checkpoint（下一 epoch 从 batch 0 开始），支持断点续训
            fabric.save(last_ckpt_path, build_ckpt_payload(epoch_idx, 0, best_loss))

            if partial_epoch:
                print("[INFO] Partial epoch (batch-level resume), best checkpoint not updated this epoch.")
            elif avg_loss < best_loss:
                best_loss = avg_loss
                best_ckpt_path = os.path.join(
                    ckpt_folder_path,
                    f"best_model-{training_mode}-{dataset_name}-{args.save_name}.pt"
                )
                fabric.save(best_ckpt_path, build_ckpt_payload(epoch_idx, 0, best_loss))
                print(f"[INFO] New best saved: {best_ckpt_path} (loss={best_loss:.6f})")

            print("saving complete!")

    print("Training finished.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='configurating the extraction specifications')
    add_horizon_arguments(parser)
    parser.add_argument('--config', type=str, default=None, help="YAML config file path")  # 新增

    # 现有参数
    parser.add_argument('--world_size', type=int, default=1, help="the number of GPUs in DDP training")
    parser.add_argument('--training_mode', type=str, default="second", help="only support 'first' and 'second'")
    parser.add_argument('--dataset_name', type=str, default="ABCD_D")
    parser.add_argument('--checkpoint', type=str, default=None, help="the checkpoint path for second stage training (init)")
    parser.add_argument("--continue_ckpt", type=str, default=None, help="resume training from this checkpoint")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--save_name", type=str, default="exp")
    parser.add_argument("--diffusion_model", type=str, default="Swin")
    parser.add_argument(
        "--fusion_mode",
        choices=FUSION_MODES,
        default=DEFAULT_FUSION_MODE,
    )

    # 新增：训练/优化/调度相关
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--scheduler_name", type=str, default="cosine")
    parser.add_argument("--num_warmup_steps", type=int, default=500)

    # 新增：Fabric/设备
    parser.add_argument("--accelerator", type=str, default="cuda")
    parser.add_argument("--precision", type=str, default="16-mixed")
    parser.add_argument("--seed", type=int, default=416)

    # 新增：数据与 IO
    parser.add_argument("--shuffle", type=bool, default=False)
    parser.add_argument("--pin_memory", type=bool, default=True)
    parser.add_argument("--ckpt_root", type=str, default=None, help="override checkpoint root dir")
    parser.add_argument("--log_root", type=str, default=None, help="override log root dir")

    # 新增：模型结构相关
    parser.add_argument("--pred_horizon", type=int, default=16)
    parser.add_argument("--obs_horizon", type=int, default=2)
    parser.add_argument("--action_horizon", type=int, default=7)
    parser.add_argument("--obs_dim", type=int, default=768)
    parser.add_argument("--action_dim", type=int, default=7)
    parser.add_argument("--clip_vision_encoder_path", type=str, default="ViT-B-16")
    parser.add_argument("--clip_pretrained_path", type=str, default="./clip_ckpt/ViT-B-16/open_clip_pytorch_model.bin")

    parser.add_argument("--mixup_enabled", type=bool, default=True)
    parser.add_argument("--save_last_steps", type=int, default=1000,
                        help="save a batch-level resumable last checkpoint every N optimizer steps (0 disables)")
    parser.add_argument("--log_every_steps", type=int, default=500,
                        help="log windowed step_loss to TensorBoard every N optimizer steps")

    defaults = parser.parse_args([])
    args = parser.parse_args()

    if args.config is not None:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        for k, v in cfg.items():
            if hasattr(args, k):
                if getattr(args, k) == getattr(defaults, k):
                    setattr(args, k, v)

    train(args)
