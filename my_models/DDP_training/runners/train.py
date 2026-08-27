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

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_models.DDP_training.datasets.calvin.data_enhence import my_mixup
from my_models.DDP_training.datasets.calvin.data_random import CalvinDataset
from my_models.DDP_training.models.fusion.ModalityFusioner import (
    DEFAULT_FUSION_MODE,
    FUSION_MODES,
    DiffusionActionModel,
    resolve_fusion_mode,
)
from my_models.DDP_training.models.common.my_utils import get_parameter_number, remove_prefix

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
            try:
                model.nets["modality_fusioner"].vision_encoder_rgb.requires_grad_(False)
                model.nets["modality_fusioner"].vision_encoder_rgb.transformer.resblocks[11].requires_grad_(True)
                model.nets["modality_fusioner"].vision_encoder_depth.requires_grad_(False)
                model.nets["modality_fusioner"].vision_encoder_depth.transformer.resblocks[11].requires_grad_(True)
            except Exception as e:
                print(f"[WARN] Freezing vision encoders failed or structure differs: {e}")

        if training_mode == "second" and args.continue_ckpt is None and args.checkpoint is not None:
            checkpoint = fabric.load(args.checkpoint)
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

    if args.continue_ckpt is not None:
        print("loading checkpoint for resume training...")
        checkpoint = fabric.load(args.continue_ckpt)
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
            print(f"[WARN] start_batch_idx={start_batch_idx} is saved but this script restarts at next epoch by default.")

        if 'rng_state' in checkpoint:
            rng_state = checkpoint['rng_state']
            load_rng_state(rng_state)
            print("[INFO] RNG state restored.")

        print(f"[INFO] Resuming from epoch {start_epoch+1}, global_step={global_step}, best_loss={best_loss}")

    # 日志与模型保存目录（支持覆盖）
    if not os.path.exists("ckpt"):
        os.makedirs("ckpt")
    ckpt_folder_path = args.ckpt_root or f"./ckpt_{dataset_name}"
    os.makedirs(ckpt_folder_path, exist_ok=True)

    log_tag = datetime.strftime(datetime.now(), '%Y-%m-%d-%H-%M-%S')
    log_root = args.log_root or f"./log_{dataset_name}"
    if training_mode == "first":
        writer = SummaryWriter(log_dir=os.path.join(log_root, f"first-{args.save_name}-{log_tag}"))
    else:
        writer = SummaryWriter(log_dir=os.path.join(log_root, f"second-{args.save_name}-{log_tag}"))

    # 训练
    seed_bias = 0
    if training_mode == "second":
        seed_bias = 100

    scheduler_meta = {
        "scheduler_name": scheduler_name,
        "num_warmup_steps": num_warmup_steps,
        "num_training_steps_total": num_training_steps_total
    }

    total = sum(p.numel() for p in model.parameters())
    print(f"model total params: {total} ({total / 1e6:.3f}M)")

    with tqdm(range(start_epoch + 1, num_epochs), desc='Epoch') as tglobal:
        for epoch_idx in tglobal:
            epoch_loss_list = []
            with tqdm(dataloader, desc='Batch', leave=False) as tepoch:
                for batch_idx, nbatch in enumerate(tepoch):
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
                    tepoch.set_postfix(loss=loss_val)
                    global_step += 1

            avg_loss = float(np.mean(epoch_loss_list)) if len(epoch_loss_list) > 0 else float("nan")
            writer.add_scalar(tag="epoch_loss", scalar_value=avg_loss, global_step=epoch_idx)
            tglobal.set_postfix(loss=avg_loss)

            last_ckpt_path = os.path.join(
                ckpt_folder_path,
                f"last_model-{training_mode}-{dataset_name}-{args.save_name}.pt"
            )
            ckpt_payload = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'lr_scheduler_state_dict': lr_scheduler.state_dict(),
                'epoch': epoch_idx,
                'global_step': global_step,
                'best_loss': best_loss,
                'rng_state': save_rng_state(),
                'save_time': datetime.strftime(datetime.now(), '%Y-%m-%d %H:%M:%S'),
                'fusion_mode': args.fusion_mode,
            }
            ckpt_payload.update(scheduler_meta)
            # 如需保存 last：取消注释
            # fabric.save(last_ckpt_path, ckpt_payload)

            if avg_loss < best_loss:
                best_loss = avg_loss
                best_ckpt_path = os.path.join(
                    ckpt_folder_path,
                    f"best_model-{training_mode}-{dataset_name}-{args.save_name}.pt"
                )
                ckpt_payload['best_loss'] = best_loss
                fabric.save(best_ckpt_path, ckpt_payload)
                print(f"[INFO] New best saved: {best_ckpt_path} (loss={best_loss:.6f})")

            print("saving complete!")

    print("Training finished.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='configurating the extraction specifications')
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
