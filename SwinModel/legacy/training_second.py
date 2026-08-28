import os
import time
import argparse
from datetime import datetime

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from tensorboardX import SummaryWriter
import open_clip
from diffusers.optimization import get_scheduler

from lightning.fabric import Fabric

# 你的项目内引用
from calvin_data.data_enhence import my_mixup
from calvin_data.data_random import CalvinDataset
from ModalityFusioner import ModalityFusioner, LanguageConnecter, DiffusionActionModel
# from ModalityFusioner_EVA import DiffusionActionModel
# from ModalityFusioner_split import DiffusionActionModel
from my_utils import get_parameter_number, remove_prefix

import random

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
    fabric = Fabric(accelerator="cuda", precision="16-mixed")
    fabric.seed_everything(416)

    print("it is DDP training")
    start_epoch = -1  # 用于控制从第几个epoch继续
    start_batch_idx = 0  # 若要从中断的batch继续，可扩展保存/跳过逻辑（本代码默认从下一个epoch开始）

    # 模型与图像处理器（CLIP）
    clip_vision_encoder_path: str = "ViT-B-16"
    clip_encoder, _, image_processor = open_clip.create_model_and_transforms(
        clip_vision_encoder_path,
        pretrained="./clip_ckpt/ViT-B-16/open_clip_pytorch_model.bin"
        # pretrained = "./clip_ckpt/META-b32/open_clip_pytorch_model.bin"
    )
    # clip_vision_encoder_path: str = "EVA02-B-16"
    # clip_vision_encoder_pretrained: str = "./clip_ckpt/EVA02-B-16-224/open_clip_pytorch_model.bin"
    # clip_encoder, _, image_processor = open_clip.create_model_and_transforms(
    #     clip_vision_encoder_path, pretrained=clip_vision_encoder_pretrained
    # )
    # clip_vision_encoder_path: str = "EVA02-B-16"
    # clip_vision_encoder_pretrained: str = "./clip_ckpt/EVA02-B-16-224/open_clip_pytorch_model.bin"
    # clip_encoder, _, image_processor = open_clip.create_model_and_transforms(
    #     clip_vision_encoder_path, pretrained=clip_vision_encoder_pretrained,
    # )

    vision_encoder = clip_encoder.visual
    print(image_processor)

    # 配置
    pred_horizon = 16
    obs_horizon = 2
    action_horizon = 7
    obs_dim = 768
    action_dim = 7

    # training_mode = args.training_mode
    dataset_name = args.dataset_name

    if dataset_name not in {"ABC_D", "ABCD_D", "D_D"}:
        raise ValueError("dataset_name error")

    # 训练轮数设定
    # if training_mode == "pretrain":
    #     num_epochs = 2
    # elif training_mode == "first":
    #     num_epochs = 10
    # elif training_mode == "second":
    #     if dataset_name == "ABCD_D":
    #         num_epochs = 10
    #     elif dataset_name == "ABC_D":
    #         num_epochs = 15
    #     elif dataset_name == "D_D":
    #         num_epochs = 10
    #     else:
    #         raise ValueError("dataset_name error")
    # else:
    #     raise ValueError("Training Mode Error")
    num_epochs = 20

    # 数据集
    # if training_mode in ("first", "second"):
    #     dataset = CalvinDataset(
    #         dataset_name=dataset_name,
    #         image_processor=image_processor,
    #         obs_horizon=obs_horizon,
    #         pred_horizon=pred_horizon,
    #         training_mode=training_mode
    #     )
    # else:
    #     raise NotImplementedError("pretrain 模式的数据集在本例中未实现")
    dataset = CalvinDataset(
        dataset_name=dataset_name,
        image_processor=image_processor,
        obs_horizon=obs_horizon,
        pred_horizon=pred_horizon,
        training_mode="second"
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,  # 若需要随机，可启用，并配合保存/恢复 sampler 与 RNG
        pin_memory=True,
    )

    # 模型构建（需在 init_module 内）
    with fabric.init_module():
        model = DiffusionActionModel(
            vision_encoder=vision_encoder,
            pred_horizon=pred_horizon,
            obs_horizon=obs_horizon,
            obs_dim=obs_dim,
            action_dim=action_dim,
            have_connector=True,
            diffusion_model=args.diffusion_model,
        )

        # 冻结策略（与原代码一致）
        # if training_mode == "first":
        #     model.requires_grad_(True)
        #     try:
        #         # 针对双分支RGB/Depth视觉编码器的冻结策略
        #         model.nets["modality_fusioner"].vision_encoder_rgb.requires_grad_(False)
        #         model.nets["modality_fusioner"].vision_encoder_rgb.transformer.resblocks[11].requires_grad_(True)
        #         model.nets["modality_fusioner"].vision_encoder_depth.requires_grad_(False)
        #         model.nets["modality_fusioner"].vision_encoder_depth.transformer.resblocks[11].requires_grad_(True)
        #     except Exception as e:
        #         print(f"[WARN] Freezing vision encoders failed or structure differs: {e}")
        #
        # if training_mode == "second" and args.continue_ckpt is None:
        #     checkpoint = fabric.load(args.checkpoint)
        #     model_state_dict = remove_prefix(checkpoint['model_state_dict'])
        #     msg0 = model.load_state_dict(model_state_dict, strict=False)
        #     # optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        #     model.requires_grad_(True)
        print(get_parameter_number(model))

    # 优化器（在设置 requires_grad_ 之后再创建）
    optimizer = torch.optim.AdamW(
        params=model.parameters(),  # 为保证resume一致性，不过滤 requires_grad
        lr=2e-5,
        weight_decay=1e-6
    )

    # 将模型和优化器交给 Fabric
    model, optimizer = fabric.setup(model, optimizer, move_to_device=True)
    dataloader = fabric.setup_dataloaders(dataloader)

    # 学习率调度
    # 用 steps 而非 epochs 驱动（每个 batch step 一次）
    steps_per_epoch = len(dataloader)
    if steps_per_epoch == 0:
        raise RuntimeError("Empty dataloader. Check dataset or batch size.")

    # 默认的总步数（可被 checkpoint 中保存的覆盖）
    num_training_steps_total = steps_per_epoch * num_epochs
    num_warmup_steps = 500
    scheduler_name = 'cosine'

    # 先创建一个调度器实例；后续若是续训，将加载其 state_dict 并覆盖 num_training_steps_total（保证完全一致）
    lr_scheduler = get_scheduler(
        name=scheduler_name,
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps_total
    )

    # 可能的恢复：从 continue_ckpt 加载
    best_loss = float("inf")
    global_step = 0
    rng_state = None

    if args.continue_ckpt is not None:
        print("loading checkpoint for resume training...")
        checkpoint = fabric.load(args.continue_ckpt)

        # 模型权重
        model_state_dict = remove_prefix(checkpoint['model_state_dict'])
        missing_unexpected = model.load_state_dict(model_state_dict, strict=False)
        print(f"[INFO] Loaded model. missing/unexpected: {missing_unexpected}")

        # 优化器
        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("[INFO] Optimizer state loaded.")
        elif 'optimizer_statedict' in checkpoint:  # 兼容旧键
            optimizer.load_state_dict(checkpoint['optimizer_statedict'])
            print("[INFO] Optimizer state loaded. (legacy key)")

        # 学习率调度器：确保 num_training_steps_total 一致，否则曲线会不同
        if 'lr_scheduler_state_dict' in checkpoint:
            # 如果保存了原训练总步数，用之覆盖，确保曲线一致
            if 'num_training_steps_total' in checkpoint:
                num_training_steps_total = int(checkpoint['num_training_steps_total'])
                # 重新创建一个完全一致的调度器，再load状态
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

        # 训练进度
        start_epoch = int(checkpoint.get('epoch', -1))
        global_step = int(checkpoint.get('global_step', 0))
        best_loss = float(checkpoint.get('best_loss', float("inf")))
        # 可选：batch 级恢复（本例保持从下个 epoch 开始）
        start_batch_idx = int(checkpoint.get('start_batch_idx', 0))
        if start_batch_idx > 0:
            print(f"[WARN] start_batch_idx={start_batch_idx} is saved but this script restarts at next epoch by default.")

        # RNG
        if 'rng_state' in checkpoint:
            rng_state = checkpoint['rng_state']
            load_rng_state(rng_state)
            print("[INFO] RNG state restored.")

        print(f"[INFO] Resuming from epoch {start_epoch+1}, global_step={global_step}, best_loss={best_loss}")

    # 日志与模型保存目录
    if not os.path.exists("ckpt"):
        os.makedirs("ckpt")
    ckpt_folder_path = f"./ckpt_{dataset_name}"
    os.makedirs(ckpt_folder_path, exist_ok=True)

    log_tag = datetime.strftime(datetime.now(), '%Y-%m-%d-%H-%M-%S')
    # if training_mode == "first":
    #     writer = SummaryWriter(log_dir=f"./log_{dataset_name}/first-{args.save_name}-" + log_tag)
    # else:
    #     writer = SummaryWriter(log_dir=f"./log_{dataset_name}/second-{args.save_name}-" + log_tag)
    writer = SummaryWriter(log_dir=f"./log_{dataset_name}/all-{args.save_name}-" + log_tag)
    # 训练
    seed_bias = 0
    # if training_mode == "second":
    #     seed_bias = 100

    # 为了在 checkpoint 中记录这些元信息，便于严格一致的恢复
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
            # 如需随机采样器，这里应设置 epoch
            # if hasattr(dataloader, "sampler") and hasattr(dataloader.sampler, "set_epoch"):
            #     dataloader.sampler.set_epoch(epoch_idx + seed_bias)

            with tqdm(dataloader, desc='Batch', leave=False) as tepoch:
                for batch_idx, nbatch in enumerate(tepoch):
                    # 若需要 batch 粒度恢复，可在此跳过已完成的batch
                    # if epoch_idx == start_epoch and batch_idx < start_batch_idx:
                    #     continue

                    observe_space, task, language_x, padding_mask, action_space = nbatch
                    rgb_static = observe_space["rgb_static"]      # [b, obs_t, 3, 224, 224]
                    rgb_gripper = observe_space["rgb_gripper"]    # [b, obs_t, 3, 224, 224]
                    depth_static = observe_space["depth_static"]  # [b, obs_t, 1/H, 224, 224]
                    depth_gripper = observe_space["depth_gripper"]
                    rel_actions = action_space["rel_actions"]     # [b, pred_t, 7]
                    language_x = language_x                        # [b, 16, 768]

                    if dataset_name == "ABC_D":
                        rgb_static, rgb_gripper, depth_static, depth_gripper, rel_actions, language_x = my_mixup(
                            [rgb_static, rgb_gripper, depth_static, depth_gripper, rel_actions, language_x]
                        )

                    noise_pred, noise = model(rgb_static, rgb_gripper, depth_static, depth_gripper, rel_actions, language_x)
                    loss = F.mse_loss(noise_pred, noise)
                    # model_pred, target_v, timesteps = model(
                    #     rgb_static, rgb_gripper, depth_static, depth_gripper, rel_actions, language_x
                    # )
                    # loss = F.mse_loss(model_pred, target_v)

                    fabric.backward(loss)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                    # 每个batch步进学习率
                    lr_scheduler.step()

                    # 记录
                    loss_val = float(loss.item())
                    epoch_loss_list.append(loss_val)
                    tepoch.set_postfix(loss=loss_val)

                    global_step += 1

            # 统计并写日志
            if len(epoch_loss_list) == 0:
                avg_loss = float("nan")
            else:
                avg_loss = float(np.mean(epoch_loss_list))

            writer.add_scalar(tag="epoch_loss", scalar_value=avg_loss, global_step=epoch_idx)
            tglobal.set_postfix(loss=avg_loss)

            # 保存 last ckpt（每个 epoch）
            last_ckpt_path = os.path.join(
                ckpt_folder_path,
                f"last_model-all-{dataset_name}-{args.save_name}.pt"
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
            }
            ckpt_payload.update(scheduler_meta)
            # fabric.save(last_ckpt_path, ckpt_payload)

            # 保存 best ckpt
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_ckpt_path = os.path.join(
                    ckpt_folder_path,
                    f"best_model-all-{dataset_name}-{args.save_name}.pt"
                )
                ckpt_payload['best_loss'] = best_loss
                fabric.save(best_ckpt_path, ckpt_payload)
                print(f"[INFO] New best saved: {best_ckpt_path} (loss={best_loss:.6f})")

            print("saving complete!")

    print("Training finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='configurating the extraction specifications')
    parser.add_argument('--world_size', type=int, default=1, help="the number of GPUs in DDP training")
    parser.add_argument('--training_mode', type=str, default="second", help="only support 'first' and 'second'")
    parser.add_argument('--dataset_name', type=str, default="D_D")
    parser.add_argument('--checkpoint', type=str, default=None, help="the checkpoint path for second stage training (init)")
    parser.add_argument("--continue_ckpt", type=str, default=None, help="resume training from this checkpoint")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--save_name", type=str, default="exp")
    parser.add_argument("--diffusion_model", type=str, default="Swin")
    args = parser.parse_args()

    train(args)
