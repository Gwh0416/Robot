#!/usr/bin/env python3
import os
import random
import time
from collections import deque, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data import DataLoader, Dataset, Subset
from tensorboardX import SummaryWriter
from transformers import AutoImageProcessor, SwinModel
import open_clip
from diffusers.optimization import get_scheduler
from lightning.fabric import Fabric
from tqdm.auto import tqdm

from diffusion_modules import ConditionalUnet1D
from diffusers.training_utils import EMAModel
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from calvin_data.data_enhence import my_mixup
from calvin_data.data_random import CalvinDataset
from my_utils import get_parameter_number, remove_prefix
from ModalityFusioner import ModalityFusioner, LanguageConnecter, DiffusionActionModel

fabric = Fabric(accelerator="cuda", precision="16-mixed")
fabric.seed_everything(416)


# ------------------------ Sampling & Core-Set Utilities ------------------------ #
class HardSampleBuffer:
    def __init__(self, max_size=10000):
        self.pool = deque(maxlen=max_size)
        self.losses = {}

    def update(self, batch_idxs, batch_losses, keep_topk=32):
        topk = sorted(zip(batch_idxs, batch_losses), key=lambda x: -x[1])[:keep_topk]
        for idx, loss in topk:
            self.losses[idx] = loss
            self.pool.append(idx)

    def sample(self, n):
        return random.sample(self.pool, min(len(self.pool), n))


# def select_core_set(model, dataset, k, sample_size=50000, batch_size=256, device="cuda"):
#     # 随机抽 sample_size 个样本进行增量聚类
#     N = len(dataset)
#     idxs = random.sample(range(N), min(N, sample_size))
#     mbk = MiniBatchKMeans(n_clusters=k, batch_size=batch_size)
#     for i in range(0, len(idxs), batch_size):
#         batch_idx = idxs[i:i+batch_size]
#         imgs = torch.stack([dataset[j][0]['rgb_static'] for j in batch_idx]).to(device)
#         with torch.no_grad():
#             feats = model.nets["modality_fusioner"].vision_encoder(imgs)
#             feats = feats.mean(dim=1).cpu().numpy()
#         mbk.partial_fit(feats)
#     core_idxs = []
#     for i in range(0, len(idxs), batch_size):
#         batch_idx = idxs[i:i+batch_size]
#         imgs = torch.stack([dataset[j][0]['rgb_static'] for j in batch_idx]).to(device)
#         with torch.no_grad():
#             feats = model.nets["modality_fusioner"].vision_encoder(imgs)
#             feats = feats.mean(dim=1).cpu().numpy()
#         labels = mbk.predict(feats)
#         for lbl in set(labels):
#             group = [j for j, l in enumerate(labels) if l == lbl]
#             center = mbk.cluster_centers_[lbl]
#             j_min = min(group, key=lambda j: np.linalg.norm(feats[j] - center))
#             core_idxs.append(batch_idx[j_min])
#     return core_idxs


# def select_core_set(model, dataset, k, sample_size=50000, batch_size=64, device="cuda"):
#     """
#     核心子集选择：对观测帧使用两帧rgb_static图像做增量聚类，选每簇代表样本
#     dataset[j][0]['rgb_static'] shape = [obs_horizon, 3, H, W]
#     取两帧分别编码后特征向量平均作为样本特征
#     """
#     N = len(dataset)
#     idxs = random.sample(range(N), min(N, sample_size))
#     mbk = MiniBatchKMeans(n_clusters=k, batch_size=batch_size)
#     # 阶段1：增量拟合聚类中心
#     for i in range(0, len(idxs), batch_size):
#         batch_idx = idxs[i:i + batch_size]
#         # 收集两帧图像
#         imgs0 = torch.stack([dataset[j][0]['rgb_static'][0] for j in batch_idx])
#         imgs1 = torch.stack([dataset[j][0]['rgb_static'][1] for j in batch_idx])
#         with torch.no_grad():
#             _, feats0 = model.nets["modality_fusioner"].vision_encoder(imgs0)
#             _, feats1 = model.nets["modality_fusioner"].vision_encoder(imgs1)
#             # 统一处理 [B, N, C] 或 [B, C] 输出
#             if feats0.dim() == 3:
#                 feats0 = feats0.mean(dim=1)
#                 feats1 = feats1.mean(dim=1)
#             # 两帧特征平均
#             feats = ((feats0 + feats1) * 0.5).cpu().numpy()
#         mbk.partial_fit(feats)
#     # 阶段2：选簇中心代表
#     core_idxs = []
#     for i in range(0, len(idxs), batch_size):
#         batch_idx = idxs[i:i + batch_size]
#         imgs0 = torch.stack([dataset[j][0]['rgb_static'][0] for j in batch_idx])
#         imgs1 = torch.stack([dataset[j][0]['rgb_static'][1] for j in batch_idx])
#         with torch.no_grad():
#             _, feats0 = model.nets["modality_fusioner"].vision_encoder(imgs0)
#             _, feats1 = model.nets["modality_fusioner"].vision_encoder(imgs1)
#             if feats0.dim() == 3:
#                 feats0 = feats0.mean(dim=1)
#                 feats1 = feats1.mean(dim=1)
#             feats = ((feats0 + feats1) * 0.5).cpu().numpy()
#         labels = mbk.predict(feats)
#         centers = mbk.cluster_centers_
#         for lbl in set(labels):
#             members = [m for m, l in enumerate(labels) if l == lbl]
#             center = centers[lbl]
#             j_min = min(members, key=lambda m: np.linalg.norm(feats[m] - center))
#             core_idxs.append(batch_idx[j_min])
#     return core_idxs


def select_core_set(model, dataset, k, sample_size=10000, batch_size=256, device="cuda"):
    """
    核心子集选择：使用两帧rgb_static图像做特征，先批量提取样本特征，再整体聚类，选每簇代表样本。
    dataset[j][0]['rgb_static'] shape = [obs_horizon, 3, H, W]
    """
    from tqdm.auto import tqdm as _tqdm
    model.to(device)

    # 随机抽样
    N = len(dataset)
    idxs = random.sample(range(N), min(N, sample_size))
    M = len(idxs)
    # 保证聚类簇数不超过样本数
    k_eff = min(k, M)
    if k_eff < k:
        print(f"Warning: reduced number of clusters from {k} to {k_eff} because sample size is {M}.")
    k = k_eff

    # 1) 特征提取
    feats_list = []
    print(f"Extracting features from {M} samples in batches of {batch_size}...")
    for i in _tqdm(range(0, M, batch_size), desc="Feature extraction", leave=False):
        batch_idx = idxs[i:i+batch_size]
        imgs0 = torch.stack([dataset[j][0]['rgb_static'][0] for j in batch_idx]).to(device)
        imgs1 = torch.stack([dataset[j][0]['rgb_static'][1] for j in batch_idx]).to(device)
        with torch.no_grad():
            _, f0 = model.nets["modality_fusioner"].vision_encoder(imgs0)
            _, f1 = model.nets["modality_fusioner"].vision_encoder(imgs1)
            if f0.dim() == 3:
                f0 = f0.mean(dim=1)
                f1 = f1.mean(dim=1)
            feats = ((f0 + f1) * 0.5).cpu().numpy()
        feats_list.append(feats)
    feats_all = np.concatenate(feats_list, axis=0)

    # 2) 聚类
    # print(f"Clustering {feats_all.shape[0]} samples into {k} clusters with MiniBatchKMeans...")
    # km = MiniBatchKMeans(n_clusters=k, batch_size=min(feats_all.shape[0], k*5))
    # km.fit(feats_all)
    # labels = km.labels_
    # centers = km.cluster_centers_
    print(f"Clustering {feats_all.shape[0]} samples into {k} clusters with partial_fit...")
    kmeans = MiniBatchKMeans(n_clusters=k, batch_size=min(len(idxs), k*5))
    for start in _tqdm(range(0, feats_all.shape[0], batch_size), desc="KMeans partial fit", leave=False):
        end = min(start + batch_size, feats_all.shape[0])
        kmeans.partial_fit(feats_all[start:end])
    print("Predicting cluster labels...")
    labels = kmeans.predict(feats_all)
    centers = kmeans.cluster_centers_

    # 3) 选代表样本
    print("Selecting representative sample from each cluster...")
    core_idxs = []
    for lbl in _tqdm(range(k), desc="Selecting cores", leave=False):
        members = np.where(labels == lbl)[0]
        if len(members) == 0:
            continue
        center = centers[lbl]
        # 计算欧氏距离
        dists = np.linalg.norm(feats_all[members] - center, axis=1)
        closest = members[np.argmin(dists)]
        core_idxs.append(idxs[int(closest)])

    print(f"Selected {len(core_idxs)} core samples for training.")
    return core_idxs


class TaskAdaptiveSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, hard_buffer, ema_loss, total_samples, p_hard=0.3, alpha=0.9):
        self.dataset = dataset
        self.hard_buffer = hard_buffer
        self.ema = ema_loss
        self.total_samples = total_samples
        self.p_hard = p_hard
        self.alpha = alpha
        # 构建任务到索引的映射
        self.indexes_of_task = defaultdict(list)
        for idx, item in enumerate(dataset):
            _, task, *_ = item
            self.indexes_of_task[task].append(idx)

    def __iter__(self):
        # 硬样本
        n_hard = int(self.total_samples * self.p_hard)
        hard_idxs = self.hard_buffer.sample(n_hard)
        rem = self.total_samples - len(hard_idxs)
        tasks = list(self.ema.keys())
        weights = np.array([self.ema[t] for t in tasks])
        weights = weights / weights.sum()
        counts = {t: int(rem * w) for t, w in zip(tasks, weights)}
        sampled = []
        for t, cnt in counts.items():
            idxs_t = self.indexes_of_task[t]
            sampled += random.sample(idxs_t, min(cnt, len(idxs_t)))
        all_idxs = hard_idxs + sampled
        random.shuffle(all_idxs)
        return iter(all_idxs)

    def __len__(self):
        return self.total_samples


class IndexedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        obs, task, language_x, padding_mask, action_space = self.dataset[idx]
        return idx, obs, task, language_x, padding_mask, action_space


# ------------------------ Training Script ------------------------ #

def train(args):
    # 构建视觉编码器
    clip_encoder, _, image_processor = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="./clip_ckpt/ViT-B-32/open_clip_pytorch_model.bin"
    )
    vision_encoder = clip_encoder.visual

    pred_horizon = 16
    obs_horizon = 2
    action_horizon = 7
    obs_dim = 768
    action_dim = 7

    training_mode = args.training_mode
    num_epochs = -1
    dataset_name = args.dataset_name
    checkpoint = args.checkpoint

    ckpt_folder_path = "ckpt"
    if not os.path.exists(ckpt_folder_path):
        os.makedirs(ckpt_folder_path)

    if dataset_name not in {"ABC_D", "ABCD_D", "D_D"}:
        raise ("dataset_name error")

    if training_mode == "pretrain":
        print("training on the unlabelled data")
        num_epochs = 2

        model = DiffusionActionModel(
            vision_encoder=vision_encoder,
            pred_horizon=16,
            obs_horizon=2,
            obs_dim=768,
            action_dim=7,
            have_connector=False
        )

    elif training_mode == "first":
        print("training on the first stage")
        num_epochs = 20
        with fabric.init_module():
            # model = DiffusionActionModel(
            #     vision_encoder=vision_encoder,
            #     pred_horizon=16,
            #     obs_horizon=2,
            #     obs_dim=768,
            #     action_dim=7,
            #     have_connector=False
            # )
            model = DiffusionActionModel(
                vision_encoder=vision_encoder,
                pred_horizon=pred_horizon,
                obs_horizon=obs_horizon,
                obs_dim=obs_dim,
                action_dim=action_dim,
                have_connector=False
            )
            # model = torch.compile(model)

            if args.continue_ckpt is not None:
                print("loading checkpoint...")
                checkpoint = fabric.load(args.continue_ckpt)
                model_state_dict = remove_prefix(checkpoint['model_state_dict'])
                start_epoch = checkpoint['epoch']
                msg0 = model.load_state_dict(model_state_dict, strict=False)

            model.requires_grad_(True)
            model.nets["modality_fusioner"].vision_encoder.requires_grad_(False)
            model.nets["modality_fusioner"].vision_encoder.transformer.resblocks[11].requires_grad_(True)
            # # 冻结整个 Swin 模型
            # model.nets["modality_fusioner"].vision_encoder.model.requires_grad_(False)
            #
            # # 解冻最后一个 stage 中的最后一个 block
            # for param in model.nets["modality_fusioner"].vision_encoder.model.encoder.layers[-1].blocks[
            #     -1].parameters():
            #     param.requires_grad = True
            print(get_parameter_number(model))

    elif training_mode == "second":
        print("resuming the training mode, reading the checkpoint...")
        if dataset_name == "ABCD_D":
            num_epochs = 5
        if dataset_name == "ABC_D":
            num_epochs = 20
        if dataset_name == "D_D":
            num_epochs = 5
        with fabric.init_module():
            # model = DiffusionActionModel(
            #     vision_encoder=vision_encoder,
            #     pred_horizon=16,
            #     obs_horizon=2,
            #     obs_dim=768,
            #     action_dim=7,
            #     have_connector=True
            # )
            model = DiffusionActionModel(
                vision_encoder=vision_encoder,
                pred_horizon=pred_horizon,
                obs_horizon=obs_horizon,
                obs_dim=obs_dim,
                action_dim=action_dim,
                have_connector=True
            )
            if args.continue_ckpt is not None:
                print("loading checkpoint...")
                checkpoint = fabric.load(args.continue_ckpt)
                model_state_dict = remove_prefix(checkpoint['model_state_dict'])
                msg0 = model.load_state_dict(model_state_dict, strict=False)
                # optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                start_epoch = checkpoint['epoch']
                model.requires_grad_(True)
            else:
                checkpoint = fabric.load(checkpoint)
                model_state_dict = remove_prefix(checkpoint['model_state_dict'])
                msg0 = model.load_state_dict(model_state_dict, strict=False)
                # optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                model.requires_grad_(True)
                print(get_parameter_number(model))
                print(msg0)

    else:
        raise ("Training Model Error")

    # 全量数据集
    full_dataset = CalvinDataset(
        dataset_name=args.dataset_name,
        image_processor=image_processor,
        obs_horizon=2,
        pred_horizon=16,
        training_mode=args.training_mode
    )

    # 核心子集选取
    core_size = min(len(full_dataset), 5000)
    core_idxs = select_core_set(model, full_dataset, k=core_size)
    train_ds = Subset(full_dataset, core_idxs)
    train_ds = IndexedDataset(train_ds)

    # 初始化 buffer 和 EMA
    hard_buffer = HardSampleBuffer(max_size=2500)
    # 任务列表
    tasks = set()
    for _, task, *_ in train_ds:
        tasks.add(task)
    ema_loss = {t: 1.0 for t in tasks}

    # 自适应采样
    sampler = TaskAdaptiveSampler(
        train_ds, hard_buffer, ema_loss,
        total_samples=len(train_ds), p_hard=0.3, alpha=0.9
    )
    dataloader = DataLoader(
        train_ds, batch_size=args.batch_size,
        sampler=sampler, num_workers=args.num_workers,
        pin_memory=True
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-6)
    lr_scheduler = get_scheduler(
        name='cosine', optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=len(dataloader) * num_epochs
    )

    model, optimizer = fabric.setup(model, optimizer)
    dataloader = fabric.setup_dataloaders(dataloader)

    writer = SummaryWriter(log_dir=f"./log/Core-Set Selection-{args.training_mode}-{int(time.time())}")

    global_step = 0
    for epoch in range(num_epochs):
        epoch_losses = []
        for batch in tqdm(dataloader, desc=f"Epoch {epoch}"):
            idxs, observe_space, task, language_x, padding_mask, action_space = batch
            rgb_static = observe_space['rgb_static']
            rgb_gripper = observe_space['rgb_gripper']
            rel_actions = action_space['rel_actions']

            if args.training_mode == 'second' and args.dataset_name == 'ABC_D':
                rgb_static, rgb_gripper, rel_actions, language_x = my_mixup(
                    [rgb_static, rgb_gripper, rel_actions, language_x]
                )

            noise_pred, noise = model(rgb_static, rgb_gripper, rel_actions, language_x)
            loss = nn.functional.mse_loss(noise_pred, noise)

            fabric.backward(loss)
            optimizer.step()
            optimizer.zero_grad()
            lr_scheduler.step()

            loss_val = loss.item()
            epoch_losses.append(loss_val)

            # 更新难样本池和 EMA
            hard_buffer.update(idxs.tolist(), [loss_val] * len(idxs), keep_topk=16)
            # 如果 batch 中 task 多样，则等权更新
            for t in set(task.tolist()):
                ema_loss[t] = 0.9 * ema_loss[t] + 0.1 * loss_val

            # global_step += 1
            # if global_step % args.log_interval == 0:
            #     writer.add_scalar('batch_loss', loss_val, global_step)

        avg_loss = sum(epoch_losses) / len(epoch_losses)
        writer.add_scalar('epoch_loss', avg_loss, epoch)
        # 保存
        fabric.save(
            f"./ckpt/model-epoch{epoch}-{args.training_mode}-{args.dataset_name}-Core_Set_Selection.pt",
            {'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'epoch': epoch}
        )
        print(f"Epoch {epoch} completed, avg loss: {avg_loss:.4f}")


def parse_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--training_mode', type=str, default='first')
    parser.add_argument('--dataset_name', type=str, default='ABC_D')
    parser.add_argument('--continue_ckpt', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=4)
    # parser.add_argument('--num_epochs', type=int, default=20)
    parser.add_argument('--log_interval', type=int, default=100)
    parser.add_argument('--checkpoint', type=str, default=None,
                        help="the checkpoint path for second stage training")
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train(args)
