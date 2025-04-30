from matplotlib import pyplot as plt
from tensorboardX import SummaryWriter
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, SwinModel

from diffusion_modules import ConditionalUnet1D
from torch import nn
import open_clip
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.training_utils import EMAModel
from diffusers.optimization import get_scheduler
from tqdm.auto import tqdm
import torch
torch.set_float32_matmul_precision('medium')
import gc
import psutil
from calvin_data.data_enhence import my_mixup
from calvin_data.data_random import CalvinDataset
# from pretrain_data_random import PretrainCalvinDataset
from ModalityFusioner import ModalityFusioner, LanguageConnecter, DiffusionActionModel
import numpy as np
from my_utils import get_parameter_number, remove_prefix
from torchvision import transforms
import time
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import os

# from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import argparse

from lightning.fabric import Fabric

fabric = Fabric(accelerator="cuda", precision="16-mixed")
fabric.seed_everything(416)


class SwinWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.output_tokens = True
        self.proj = None

    def forward(self, x):
        # 输入 x 的 shape 应为 [B, 3, 224, 224]
        outputs = self.model(x)
        # 选取最后一层特征，假设输出的 last_hidden_state shape 为 [B, N, C]
        # 若实际返回的是 feature maps，需要将其 reshape 为 [B, H*W, C]
        if hasattr(outputs, "last_hidden_state"):
            tokens = outputs.last_hidden_state  # [B, N, C]
        else:
            # 假设 outputs 是一个列表，取最后一个特征图并 reshape
            feat = outputs[-1]  # [B, C, H, W]
            B, C, H, W = feat.shape
            tokens = feat.view(B, C, H * W).permute(0, 2, 1)
        # 返回一个元组，索引 [1] 为 tokens，与原来 open_clip 保持一致
        return None, tokens

class ActionOnlyDataset(Dataset):
    def __init__(self, full_ds):
        self.ds = full_ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        # 只取 rel_actions，不动其它
        _, _, _, _, action_space = self.ds[idx]
        # 保证是 CPU Tensor
        return action_space['rel_actions']


def train(args):
    print("it is DDP training")
    # setup(rank, args.world_size)
    start_epoch = -1

    clip_vision_encoder_path: str = "ViT-B-32"
    # clip_vision_encoder_pretrained: str = "openai"
    # clip_encoder, _, image_processor = open_clip.create_model_and_transforms(
    #     clip_vision_encoder_path, pretrained=clip_vision_encoder_pretrained
    # )
    clip_encoder, _, image_processor = open_clip.create_model_and_transforms(
        clip_vision_encoder_path, pretrained="./clip_ckpt/ViT-B-32/open_clip_pytorch_model.bin")
    vision_encoder = clip_encoder.visual
    # print(vision_encoder)
    # print(image_processor)
    # image_processor = AutoImageProcessor.from_pretrained("G:\Master_Project\model\swin-tiny-patch4-window7-224")
    # model = SwinModel.from_pretrained("G:\Master_Project\model\swin-tiny-patch4-window7-224")
    # # model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True,
    # #                           pretrained_cfg_overlay=dict(file='G:/Master_Project/model/swinv2-tiny-patch4-window16-256/pytorch_model.bin'))
    # vision_encoder = SwinWrapper(model)
    # image_processor = transforms.Compose([
    #     transforms.Resize(224),
    #     transforms.CenterCrop((224, 224)),
    #     transforms.ToTensor(),
    #     transforms.Normalize(mean=[0.485, 0.456, 0.406],
    #                          std=[0.229, 0.224, 0.225]),
    # ])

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
                    vision_encoder = vision_encoder,
                pred_horizon = pred_horizon,
                obs_horizon = obs_horizon,
                obs_dim = obs_dim,
                action_dim = action_dim,
                have_connector = False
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
                vision_encoder = vision_encoder,
                pred_horizon = pred_horizon,
                obs_horizon = obs_horizon,
                obs_dim = obs_dim,
                action_dim = action_dim,
                have_connector = True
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

    # model = model.to(rank)
    # model = DDP(model, device_ids=[rank], find_unused_parameters=False)
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model = model.to(device)

    # holds a copy of the model weights
    # ema = EMAModel(
    #     parameters=model.parameters(),
    #     power=0.75)

    # Standard ADAM optimizer
    # Note that EMA parametesr are not optimized
    optimizer = torch.optim.AdamW(
        params=model.parameters(),
        lr=2e-5, weight_decay=1e-6)  # 2e-5

    # if False:
    #     optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    #     optimizer.param_groups[0]['lr'] = 2e-6
    # print(checkpoint['optimizer_state_dict'])

    # set dataset and relevant

    if training_mode == "first" or training_mode == "second":
        dataset = CalvinDataset(
            dataset_name=dataset_name,
            image_processor=image_processor,
            obs_horizon=obs_horizon,
            pred_horizon=pred_horizon,
            training_mode=training_mode
        )

    # if training_mode == "pretrain":
    #     dataset = PretrainCalvinDataset(
    #         dataset_path=f"/home/wibot/Data/SC/{dataset_name}",
    #         image_processor=image_processor,
    #         obs_horizon=obs_horizon,
    #         pred_horizon=pred_horizon,
    #     )
    # dataset = torch.utils.data.Subset(dataset, range(100))

    # calvin_sampler = torch.utils.data.distributed.DistributedSampler(dataset)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        # accelerate cpu-gpu transfer
        pin_memory=True,
        # don't kill worker process afte each epoch
        # sampler=calvin_sampler,
        # persistent_workers=True
    )


    # Cosine LR schedule with linear warmup
    lr_scheduler = get_scheduler(
        name='cosine',
        optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=len(dataloader) * num_epochs
    )

    model, optimizer = fabric.setup(model, optimizer, move_to_device=True)
    dataloader = fabric.setup_dataloaders(dataloader)

    # device = torch.device('cuda')
    # _ = model.to(device)
    # _ = ema.to(device)

    # if rank == 0:
    log_tag = datetime.strftime(datetime.now(), '%Y-%m-%d-%H-%M-%S')
    if training_mode == "first" :
        writer = SummaryWriter(log_dir="./log/first-" + log_tag)
    else:
        writer = SummaryWriter(log_dir="./log/second-" + log_tag)

    global_step = 0
    seed_bias = 0
    if training_mode == "second":
        seed_bias = 100

    with tqdm(range(start_epoch+1, num_epochs), desc='Epoch') as tglobal:
        # epoch loop
        for epoch_idx in tglobal:
            epoch_loss = list()
            # dataloader.sampler.set_epoch(epoch_idx + seed_bias)
            # batch loop
            start_time=time.time()
            with tqdm(dataloader, desc='Batch', leave=False) as tepoch:
            
                for nbatch in tepoch:
                	
                    # print(nbatch)
                    # data normalized in dataset
                    # device transfer
                    observe_space, task, language_x, padding_mask, action_space = nbatch
                    rgb_static = observe_space["rgb_static"]  # [b obs_t 3 224 224]
                    rgb_gripper = observe_space["rgb_gripper"]  # [b obs_t 3 224 224]
                    rel_actions = action_space["rel_actions"]  # [b pred_t 7]
                    language_x = language_x  # [b 16 768]

                    # rgb_static = rgb_static.to(device)
                    # rgb_gripper = rgb_gripper.to(device)
                    # rel_actions = rel_actions.to(device)
                    # language_x = language_x.to(device)

                    if training_mode == "second" and dataset_name == "ABC_D":
                        rgb_static, rgb_gripper, rel_actions, language_x = my_mixup(
                            [rgb_static, rgb_gripper, rel_actions, language_x])

                    noise_pred, noise = model(rgb_static, rgb_gripper, rel_actions, language_x)

                    # L2 loss
                    loss = nn.functional.mse_loss(noise_pred, noise)  # / non_padding_ratio

                    # optimize
                    # loss.backward()
                    fabric.backward(loss)

                    # for name, param in model.named_parameters():
                    #     if param.grad is None:
                    #         print(name)
                    # print("###################################")

                    optimizer.step()
                    optimizer.zero_grad()
                    # step lr scheduler every batch
                    # this is different from standard pytorch behavior
                    lr_scheduler.step()

                    # update Exponential Moving Average of the model weights
                    # ema.step(nets.parameters())

                    # logging
                    loss_cpu = loss.item()
                    epoch_loss.append(loss_cpu)
                    tepoch.set_postfix(loss=loss_cpu)

                    # if rank == 0:
                    # writer.add_scalar(tag="batch_loss_step", scalar_value=loss_cpu, global_step=global_step)

                    # global_step += 1
            writer.add_scalar(tag="epoch_loss", scalar_value=sum(epoch_loss)/len(epoch_loss), global_step=epoch_idx)

                # writer.add_scalar(tag="stat_loss_step", scalar_value=task_state_loss_v, global_step=global_step)
            tglobal.set_postfix(loss=np.mean(epoch_loss))
            # if rank == 0:
            fabric.save(f"./ckpt/model-{epoch_idx}-{training_mode}-{dataset_name}.pt",
                {'model_state_dict': model.state_dict(),
                       'optimizer_statedict': optimizer.state_dict(),
                       'epoch': epoch_idx})
            print("saving complete!")

    # dist.destroy_process_group()

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='configurating the extraction specifications')
    parser.add_argument('--world_size', type=int, default=1,
                        help="the number of GPUs in DDP training, assuming there are two GPUs")
    parser.add_argument('--training_mode', type=str, default="second",
                        help="the training stage string, only support 'first' and 'second'")
    parser.add_argument('--dataset_name', type=str, default="ABC_D")
    # parser.add_argument('--checkpoint', type=str, default="./ckpt/model-9-first-ABC_D.pt",
    #                     help="the checkpoint path for second stage training")
    parser.add_argument('--checkpoint', type=str, default=None,
                        help="the checkpoint path for second stage training")
    parser.add_argument("--continue_ckpt",type=str, default=None)
    parser.add_argument("--batch_size",type=int, default=16)
    parser.add_argument("--num_workers",type=int, default=6)
    args = parser.parse_args()
    # torch.multiprocessing.spawn(train, args=(args,), nprocs=args.world_size, join=True)
    train(args=args)
