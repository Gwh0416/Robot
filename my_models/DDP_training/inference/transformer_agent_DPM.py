import sys

from sympy.core.random import sample
from torchvision import transforms
from transformers import SwinModel

sys.path.append("./my_models/DDP_training")
from calvin_agent.models.calvin_base_model import CalvinBaseModel
import torch
import numpy as np
import cv2 as cv
from my_models.DDP_training.models.common.my_utils import lang_to_embed, remove_prefix
import open_clip
from PIL import Image
from my_models.DDP_training.models.fusion.ModalityFusioner import (
    LanguageConnecter,
    ModalityFusioner,
    resolve_fusion_mode,
)
from my_models.DDP_training.models.diffusion.diffusion_modules_Swin import ConditionalSwinUnet1D
from my_models.DDP_training.models.diffusion.DiT import ConditionalDiT1D
from torch import nn
import queue
import copy
from diffusers import DPMSolverMultistepScheduler  # 使用 DPM-Solver 多步调度器


class GPTAgent(CalvinBaseModel):
    def __init__(self, checkpoint, speed_factor, fusion_mode=None):
        super().__init__()
        self.checkpoint = checkpoint
        self.actor = None
        self.fusion_mode = resolve_fusion_mode(fusion_mode, checkpoint)

        pred_horizon = 16
        obs_horizon = 2
        action_horizon = 9
        obs_dim = 768
        action_dim = 7

        self.obs_horizon = obs_horizon
        self.action_horizon = action_horizon
        self.pred_horizon = pred_horizon
        self.speed_factor = speed_factor
        self.device = torch.device("cuda", 0)
        torch.cuda.set_device(self.device)

        noise_pred_net = ConditionalSwinUnet1D(
            input_dim=action_dim,
            global_cond_dim=obs_dim * obs_horizon,
            diffusion_step_embed_dim=256,
            embed_dim=256,            # base channel dim
            depths=[2, 2, 2],         # encoder depths (stages)
            num_heads=[4, 8, 16],     # heads per stage
            window_size=8,
            mlp_ratio=4.0,
            drop=0.0,
            attn_drop=0.0,
            drop_path_rate=0.1,
        )

        # 创建视觉编码器（CLIP ViT-B/32）
        clip_vision_encoder_path: str = "ViT-B-32"
        clip_model, _, image_processor = open_clip.create_model_and_transforms(
            clip_vision_encoder_path, pretrained="./my_models/DDP_training/clip_ckpt/ViT-B-32/open_clip_pytorch_model.bin"
        )
        vision_encoder = clip_model.visual
        self.clip_model = clip_model.to(self.device)

        # 文本编码器（CLIP ViT-L/14）
        clip_model_l_14, _, _ = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="./my_models/DDP_training/clip_ckpt/ViT-L-14/open_clip_pytorch_model.bin"
        )
        self.clip_model_l_14 = clip_model_l_14.to(self.device)
        self.clip_tokenizer = open_clip.get_tokenizer("ViT-L-14")

        self.image_processor = image_processor
        modality_fusioner = ModalityFusioner(
            vision_encoder=vision_encoder,
            num_history=obs_horizon,
            fusion_mode=self.fusion_mode,
        )

        self.actor = nn.ModuleDict({
            'modality_fusioner': modality_fusioner,
            'noise_pred_net': noise_pred_net,
            'language_connecter': LanguageConnecter()
        })

        # 加载权重
        model_state_dict = remove_prefix(checkpoint['model_state_dict'], isEval=True)
        msg = self.actor.load_state_dict(model_state_dict)
        print(msg)
        self.actor = self.actor.eval()
        self.actor.cuda()

        self.history = dict()

        # memory for modalities
        self.rgb_static_queue = queue.Queue()
        self.rgb_gripper_queue = queue.Queue()
        self.depth_static_queue = queue.Queue()
        self.depth_gripper_queue = queue.Queue()
        self.action_output_num = 0

        self.val_annotations = None

        self.rgb_statics = torch.zeros(1, self.obs_horizon, 3, 224, 224).to(self.device)
        self.rgb_grippers = torch.zeros(1, self.obs_horizon, 3, 224, 224).to(self.device)
        self.depth_statics = torch.zeros(1, self.obs_horizon, 3, 224, 224).to(self.device)
        self.depth_grippers = torch.zeros(1, self.obs_horizon, 3, 224, 224).to(self.device)
        self.action = None

        # 使用 DPM-Solver，多步快速采样（建议配合训练时的 v_prediction 和 cosine schedule）
        self.num_inference_steps = 20  # 推理步数（10～20）
        self.prediction_type = 'v_prediction'  # 若你的模型是 epsilon 训练，请改为 'epsilon'
        self.noise_scheduler = DPMSolverMultistepScheduler(
            num_train_timesteps=1000,            # 需与训练一致
            beta_schedule='squaredcos_cap_v2',   # cosine schedule
            prediction_type=self.prediction_type,
            algorithm_type='dpmsolver++'         # 常用设置
        )

    def step(self, obs, language):
        rgb_static = self.image_processor(Image.fromarray(obs["rgb_obs"]['rgb_static'])).to(self.device)
        rgb_gripper = self.image_processor(Image.fromarray(obs["rgb_obs"]['rgb_gripper'])).to(self.device)
        depth_static = self.image_processor(Image.fromarray(obs["depth_obs"]['depth_static']).convert("RGB")).to(self.device)
        depth_gripper = self.image_processor(Image.fromarray(obs["depth_obs"]['depth_gripper']).convert("RGB")).to(self.device)

        while self.rgb_static_queue.qsize() < self.obs_horizon:
            self.rgb_static_queue.put(rgb_static)
            self.rgb_gripper_queue.put(rgb_gripper)
            self.depth_static_queue.put(depth_static)
            self.depth_gripper_queue.put(depth_gripper)

        if self.action_output_num == 0:
            for i in range(self.obs_horizon):
                temp = self.rgb_static_queue.get()
                self.rgb_statics[0][i] = temp
                self.rgb_static_queue.put(temp)

                temp = self.rgb_gripper_queue.get()
                self.rgb_grippers[0][i] = temp
                self.rgb_gripper_queue.put(temp)

                temp = self.depth_static_queue.get()
                self.depth_statics[0][i] = temp
                self.depth_static_queue.put(temp)

                temp = self.depth_gripper_queue.get()
                self.depth_grippers[0][i] = temp
                self.depth_gripper_queue.put(temp)

            # 生成语言特征
            tokens = self.clip_tokenizer([language]).to(self.device)
            text_feat = self.clip_model_l_14.encode_text(tokens)
            language_x = self.actor['language_connecter'](text_feat)

            # 融合视觉+语言条件
            obs_cond = self.actor['modality_fusioner'](
                self.rgb_statics, self.rgb_grippers, self.depth_statics, self.depth_grippers, language_x
            )

            # 初始化随机动作
            naction = torch.randn((1, self.pred_horizon, 7), device=self.device)

            # 设置推理步数（DPM-Solver）
            self.noise_scheduler.set_timesteps(self.num_inference_steps)

            # 逐步去噪
            for t in self.noise_scheduler.timesteps:
                # 按调度器缩放模型输入
                model_in = self.noise_scheduler.scale_model_input(naction, t)

                # 网络预测（若训练用 v_prediction，这里输出 v；若 epsilon，这里输出噪声）
                noise_pred = self.actor['noise_pred_net'](
                    sample=model_in,
                    timestep=t,
                    global_cond=obs_cond
                )

                # 单步更新
                naction = self.noise_scheduler.step(
                    model_output=noise_pred,
                    timestep=t,
                    sample=naction
                ).prev_sample

            self.action = naction[0]

        action = self.action[self.action_output_num + self.obs_horizon - 1]
        if action[-1] > 0:
            action[-1] = 1
        else:
            action[-1] = -1
        self.action_output_num = (self.action_output_num + 1) % self.action_horizon
        self.rgb_static_queue.get()
        self.rgb_gripper_queue.get()
        self.depth_static_queue.get()
        self.depth_gripper_queue.get()
        action[0:6] *= self.speed_factor

        return action.cpu().numpy()

    def reset(self):
        self.action_output_num = 0
        self.rgb_static_queue.queue.clear()
        self.rgb_gripper_queue.queue.clear()
        self.depth_static_queue.queue.clear()
        self.depth_gripper_queue.queue.clear()


class AgentDebug:
    def __init__(self, actor=None, tokenizer=None):
        pass

    def step(self, obs, language):
        rgb = torch.FloatTensor(obs["rgb_obs"]['rgb_static'])
        action_displacement = np.random.uniform(low=-1, high=1, size=6)
        action_gripper = np.random.choice([-1, 1], size=1)
        action = np.concatenate((action_displacement, action_gripper), axis=-1)
        return action

    def reset(self):
        pass


class ActorDebug:
    def __init__(self):
        pass


class TokenizerDebug:
    def __init__(self):
        pass
