# 用途：实验专用Swin推理Agent，在固定动作执行期间附加stage0/1建议记录。
# 基于原Agent的独立快照；模型网络与权重仍从项目原目录读取。
from sympy.core.random import sample
from torchvision import transforms

from calvin_agent.models.calvin_base_model import CalvinBaseModel
import torch
import numpy as np
import cv2 as cv
from SwinModel.models.common.my_utils import lang_to_embed, remove_prefix
import open_clip
from PIL import Image
from SwinModel.models.fusion.ModalityFusioner import (
    LanguageConnecter,
    ModalityFusioner,
    resolve_fusion_mode,
)
# from ModalityFusioner_EVA import ModalityFusioner, LanguageConnecter
# from ModalityFusioner_split import ModalityFusioner, LanguageConnecter
from SwinModel.models.diffusion.diffusion_modules import ConditionalUnet1D
from SwinModel.models.diffusion.diffusion_modules_Swin import ConditionalSwinUnet1D
from SwinModel.models.diffusion.DiT import ConditionalDiT1D
from torch import nn
import queue
import copy
from contextlib import nullcontext
import logging
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from .horizon_config import resolve_horizon_config, resolve_vision_encoder
from SwinModel.inference.autohorizon import AutoHorizonSelector
from .horizon_diagnostics import StageHorizonDiagnostics

logger = logging.getLogger(__name__)


class GPTAgent(CalvinBaseModel):
    def __init__(self, checkpoint, speed_factor, fusion_mode=None, action_horizon=None,
                 horizon_options=None, vision_encoder=None):
        super().__init__()
        #print("you are using deepyoloB agent")
        self.checkpoint = checkpoint
        self.actor = None
        self.fusion_mode = resolve_fusion_mode(fusion_mode, checkpoint)
        self.horizon_config = resolve_horizon_config(checkpoint, horizon_options)
        self.vision_encoder_name = resolve_vision_encoder(checkpoint, vision_encoder)
        policy_config = checkpoint.get("policy_config", {})
        if policy_config.get("pred_horizon", 16) != 16 or policy_config.get("obs_horizon", 2) != 2:
            raise ValueError("GPTAgent currently supports pred_horizon=16 and obs_horizon=2")
        self.horizon_selector = (AutoHorizonSelector(self.horizon_config)
                                 if self.horizon_config.mode == "autohorizon" else None)
        self.horizon_probe = (StageHorizonDiagnostics(self.horizon_config)
                              if self.horizon_config.diagnostics else None)

        pred_horizon = 16
        obs_horizon = 2
        if action_horizon is None:
            action_horizon = 9
        max_action_horizon = pred_horizon - obs_horizon + 1
        if (isinstance(action_horizon, bool)
                or not isinstance(action_horizon, (int, np.integer))
                or not 1 <= action_horizon <= max_action_horizon):
            raise ValueError(f"action_horizon 必须为 1 到 {max_action_horizon} 的整数")
        obs_dim = 768
        action_dim = 7

        self.obs_horizon = obs_horizon
        self.action_horizon = int(action_horizon)
        self.pred_horizon = pred_horizon
        self.speed_factor = speed_factor
        self.device = torch.device("cuda", 0)
        torch.cuda.set_device(self.device)

        # create network object
        # noise_pred_net = ConditionalUnet1D(
        #     input_dim=action_dim,
        #     global_cond_dim=obs_dim*obs_horizon
        # )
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
        # noise_pred_net = ConditionalDiT1D(
        #     input_dim=action_dim,
        #     global_cond_dim=obs_dim * obs_horizon,
        #     d_model=768,
        #     n_layers=12,
        #     n_heads=12,
        #     mlp_ratio=4.0,
        #     max_len=pred_horizon,
        #     diffusion_step_embed_dim=256,
        #     dropout=0.1,
        #     use_cross_attn_cond=True,
        #     cond_num_tokens=4
        # )

        # create vision encoder
        # clip_vision_encoder_path: str = "ViT-B-16"
        # clip_model, _, image_processor = open_clip.create_model_and_transforms(
        #     clip_vision_encoder_path, pretrained="./SwinModel/clip_ckpt/ViT-B-16/open_clip_pytorch_model.bin"
        # )

        clip_vision_encoder_path = self.vision_encoder_name
        clip_model, _, image_processor = open_clip.create_model_and_transforms(
            clip_vision_encoder_path,
            pretrained=f"./SwinModel/clip_ckpt/{clip_vision_encoder_path}/open_clip_pytorch_model.bin"
        )
        vision_encoder = clip_model.visual
        self.clip_model = clip_model.to(self.device)


        clip_model_l_14, _, _ = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="./SwinModel/clip_ckpt/ViT-L-14/open_clip_pytorch_model.bin"
        )
        self.clip_model_l_14 = clip_model_l_14.to(self.device).eval()
        self.clip_tokenizer = open_clip.get_tokenizer("ViT-L-14")
        self.text_feat_cache = {}


        # clip_vision_encoder_path: str = "ViT-L-14"
        #
        # clip_model, _, image_processor = open_clip.create_model_and_transforms(
        #     clip_vision_encoder_path,
        #     pretrained = "./clip_ckpt/clip-ViT-L-14/0_CLIPModel/pytorch_model.bin"
        # )
        # self.clip_model = clip_model.eval()  # 文本 encoder 不更新
        # # 2) 拿图像预处理器（外面传进来的会覆盖这里）
        # self.image_processor = image_processor
        # # 3) 拿 CLIP 的文本 tokenizer
        # self.clip_tokenizer = open_clip.get_tokenizer(clip_vision_encoder_path)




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
        
        model_state_dict = remove_prefix(checkpoint['model_state_dict'], isEval=True)
        #print(model_state_dict)
        msg = self.actor.load_state_dict(model_state_dict)
        print(msg)
        self.actor = self.actor.eval()
        #torch.cuda.set_device(0)

        self.actor.cuda()
        # print("layer_scale_vs:", self.actor['modality_fusioner'].layer_scale_vs)
        # print("layer_scale_vg:", self.actor['modality_fusioner'].layer_scale_vg)
        total = sum(p.numel() for p in self.actor.parameters())
        print(f"model total params: {total} ({total / 1e6:.3f}M)")

        from fvcore.nn import FlopCountAnalysis

        self.actor.eval()
        device = self.device

        B = 1
        obs_t = self.obs_horizon  # 2
        pred_t = self.pred_horizon  # 16
        C = 768  # obs_dim

        # -------- 1) modality_fusioner FLOPs（一次）--------
        rgb_statics = torch.randn(B, obs_t, 3, 224, 224, device=device)
        rgb_grippers = torch.randn(B, obs_t, 3, 224, 224, device=device)
        depth_statics = torch.randn(B, obs_t, 3, 224, 224, device=device)  # 你这里 depth 用 RGB 3 通道
        depth_grippers = torch.randn(B, obs_t, 3, 224, 224, device=device)

        # language_connecter 输入在你 step() 里是 text_feat（ViT-L-14 encode_text 输出）
        # open_clip 的 encode_text 通常是 [B, embed_dim]，ViT-L-14 embed_dim=768（一般如此）
        text_feat = torch.randn(B, 768, device=device)
        language_x = self.actor["language_connecter"](text_feat)

        with torch.no_grad():
            # 先跑一次拿到 obs_cond（也确保形状正确）
            obs_cond = self.actor["modality_fusioner"](rgb_statics, rgb_grippers, depth_statics, depth_grippers,
                                                       language_x)

            flops_fusion = FlopCountAnalysis(
                self.actor["modality_fusioner"],
                (rgb_statics, rgb_grippers, depth_statics, depth_grippers, language_x),
            ).total()

        print(f"[FLOPs] modality_fusioner: {flops_fusion / 1e9:.3f} GFLOPs (B={B})")

        # -------- 2) noise_pred_net FLOPs（一次扩散步）--------
        naction = torch.randn(B, pred_t, 7, device=device)
        timestep = torch.tensor(0, device=device, dtype=torch.long)  # dummy timestep

        with torch.no_grad():
            flops_noise_net = FlopCountAnalysis(
                self.actor["noise_pred_net"],
                # 你的 ConditionalSwinUnet1D forward 是 noise_pred_net(sample=..., timestep=..., global_cond=...)
                # fvcore 这里用“位置参数”更稳，所以按 forward 真实签名调整；如果它只收 kwargs，会需要 wrapper（见下方备注）
                (naction, timestep, obs_cond),
            ).total()

        print(f"[FLOPs] noise_pred_net (per diffusion step): {flops_noise_net / 1e9:.3f} GFLOPs (B={B})")

        # -------- 3) 整个推理（不含 scheduler.step 的少量开销）--------
        total_infer_flops = flops_fusion + 10 * flops_noise_net
        print(f"[FLOPs] step() approx total: {total_infer_flops / 1e9:.3f} GFLOPs "
              f"(fusion + 10 * noise_net, B={B})")

        # print(torch.sigmoid(self.actor['modality_fusioner'].static_depth_weight_param))
        # print(torch.sigmoid(self.actor['modality_fusioner'].gripper_depth_weight_param))
        # print(self.actor['modality_fusioner'].static_attention_weight)
        # print(self.actor['modality_fusioner'].gripper_attention_weight)
        # print(torch.sigmoid(self.actor['modality_fusioner'].static_atte_weight_param))
        # print(torch.sigmoid(self.actor['modality_fusioner'].gripper_atte_weight_param))
        
        self.history = dict()

        # memory for modalities
        self.rgb_static_queue = queue.Queue()
        self.rgb_gripper_queue = queue.Queue()
        self.depth_static_queue = queue.Queue()
        self.depth_gripper_queue = queue.Queue()
        self.action_output_num = 0
        self.active_horizon = self.action_horizon
        self.last_horizon_decision = None
        self.last_horizon_diagnostics = None
        self.last_step_info = None
        self.chunk_id = -1

        self.val_annotations = None

        self.rgb_statics = torch.zeros(1, self.obs_horizon, 3, 224, 224).to(self.device)
        self.rgb_grippers = torch.zeros(1, self.obs_horizon, 3, 224, 224).to(self.device)
        self.depth_statics = torch.zeros(1, self.obs_horizon, 3, 224, 224).to(self.device)
        self.depth_grippers = torch.zeros(1, self.obs_horizon, 3, 224, 224).to(self.device)
        self.action = None
        # Evaluation assigns a separate generator to each global sequence.
        self.generator = None

        self.num_diffusion_iters = 10
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=self.num_diffusion_iters,
            beta_schedule='squaredcos_cap_v2',
            clip_sample=True,
            prediction_type='epsilon'
        )

    @torch.no_grad()
    def precompute_text_features(self, languages):
        """预编码所有评测语言指令（与逐步动态编码结果完全一致），随后释放 ViT-L-14 显存（约 1.7GB）"""
        for lang in languages:
            if lang in self.text_feat_cache:
                continue
            if self.clip_model_l_14 is None:
                raise ValueError(f"Text encoder released; task was not precomputed: {lang}")
            tokens = self.clip_tokenizer([lang]).to(self.device)
            self.text_feat_cache[lang] = self.clip_model_l_14.encode_text(tokens)
        self.clip_model_l_14 = None
        torch.cuda.empty_cache()

    @torch.no_grad()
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
            #rgb_static_queue = copy.deepcopy(self.rgb_static_queue)
            #rgb_gripper_queue = copy.deepcopy(self.rgb_gripper_queue)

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

            # language_x = self.val_annotations[language]["languages_x"][1].unsqueeze(0).to(self.device)
            # language_x = self.actor['language_connecter'](language_x)
            # —— 动态用 CLIP tokenizer + text encoder（预编码后走缓存）——
            if language in self.text_feat_cache:
                text_feat = self.text_feat_cache[language]
            else:
                tokens = self.clip_tokenizer([language]).to(self.device)
                text_feat = self.clip_model_l_14.encode_text(tokens)
            language_x = self.actor['language_connecter'](text_feat)
            obs_cond = self.actor['modality_fusioner'](
                        self.rgb_statics, self.rgb_grippers, self.depth_statics, self.depth_grippers, language_x
                    )
            naction = torch.randn(
                (1, self.pred_horizon, 7), device=self.device, generator=self.generator
            )

            self.noise_scheduler.set_timesteps(self.num_diffusion_iters)
            attention_reader = self.horizon_selector or self.horizon_probe
            if attention_reader is not None:
                attention_reader.begin_chunk()

            for sampling_step, k in enumerate(self.noise_scheduler.timesteps, 1):
                    # predict noise
                    capture = (attention_reader.capture(
                        self.actor['noise_pred_net'], sampling_step, self.pred_horizon)
                        if attention_reader is not None else nullcontext())
                    with capture:
                        noise_pred = self.actor['noise_pred_net'](
                            sample=naction,
                            timestep=k,
                            global_cond=obs_cond
                        )
                    # noise_pred = self.actor['noise_pred_net'](
                    #     sample = naction,
                    #     timestep = k,
                    #     branch_inputs = obs_cond
                    # )

                    # inverse diffusion step (remove noise)
                    naction = self.noise_scheduler.step(
                        model_output=noise_pred,
                        timestep=k,
                        sample=naction,
                        generator=self.generator,
                    ).prev_sample

            self.action = naction[0]
            self.active_horizon = self.action_horizon
            self.last_horizon_diagnostics = (self.horizon_probe.suggest(self.obs_horizon - 1)
                                             if self.horizon_probe is not None else None)
            decision = {"mode": self.horizon_config.mode, "fallback": False}
            if self.horizon_selector is not None:
                try:
                    self.active_horizon, details = self.horizon_selector.select(self.obs_horizon - 1)
                    decision.update(details)
                except ValueError as exc:
                    decision.update(fallback=True, reason=str(exc))
                    logger.warning("AutoHorizon fallback: chunk=%d, fixed_horizon=%d, reason=%s",
                                   self.chunk_id + 1, self.action_horizon, exc)
            if not 1 <= self.active_horizon <= self.pred_horizon - self.obs_horizon + 1:
                raise ValueError("Selector returned an out-of-range execution horizon")
            self.chunk_id += 1
            decision.update(selected_horizon=self.active_horizon, chunk_id=self.chunk_id)
            self.last_horizon_decision = decision
            # # 生成语言特征
            # tokens = self.clip_tokenizer([language]).to(self.device)
            # text_feat = self.clip_model_l_14.encode_text(tokens)
            # language_x = self.actor['language_connecter'](text_feat)
            #
            # # 从 ModalityFusioner 获取多分支 tokens
            # obs_tokens = self.actor['modality_fusioner'](
            #     self.rgb_statics, self.rgb_grippers, self.depth_statics, self.depth_grippers, language_x
            # )
            #
            # # 调整形状 (B, L, C)
            # B = self.rgb_statics.size(0)
            # branch_inputs = {k: v.view(B, -1, v.size(-1)) for k, v in obs_tokens.items()}
            #
            # # 初始化随机动作
            # naction = torch.randn((1, self.pred_horizon, 7), device=self.device)
            #
            # # diffusion 采样
            # self.noise_scheduler.set_timesteps(self.num_diffusion_iters)
            # for k in self.noise_scheduler.timesteps:
            #     noise_pred = self.actor['noise_pred_net'](
            #         sample=naction,
            #         timestep=k,
            #         branch_inputs=branch_inputs
            #     )
            #     naction = self.noise_scheduler.step(
            #         model_output=noise_pred,
            #         timestep=k,
            #         sample=naction
            #     ).prev_sample
            #
            # self.action = naction[0]
        
        action = self.action[self.action_output_num + self.obs_horizon - 1].clone()
        if action[-1] > 0:
            action[-1] = 1
        else:
            action[-1] = -1
        self.last_step_info = dict(
            chunk_id=self.chunk_id, chunk_step=self.action_output_num,
            prediction_index=self.action_output_num + self.obs_horizon - 1,
            selected_horizon=self.active_horizon, replanned=self.action_output_num == 0,
            decision=self.last_horizon_decision if self.action_output_num == 0 else None,
        )
        if self.action_output_num == 0 and self.last_horizon_diagnostics is not None:
            self.last_step_info["horizon_diagnostics"] = self.last_horizon_diagnostics
        self.action_output_num = (self.action_output_num + 1) % self.active_horizon
        self.rgb_static_queue.get()
        self.rgb_gripper_queue.get()
        self.depth_static_queue.get()
        self.depth_gripper_queue.get()
        #action[0:6] = torch.round(action[0:6] * 20)/20
        action[0:6] *= self.speed_factor

        return action.cpu().numpy()

    def reset(self, seed=None):
        self.action_output_num = 0
        self.action = None
        self.active_horizon = self.action_horizon
        self.last_horizon_decision = None
        self.last_horizon_diagnostics = None
        self.last_step_info = None
        self.chunk_id = -1
        if self.horizon_selector is not None:
            self.horizon_selector.begin_chunk()
        if self.horizon_probe is not None:
            self.horizon_probe.begin_chunk()
        if seed is not None:
            self.generator = torch.Generator(device=self.device).manual_seed(seed)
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
        # And a binary gripper action, -1 for closing and 1 for oppening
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
