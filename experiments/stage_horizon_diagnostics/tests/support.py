# 用途：构造使用真实Swin和DDPM的小型CPU实验Agent，避免测试加载CLIP/CUDA。
import numpy as np
import torch
from torch import nn
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from ..agent import GPTAgent
from ..horizon_config import HorizonConfig
from ..horizon_diagnostics import StageHorizonDiagnostics
from ..evaluate import _fresh_model_slot, _load_model_slot
from SwinModel.inference.autohorizon import AutoHorizonSelector
from SwinModel.models.diffusion.diffusion_modules_Swin import ConditionalSwinUnet1D

class TinyFusion(nn.Module):
    def forward(self, rgb, gripper, depth, depth_gripper, language):
        return language + rgb.mean((1, 2, 3, 4)).unsqueeze(-1)

def tiny_agent(mode="fixed", horizon=12, diagnostics=False):
    """Use the real step, DDPM and Swin code without loading CLIP or CUDA."""
    model = GPTAgent.__new__(GPTAgent)
    model.device = torch.device("cpu")
    model.obs_horizon, model.pred_horizon, model.action_horizon = 2, 16, horizon
    model.speed_factor = 1.0
    model.horizon_config = HorizonConfig(mode=mode, diagnostics=diagnostics)
    model.horizon_selector = AutoHorizonSelector(model.horizon_config) if mode == "autohorizon" else None
    model.horizon_probe = StageHorizonDiagnostics(model.horizon_config) if diagnostics else None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        denoiser = ConditionalSwinUnet1D(
            input_dim=7, global_cond_dim=4, diffusion_step_embed_dim=8,
            embed_dim=8, depths=[2, 2, 2], num_heads=[2, 2, 2],
            window_size=8, drop_path_rate=0.1,
        )
    model.actor = nn.ModuleDict({
        "noise_pred_net": denoiser, "modality_fusioner": TinyFusion(),
        "language_connecter": nn.Identity(),
    }).eval()
    model.image_processor = lambda image: torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255
    model.text_feat_cache = {"task": torch.ones(1, 4)}
    model.num_diffusion_iters = 10
    model.noise_scheduler = DDPMScheduler(num_train_timesteps=10, beta_schedule="squaredcos_cap_v2",
                                          clip_sample=True, prediction_type="epsilon")
    for name in ("rgb_statics", "rgb_grippers", "depth_statics", "depth_grippers"):
        setattr(model, name, torch.zeros(1, 2, 3, 4, 4))
    _load_model_slot(model, _fresh_model_slot(model, seed=11))
    return model

def observation(index):
    rgb = np.full((4, 4, 3), index % 255, dtype=np.uint8)
    depth = np.full((4, 4), index % 255, dtype=np.uint8)
    return {"rgb_obs": {"rgb_static": rgb, "rgb_gripper": rgb},
            "depth_obs": {"depth_static": depth, "depth_gripper": depth}}
