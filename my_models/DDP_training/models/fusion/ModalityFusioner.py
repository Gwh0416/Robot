import torch
from diffusers import DDPMScheduler
from torch import nn

from my_models.DDP_training.models.diffusion.diffusion_modules import ConditionalUnet1D
from my_models.DDP_training.models.common.positional_encoding import PositionalEncoding
from einops import rearrange
from my_models.DDP_training.models.common.src.helpers import PerceiverResampler
from my_models.DDP_training.models.diffusion.DiT import ConditionalDiT1D
from my_models.DDP_training.models.diffusion.diffusion_modules_Swin import ConditionalSwinUnet1D


FUSION_MODES = (
    "direct_concat",
    "rgb_only",
    "cross_attention_four_stream",
    "cross_attention_layer_scale",
    "gated_cross_attention",
)
DEFAULT_FUSION_MODE = "gated_cross_attention"


def resolve_fusion_mode(fusion_mode=None, checkpoint=None):
    checkpoint_mode = checkpoint.get("fusion_mode") if checkpoint is not None else None
    selected_mode = fusion_mode or checkpoint_mode or DEFAULT_FUSION_MODE
    if selected_mode not in FUSION_MODES:
        raise ValueError(
            f"Unsupported fusion_mode={selected_mode!r}; expected one of {FUSION_MODES}"
        )
    if checkpoint_mode is not None and checkpoint_mode != selected_mode:
        raise ValueError(
            f"fusion_mode mismatch: checkpoint={checkpoint_mode!r}, requested={selected_mode!r}"
        )
    return selected_mode


class ModalityFusioner(nn.Module):
    def __init__(self, vision_encoder, num_history=10, fusion_mode=DEFAULT_FUSION_MODE):
        super().__init__()
        self.fusion_mode = resolve_fusion_mode(fusion_mode)
        self.decoder_dim = 768
        self.num_history = num_history

        if self.fusion_mode == "rgb_only":
            self.vision_encoder = vision_encoder
            self.vision_encoder.output_tokens = True
            self.vision_encoder.proj = None
        else:
            # RGB and depth intentionally share the same CLIP encoder weights.
            self.vision_encoder_rgb = vision_encoder
            self.vision_encoder_rgb.output_tokens = True
            self.vision_encoder_rgb.proj = None
            self.vision_encoder_depth = vision_encoder
            self.vision_encoder_depth.output_tokens = True
            self.vision_encoder_depth.proj = None

        stream_count = 4 if self.fusion_mode in {
            "direct_concat",
            "cross_attention_four_stream",
        } else 2
        self.num_v_token = 196 * stream_count
        self.positional_encoding1 = PositionalEncoding(
            self.decoder_dim, dropout=0, max_len=self.num_v_token
        )

        layer = nn.TransformerDecoderLayer(
            d_model=self.decoder_dim,
            nhead=8,
            batch_first=True,
            dropout=0.1,
        )
        self.modality_fusioner = nn.TransformerDecoder(layer, num_layers=2)
        self.global_1d_pool = nn.AdaptiveMaxPool1d(1)

        if (
            self.fusion_mode.startswith("cross_attention")
            or self.fusion_mode == "gated_cross_attention"
        ):
            self.rgb_static_attention = self._make_attention()
            self.rgb_gripper_attention = self._make_attention()
            self.depth_static_attention = self._make_attention()
            self.depth_gripper_attention = self._make_attention()

        if self.fusion_mode == "cross_attention_four_stream":
            self.layer_norm_vs = nn.LayerNorm(self.decoder_dim)
            self.layer_norm_vg = nn.LayerNorm(self.decoder_dim)
            self.layer_norm_vds = nn.LayerNorm(self.decoder_dim)
            self.layer_norm_vdg = nn.LayerNorm(self.decoder_dim)
        elif self.fusion_mode == "cross_attention_layer_scale":
            self.layer_scale_vs = nn.Parameter(1e-5 * torch.ones(self.decoder_dim))
            self.layer_scale_vg = nn.Parameter(1e-5 * torch.ones(self.decoder_dim))
            self.layer_norm_vs = nn.LayerNorm(self.decoder_dim)
            self.layer_norm_vg = nn.LayerNorm(self.decoder_dim)
        elif self.fusion_mode == "gated_cross_attention":
            # Keep these names and initial values compatible with existing checkpoints.
            self.static_depth_weight_param = nn.Parameter(torch.tensor(0.0))
            self.gripper_depth_weight_param = nn.Parameter(torch.tensor(0.0))
            self.static_attention_weight = nn.Parameter(torch.tensor(0.5))
            self.gripper_attention_weight = nn.Parameter(torch.tensor(0.5))
            self.static_atte_weight_param = nn.Parameter(torch.tensor(0.0))
            self.gripper_atte_weight_param = nn.Parameter(torch.tensor(0.0))
            self.layer_norm = nn.LayerNorm(self.decoder_dim)

    def configure_vision_encoder_trainability(self, trainable_last_n_blocks=1):
        if trainable_last_n_blocks < 0:
            raise ValueError("trainable_last_n_blocks must be non-negative")

        if self.fusion_mode == "rgb_only":
            encoders = [self.vision_encoder]
        else:
            encoders = [self.vision_encoder_rgb, self.vision_encoder_depth]

        unique_encoders = []
        seen_encoder_ids = set()
        for encoder in encoders:
            if id(encoder) not in seen_encoder_ids:
                unique_encoders.append(encoder)
                seen_encoder_ids.add(id(encoder))

        for encoder in unique_encoders:
            encoder.requires_grad_(False)
            if trainable_last_n_blocks == 0:
                continue

            transformer = getattr(encoder, "transformer", None)
            blocks = getattr(transformer, "resblocks", None)
            if blocks is None:
                raise TypeError(
                    "Vision encoder must expose transformer.resblocks "
                    "to selectively unfreeze its final blocks"
                )
            if trainable_last_n_blocks > len(blocks):
                raise ValueError(
                    f"Cannot unfreeze {trainable_last_n_blocks} blocks from "
                    f"an encoder with {len(blocks)} blocks"
                )
            for block in blocks[-trainable_last_n_blocks:]:
                block.requires_grad_(True)

    def _make_attention(self):
        return nn.MultiheadAttention(
            embed_dim=self.decoder_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True,
        )

    def _encode_visual_tokens(
        self,
        rgb_static,
        rgb_gripper,
        depth_static,
        depth_gripper,
    ):
        batch_size, history, _, height, width = rgb_static.shape
        rgb_static = rgb_static.reshape(batch_size * history, 3, height, width)
        rgb_gripper = rgb_gripper.reshape(batch_size * history, 3, height, width)

        if self.fusion_mode == "rgb_only":
            vs = self.vision_encoder(rgb_static)[1]
            vg = self.vision_encoder(rgb_gripper)[1]
            return vs, vg, None, None

        depth_static = depth_static.reshape(batch_size * history, 3, height, width)
        depth_gripper = depth_gripper.reshape(batch_size * history, 3, height, width)
        vs = self.vision_encoder_rgb(rgb_static)[1]
        vg = self.vision_encoder_rgb(rgb_gripper)[1]
        vds = self.vision_encoder_depth(depth_static)[1]
        vdg = self.vision_encoder_depth(depth_gripper)[1]
        return vs, vg, vds, vdg

    def _cross_attention(self, vs, vg, vds, vdg):
        vs_q, _ = self.rgb_static_attention(query=vs, key=vds, value=vds)
        vds_q, _ = self.depth_static_attention(query=vds, key=vs, value=vs)
        vg_q, _ = self.rgb_gripper_attention(query=vg, key=vdg, value=vdg)
        vdg_q, _ = self.depth_gripper_attention(query=vdg, key=vg, value=vg)
        return vs_q, vg_q, vds_q, vdg_q

    def _fuse_visual_tokens(self, vs, vg, vds, vdg):
        if self.fusion_mode == "rgb_only":
            return torch.cat((vs, vg), dim=1)

        if self.fusion_mode == "direct_concat":
            return torch.cat((vs, vg, vds, vdg), dim=1)

        vs_q, vg_q, vds_q, vdg_q = self._cross_attention(vs, vg, vds, vdg)

        if self.fusion_mode == "cross_attention_four_stream":
            vs_q = self.layer_norm_vs(vs + vs_q)
            vg_q = self.layer_norm_vg(vg + vg_q)
            vds_q = self.layer_norm_vds(vds + vds_q)
            vdg_q = self.layer_norm_vdg(vdg + vdg_q)
            return torch.cat((vs_q, vg_q, vds_q, vdg_q), dim=1)

        if self.fusion_mode == "cross_attention_layer_scale":
            vs_fused = vs_q + vds_q
            vg_fused = vg_q + vdg_q
            vs = self.layer_norm_vs(vs + vs_fused * self.layer_scale_vs)
            vg = self.layer_norm_vg(vg + vg_fused * self.layer_scale_vg)
            return torch.cat((vs, vg), dim=1)

        vs_fused = (
            self.static_attention_weight * vs_q
            + (1 - self.static_attention_weight) * vds_q
        )
        vg_fused = (
            self.gripper_attention_weight * vg_q
            + (1 - self.gripper_attention_weight) * vdg_q
        )
        vs = vs + vs_fused * torch.sigmoid(self.static_atte_weight_param)
        vs = self.layer_norm(
            vs + vds * torch.sigmoid(self.static_depth_weight_param)
        )
        vg = vg + vg_fused * torch.sigmoid(self.gripper_atte_weight_param)
        vg = self.layer_norm(
            vg + vdg * torch.sigmoid(self.gripper_depth_weight_param)
        )
        return torch.cat((vs, vg), dim=1)

    def forward(
        self,
        rgb_static,
        rgb_gripper,
        depth_static,
        depth_gripper,
        language_x,
        *args,
        **kwargs,
    ):
        batch_size, history, _, _, _ = rgb_static.shape
        if history != self.num_history:
            raise ValueError(
                f"Expected {self.num_history} history frames, got {history}"
            )

        visual_tokens = self._encode_visual_tokens(
            rgb_static,
            rgb_gripper,
            depth_static,
            depth_gripper,
        )
        visual_tokens = self._fuse_visual_tokens(*visual_tokens)
        visual_tokens = self.positional_encoding1(visual_tokens)

        language_tokens = language_x[:, None, None, :].expand(
            -1, history, 1, -1
        )
        language_tokens = language_tokens.reshape(
            batch_size * history, 1, self.decoder_dim
        )
        fused = self.modality_fusioner(
            tgt=language_tokens,
            memory=visual_tokens,
        )
        fused = rearrange(fused, "bt ln ld -> bt ld ln")
        fused = self.global_1d_pool(fused).squeeze(-1)
        return fused.reshape(batch_size, history * self.decoder_dim)


class LanguageConnecter(nn.Module):
    def __init__(self):
        super(LanguageConnecter, self).__init__()
        self.num_latents = 8
        self.num_l_token = 1  # 现在输入只有 1 token
        self.decoder_dim = 768
        self.language_resampler = PerceiverResampler(
            dim=self.decoder_dim, depth=2, num_latents=self.num_latents
        )

    def forward(self, language_x):
        _, dim = language_x.shape
        assert dim == self.decoder_dim

        # x = language_x.unsqueeze(1).unsqueeze(1).unsqueeze(1)
        #
        # x = self.language_resampler(x)
        #
        # x = x.view(B, self.num_latents, self.decoder_dim)
        return language_x


class DiffusionActionModel(nn.Module):
    def __init__(self,
                 vision_encoder,
                 pred_horizon=16,
                 obs_horizon=2,
                 obs_dim=768,
                 action_dim=7,
                 have_connector=True,
                 diffusion_model="Swin",
                 fusion_mode=DEFAULT_FUSION_MODE):
        super(DiffusionActionModel, self).__init__()
        self.pred_horizon = pred_horizon
        self.obs_horizon = obs_horizon
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.have_connector = have_connector
        self.fusion_mode = resolve_fusion_mode(fusion_mode)

        modules = {}
        modules['modality_fusioner'] = ModalityFusioner(
            vision_encoder=vision_encoder,
            num_history=obs_horizon,
            fusion_mode=self.fusion_mode,
        )
        if have_connector:
            modules['language_connecter'] = LanguageConnecter()

        if diffusion_model == "Swin":
            modules['noise_pred_net'] = ConditionalSwinUnet1D(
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
        elif diffusion_model == "DiT":
            modules['noise_pred_net'] = ConditionalDiT1D(
              input_dim=action_dim,
              global_cond_dim=obs_dim * obs_horizon,
              d_model=768,
              n_layers=12,
              n_heads=12,
              mlp_ratio=4.0,
              max_len=pred_horizon,
              diffusion_step_embed_dim=256,
              dropout=0.1,
              use_cross_attn_cond=True,
              cond_num_tokens=4
            )
        elif diffusion_model == "UNet":
            modules['noise_pred_net'] = ConditionalUnet1D(
              input_dim=action_dim,
              global_cond_dim=obs_dim * obs_horizon
            )
        self.nets = nn.ModuleDict(modules)

        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=10,
            beta_schedule='squaredcos_cap_v2',
            clip_sample=True,
            prediction_type='epsilon'
        )

    def forward(self, rgb_static, rgb_gripper, depth_static, depth_gripper, rel_actions, language_x):
        device = next(self.parameters()).device
        B = rgb_static.size(0)

        if self.have_connector:
            language_x = self.nets['language_connecter'](language_x)
        obs_cond = self.nets['modality_fusioner'](
            rgb_static, rgb_gripper, depth_static, depth_gripper, language_x
        )

        noise = torch.randn_like(rel_actions, device=device)
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (B,), device=device
        ).long()
        noisy_actions = self.noise_scheduler.add_noise(
            rel_actions, noise, timesteps
        )
        noise_pred = self.nets['noise_pred_net'](
            noisy_actions, timesteps, global_cond=obs_cond
        )
        return noise_pred, noise
