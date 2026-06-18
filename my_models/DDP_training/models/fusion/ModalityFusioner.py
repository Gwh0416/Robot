import torch
from diffusers import DDPMScheduler
from torch import nn

from my_models.DDP_training.models.diffusion.diffusion_modules import ConditionalUnet1D
from my_models.DDP_training.models.common.positional_encoding import PositionalEncoding
from einops import rearrange, repeat
from my_models.DDP_training.models.common.src.helpers import PerceiverResampler
from my_models.DDP_training.models.diffusion.DiT import ConditionalDiT1D
from my_models.DDP_training.models.diffusion.diffusion_modules_Swin import ConditionalSwinUnet1D
# from diffusion_modules_Swin_GLSA import ConditionalSwinUnet1D




# class ModalityFusioner(nn.Module):
#     def __init__(self,
#                  vision_encoder,
#                  num_history=10,
#                  ):
#         super(ModalityFusioner, self).__init__()
#         clip_dim = 768  # CLIP‑ViT‑B/32/16 的 hidden size
#         self.language_x_dim = clip_dim
#         self.vs_x_dim = clip_dim
#         self.vg_x_dim = clip_dim
#         self.num_v_token = 196 * 4  # 每帧 static/gripper 各49 token  ViT-B-16为196
#         self.num_l_token = 1  # 现在只有 1 个全局文本 token
#         self.decoder_dim = clip_dim
#         self.num_history = num_history
#
#         # self.vision_encoder = vision_encoder
#         # self.vision_encoder.output_tokens = True
#         # self.vision_encoder.proj = None
#         self.vision_encoder_rgb = vision_encoder
#         self.vision_encoder_rgb.output_tokens = True
#         self.vision_encoder_rgb.proj = None
#
#         self.vision_encoder_depth = vision_encoder
#         self.vision_encoder_depth.output_tokens = True
#         self.vision_encoder_depth.proj = None
#
#         # 只对视觉 tokens 加位置编码
#         self.positional_encoding1 = PositionalEncoding(
#             self.decoder_dim, dropout=0, max_len=self.num_v_token
#         )
#
#         # decoder 层，把 language token(s) 当 tgt，视觉 tokens 当 memory
#         layer = nn.TransformerDecoderLayer(
#             d_model=self.decoder_dim, nhead=8,
#             batch_first=True, dropout=0.1
#         )
#         self.modality_fusioner = nn.TransformerDecoder(layer, num_layers=2)
#         self.global_1d_pool = nn.AdaptiveMaxPool1d(1)
#
#     def forward(self, rgb_static, rgb_gripper, depth_static, depth_gripper, language_x, *args, **kwargs):
#         """
#         rgb_static: [B, T, 3, 224, 224]
#         rgb_gripper: [B, T, 3, 224, 224]
#         depth_static: [B, T, 3, 224, 224]
#         depth_gripper: [B, T, 3, 224, 224]
#         """
#         B, T, _, H, W = rgb_static.shape
#         assert T == self.num_history
#
#         # flatten 时序维度，用同一个 vision encoder
#         rs = rgb_static.view(B * T, 3, H, W)
#         rg = rgb_gripper.view(B * T, 3, H, W)
#         vs = self.vision_encoder_rgb(rs)[1]
#         vg = self.vision_encoder_rgb(rg)[1]
#
#         ds = depth_static.view(B * T, 3, H, W)
#         dg = depth_gripper.view(B * T, 3, H, W)
#         vds = self.vision_encoder_depth(ds)[1]
#         vdg = self.vision_encoder_depth(dg)[1]
#
#         v_x = torch.cat((vs, vg, vds, vdg), dim=1)
#
#         v_x = self.positional_encoding1(v_x)
#
#         # 处理 language token，添加时序维度后展平
#         # print(language_x.shape)
#         lang = language_x.unsqueeze(1).unsqueeze(2)
#         lang = lang.repeat(1, T, 1, 1)
#         # print(B , T, self.decoder_dim)
#         lang = lang.view(B * T, 1, self.decoder_dim)
#
#         # TransformerDecoder: tgt=lang, memory=v_x
#         x = self.modality_fusioner(tgt=lang, memory=v_x)
#
#         x = rearrange(x, "bt ln ld -> bt ld ln")
#         x = self.global_1d_pool(x).squeeze(-1)
#         x = x.view(B, T * self.decoder_dim)
#         return x


#
#
# class ModalityFusioner(nn.Module):
#     def __init__(self,
#                  vision_encoder,
#                  num_history=10,
#                  ):
#         super(ModalityFusioner, self).__init__()
#         clip_dim = 768  # CLIP‑ViT‑B/32/16 的 hidden size
#         self.language_x_dim = clip_dim
#         self.vs_x_dim = clip_dim
#         self.vg_x_dim = clip_dim
#         self.num_v_token = 196 * 2  # 每帧 static/gripper 各49 token  ViT-B-16为196
#         self.num_l_token = 1  # 现在只有 1 个全局文本 token
#         self.decoder_dim = clip_dim
#         self.num_history = num_history
#
#         self.vision_encoder = vision_encoder
#         self.vision_encoder.output_tokens = True
#         self.vision_encoder.proj = None
#
#         # 只对视觉 tokens 加位置编码
#         self.positional_encoding1 = PositionalEncoding(
#             self.decoder_dim, dropout=0, max_len=self.num_v_token
#         )
#
#         # decoder 层，把 language token(s) 当 tgt，视觉 tokens 当 memory
#         layer = nn.TransformerDecoderLayer(
#             d_model=self.decoder_dim, nhead=8,
#             batch_first=True, dropout=0.1
#         )
#         self.modality_fusioner = nn.TransformerDecoder(layer, num_layers=2)
#
#         # 最后做一下 1D 全局池化
#         self.global_1d_pool = nn.AdaptiveMaxPool1d(1)
#
#     def forward(self, rgb_static, rgb_gripper, depth_static, depth_gripper, language_x, *args, **kwargs):
#         """
#         rgb_static: [B, T, 3, 224, 224]
#         rgb_gripper: [B, T, 3, 224, 224]
#         depth_static: [B, T, 3, 224, 224]
#         depth_gripper: [B, T, 3, 224, 224]
#         """
#         B, T, _, H, W = rgb_static.shape
#         assert T == self.num_history
#
#         # flatten 时序维度，用同一个 vision encoder
#         rs = rgb_static.view(B * T, 3, H, W)
#         rg = rgb_gripper.view(B * T, 3, H, W)
#         vs = self.vision_encoder(rs)[1]
#         vg = self.vision_encoder(rg)[1]
#
#         v_x = torch.cat((vs, vg,), dim=1)
#
#         v_x = self.positional_encoding1(v_x)
#
#         # 处理 language token，添加时序维度后展平
#         # print(language_x.shape)
#         lang = language_x.unsqueeze(1).unsqueeze(2)
#         lang = lang.repeat(1, T, 1, 1)
#         # print(B , T, self.decoder_dim)
#         lang = lang.view(B * T, 1, self.decoder_dim)
#
#         # TransformerDecoder: tgt=lang, memory=v_x
#         x = self.modality_fusioner(tgt=lang, memory=v_x)
#
#         x = rearrange(x, "bt ln ld -> bt ld ln")
#         x = self.global_1d_pool(x).squeeze(-1)
#         x = x.view(B, T * self.decoder_dim)
#         return x






#
# class ModalityFusioner(nn.Module):
#     def __init__(self,
#                  vision_encoder,
#                  num_history=10,
#                  ):
#         super(ModalityFusioner, self).__init__()
#         clip_dim = 768  # CLIP‑ViT‑B/32/16 的 hidden size
#         self.language_x_dim = clip_dim
#         self.vs_x_dim = clip_dim
#         self.vg_x_dim = clip_dim
#         self.num_v_token = 196 * 4  # 每帧 static/gripper 各49 token  ViT-B-16为196
#         self.num_l_token = 1  # 现在只有 1 个全局文本 token
#         self.decoder_dim = clip_dim
#         self.num_history = num_history
#
#         # self.vision_encoder = vision_encoder
#         # self.vision_encoder.output_tokens = True
#         # self.vision_encoder.proj = None
#
#         self.vision_encoder_rgb = vision_encoder
#         self.vision_encoder_rgb.output_tokens = True
#         self.vision_encoder_rgb.proj = None
#
#         self.vision_encoder_depth = vision_encoder
#         self.vision_encoder_depth.output_tokens = True
#         self.vision_encoder_depth.proj = None
#
#         # 只对视觉 tokens 加位置编码
#         self.positional_encoding1 = PositionalEncoding(
#             self.decoder_dim, dropout=0, max_len=self.num_v_token
#         )
#
#         # decoder 层，把 language token(s) 当 tgt，视觉 tokens 当 memory
#         layer = nn.TransformerDecoderLayer(
#             d_model=self.decoder_dim, nhead=8,
#             batch_first=True, dropout=0.1
#         )
#         self.modality_fusioner = nn.TransformerDecoder(layer, num_layers=2)
#
#         # 最后做一下 1D 全局池化
#         self.global_1d_pool = nn.AdaptiveMaxPool1d(1)
#         # self.layer_scale_vs = nn.Parameter(1e-5 * torch.ones(clip_dim))
#         # self.layer_scale_vg = nn.Parameter(1e-5 * torch.ones(clip_dim))
#
#
#         self.rgb_static_attention = nn.MultiheadAttention(
#             embed_dim=clip_dim,
#             num_heads=8,
#             dropout=0.1,
#             batch_first=True
#         )
#
#         self.rgb_gripper_attention = nn.MultiheadAttention(
#             embed_dim=clip_dim,
#             num_heads=8,
#             dropout=0.1,
#             batch_first=True
#         )
#
#         self.depth_static_attention = nn.MultiheadAttention(
#             embed_dim=clip_dim,
#             num_heads=8,
#             dropout=0.1,
#             batch_first=True
#         )
#
#         self.depth_gripper_attention = nn.MultiheadAttention(
#             embed_dim=clip_dim,
#             num_heads=8,
#             dropout=0.1,
#             batch_first=True
#         )
#
#         #
#         # # 融合投影层
#         # self.fusion_proj = nn.Linear(2 * clip_dim, clip_dim)
#         self.layer_norm_vs = nn.LayerNorm(clip_dim)
#         self.layer_norm_vg = nn.LayerNorm(clip_dim)
#         self.layer_norm_vds = nn.LayerNorm(clip_dim)
#         self.layer_norm_vdg = nn.LayerNorm(clip_dim)
#
#
#     def forward(self, rgb_static, rgb_gripper, depth_static, depth_gripper, language_x, *args, **kwargs):
#         """
#         rgb_static: [B, T, 3, 224, 224]
#         rgb_gripper: [B, T, 3, 224, 224]
#         depth_static: [B, T, 3, 224, 224]
#         depth_gripper: [B, T, 3, 224, 224]
#         """
#         B, T, _, H, W = rgb_static.shape
#         assert T == self.num_history
#
#         # flatten 时序维度，用同一个 vision encoder
#         rs = rgb_static.view(B * T, 3, H, W)
#         rg = rgb_gripper.view(B * T, 3, H, W)
#         vs = self.vision_encoder_rgb(rs)[1]
#         vg = self.vision_encoder_rgb(rg)[1]
#
#         ds = depth_static.view(B * T, 3, H, W)
#         dg = depth_gripper.view(B * T, 3, H, W)
#         vds = self.vision_encoder_depth(ds)[1]
#         vdg = self.vision_encoder_depth(dg)[1]
#
#
#         # 交叉注意力，加权add
#         # static
#         vs_q, _ = self.rgb_static_attention(query=vs, key=vds, value=vds)
#
#         vs_q = torch.add(vs_q, vs)
#         vs_q = self.layer_norm_vs(vs_q)
#         vds_q, _ = self.depth_static_attention(query=vds, key=vs, value=vs)
#         # vs_fused = torch.add(vs_q, vds_q)
#         vds_q = torch.add(vds_q, vds)
#         vds_q = self.layer_norm_vds(vds_q)
#
#         # gripper
#         vg_q, _ = self.rgb_gripper_attention(query=vg, key=vdg, value=vdg)
#         vg_q = torch.add(vg_q, vg)
#         vg_q = self.layer_norm_vg(vg_q)
#         vdg_q, _ = self.depth_gripper_attention(query=vdg, key=vg, value=vg)
#         # vg_fused = torch.add(vg_q, vdg_q)
#         vdg_q = torch.add(vdg_q, vdg)
#         vdg_q = self.layer_norm_vdg(vdg_q)
#
#         # vs_add = self.layer_norm_vs(vs + vs_fused * self.layer_scale_vs)
#         # vg_add = self.layer_norm_vg(vg + vg_fused * self.layer_scale_vg)
#         # v_x = torch.cat((vs_add, vg_add), dim=1)
#         v_x = torch.cat((vs_q, vg_q, vds_q, vdg_q), dim=1)
#
#         v_x = self.positional_encoding1(v_x)
#
#         # 处理 language token，添加时序维度后展平
#         # print(language_x.shape)
#         lang = language_x.unsqueeze(1).unsqueeze(2)
#         lang = lang.repeat(1, T, 1, 1)
#         # print(B , T, self.decoder_dim)
#         lang = lang.view(B * T, 1, self.decoder_dim)
#
#         # TransformerDecoder: tgt=lang, memory=v_x
#         x = self.modality_fusioner(tgt=lang, memory=v_x)
#
#         x = rearrange(x, "bt ln ld -> bt ld ln")
#         x = self.global_1d_pool(x).squeeze(-1)
#         x = x.view(B, T * self.decoder_dim)
#         return x







# class ModalityFusioner(nn.Module):
#     def __init__(self,
#                  vision_encoder,
#                  num_history=10,
#                  ):
#         super(ModalityFusioner, self).__init__()
#         clip_dim = 768  # CLIP‑ViT‑B/32/16 的 hidden size
#         self.language_x_dim = clip_dim
#         self.vs_x_dim = clip_dim
#         self.vg_x_dim = clip_dim
#         self.num_v_token = 196 * 2  # 每帧 static/gripper 各49 token  ViT-B-16为196
#         self.num_l_token = 1  # 现在只有 1 个全局文本 token
#         self.decoder_dim = clip_dim
#         self.num_history = num_history
#
#         # self.vision_encoder = vision_encoder
#         # self.vision_encoder.output_tokens = True
#         # self.vision_encoder.proj = None
#
#         self.vision_encoder_rgb = vision_encoder
#         self.vision_encoder_rgb.output_tokens = True
#         self.vision_encoder_rgb.proj = None
#
#         self.vision_encoder_depth = vision_encoder
#         self.vision_encoder_depth.output_tokens = True
#         self.vision_encoder_depth.proj = None
#
#         # 只对视觉 tokens 加位置编码
#         self.positional_encoding1 = PositionalEncoding(
#             self.decoder_dim, dropout=0, max_len=self.num_v_token
#         )
#
#         # decoder 层，把 language token(s) 当 tgt，视觉 tokens 当 memory
#         layer = nn.TransformerDecoderLayer(
#             d_model=self.decoder_dim, nhead=8,
#             batch_first=True, dropout=0.1
#         )
#         self.modality_fusioner = nn.TransformerDecoder(layer, num_layers=2)
#
#         # 最后做一下 1D 全局池化
#         self.global_1d_pool = nn.AdaptiveMaxPool1d(1)
#         self.layer_scale_vs = nn.Parameter(1e-5 * torch.ones(clip_dim))
#         self.layer_scale_vg = nn.Parameter(1e-5 * torch.ones(clip_dim))
#
#
#         self.rgb_static_attention = nn.MultiheadAttention(
#             embed_dim=clip_dim,
#             num_heads=8,
#             dropout=0.1,
#             batch_first=True
#         )
#
#         self.rgb_gripper_attention = nn.MultiheadAttention(
#             embed_dim=clip_dim,
#             num_heads=8,
#             dropout=0.1,
#             batch_first=True
#         )
#
#         self.depth_static_attention = nn.MultiheadAttention(
#             embed_dim=clip_dim,
#             num_heads=8,
#             dropout=0.1,
#             batch_first=True
#         )
#
#         self.depth_gripper_attention = nn.MultiheadAttention(
#             embed_dim=clip_dim,
#             num_heads=8,
#             dropout=0.1,
#             batch_first=True
#         )
#
#         #
#         # # 融合投影层
#         # self.fusion_proj = nn.Linear(2 * clip_dim, clip_dim)
#         self.layer_norm_vs = nn.LayerNorm(clip_dim)
#         self.layer_norm_vg = nn.LayerNorm(clip_dim)
#
#
#     def forward(self, rgb_static, rgb_gripper, depth_static, depth_gripper, language_x, *args, **kwargs):
#         """
#         rgb_static: [B, T, 3, 224, 224]
#         rgb_gripper: [B, T, 3, 224, 224]
#         depth_static: [B, T, 3, 224, 224]
#         depth_gripper: [B, T, 3, 224, 224]
#         """
#         B, T, _, H, W = rgb_static.shape
#         assert T == self.num_history
#
#         # flatten 时序维度，用同一个 vision encoder
#         rs = rgb_static.view(B * T, 3, H, W)
#         rg = rgb_gripper.view(B * T, 3, H, W)
#         vs = self.vision_encoder_rgb(rs)[1]
#         vg = self.vision_encoder_rgb(rg)[1]
#
#         ds = depth_static.view(B * T, 3, H, W)
#         dg = depth_gripper.view(B * T, 3, H, W)
#         vds = self.vision_encoder_depth(ds)[1]
#         vdg = self.vision_encoder_depth(dg)[1]
#
#
#         # 交叉注意力，加权add
#         # static
#         vs_q, _ = self.rgb_static_attention(query=vs, key=vds, value=vds)
#         vds_q, _ = self.depth_static_attention(query=vds, key=vs, value=vs)
#         vs_fused = torch.add(vs_q, vds_q)
#
#         # gripper
#         vg_q, _ = self.rgb_gripper_attention(query=vg, key=vdg, value=vdg)
#         vdg_q, _ = self.depth_gripper_attention(query=vdg, key=vg, value=vg)
#         vg_fused = torch.add(vg_q, vdg_q)
#
#         vs_add = self.layer_norm_vs(vs + vs_fused * self.layer_scale_vs)
#         vg_add = self.layer_norm_vg(vg + vg_fused * self.layer_scale_vg)
#         v_x = torch.cat((vs_add, vg_add), dim=1)
#
#         v_x = self.positional_encoding1(v_x)
#
#         # 处理 language token，添加时序维度后展平
#         # print(language_x.shape)
#         lang = language_x.unsqueeze(1).unsqueeze(2)
#         lang = lang.repeat(1, T, 1, 1)
#         # print(B , T, self.decoder_dim)
#         lang = lang.view(B * T, 1, self.decoder_dim)
#
#         # TransformerDecoder: tgt=lang, memory=v_x
#         x = self.modality_fusioner(tgt=lang, memory=v_x)
#
#         x = rearrange(x, "bt ln ld -> bt ld ln")
#         x = self.global_1d_pool(x).squeeze(-1)
#         x = x.view(B, T * self.decoder_dim)
#         return x




class ModalityFusioner(nn.Module):
    def __init__(self,
                 vision_encoder,
                 num_history=10,
                 ):
        super(ModalityFusioner, self).__init__()
        clip_dim = 768  # CLIP‑ViT‑B/32/16 的 hidden size
        self.language_x_dim = clip_dim
        self.vs_x_dim = clip_dim
        self.vg_x_dim = clip_dim
        self.num_v_token = 196 * 2  # 每帧 static/gripper 各49 token  ViT-B-16为196
        self.num_l_token = 1  # 现在只有 1 个全局文本 token
        self.decoder_dim = clip_dim
        self.num_history = num_history

        # self.vision_encoder = vision_encoder
        # self.vision_encoder.output_tokens = True
        # self.vision_encoder.proj = None

        self.vision_encoder_rgb = vision_encoder
        self.vision_encoder_rgb.output_tokens = True
        self.vision_encoder_rgb.proj = None

        self.vision_encoder_depth = vision_encoder
        self.vision_encoder_depth.output_tokens = True
        self.vision_encoder_depth.proj = None

        # 只对视觉 tokens 加位置编码
        self.positional_encoding1 = PositionalEncoding(
            self.decoder_dim, dropout=0, max_len=self.num_v_token
        )

        # decoder 层，把 language token(s) 当 tgt，视觉 tokens 当 memory
        layer = nn.TransformerDecoderLayer(
            d_model=self.decoder_dim, nhead=8,
            batch_first=True, dropout=0.1
        )
        self.modality_fusioner = nn.TransformerDecoder(layer, num_layers=2)

        # 最后做一下 1D 全局池化
        self.global_1d_pool = nn.AdaptiveMaxPool1d(1)

        self.static_depth_weight_param = nn.Parameter(torch.tensor(0.0, dtype=torch.float32), requires_grad=True)

        self.gripper_depth_weight_param = nn.Parameter(torch.tensor(0.0, dtype=torch.float32), requires_grad=True)

        self.static_attention_weight = nn.Parameter(torch.tensor(0.5, dtype=torch.float32), requires_grad=True)

        self.gripper_attention_weight = nn.Parameter(torch.tensor(0.5, dtype=torch.float32), requires_grad=True)

        self.static_atte_weight_param = nn.Parameter(torch.tensor(0.0, dtype=torch.float32), requires_grad=True)

        self.gripper_atte_weight_param = nn.Parameter(torch.tensor(0.0, dtype=torch.float32), requires_grad=True)

        self.rgb_static_attention = nn.MultiheadAttention(
            embed_dim=clip_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )

        self.rgb_gripper_attention = nn.MultiheadAttention(
            embed_dim=clip_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )

        self.depth_static_attention = nn.MultiheadAttention(
            embed_dim=clip_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )

        self.depth_gripper_attention = nn.MultiheadAttention(
            embed_dim=clip_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )

        #
        # # 融合投影层
        # self.fusion_proj = nn.Linear(2 * clip_dim, clip_dim)
        self.layer_norm = nn.LayerNorm(clip_dim)

    def forward(self, rgb_static, rgb_gripper, depth_static, depth_gripper, language_x, *args, **kwargs):
        """
        rgb_static: [B, T, 3, 224, 224]
        rgb_gripper: [B, T, 3, 224, 224]
        depth_static: [B, T, 3, 224, 224]
        depth_gripper: [B, T, 3, 224, 224]
        """
        B, T, _, H, W = rgb_static.shape
        assert T == self.num_history

        # flatten 时序维度，用同一个 vision encoder
        rs = rgb_static.view(B * T, 3, H, W)
        rg = rgb_gripper.view(B * T, 3, H, W)
        vs = self.vision_encoder_rgb(rs)[1]
        vg = self.vision_encoder_rgb(rg)[1]

        ds = depth_static.view(B * T, 3, H, W)
        dg = depth_gripper.view(B * T, 3, H, W)
        vds = self.vision_encoder_depth(ds)[1]
        vdg = self.vision_encoder_depth(dg)[1]

        # add depth 可学习权重
        # depth_weight = torch.sigmoid(self.depth_weight_param)
        #
        # vs = torch.add(vs,vds*depth_weight )
        # vg = torch.add(vg,vdg*depth_weight )
        #
        # v_x = torch.cat((vs, vg,), dim=1)

        # 交叉注意力，加权add
        # static
        vs_q, _ = self.rgb_static_attention(query=vs, key=vds, value=vds)
        vds_q, _ = self.depth_static_attention(query=vds, key=vs, value=vs)
        vs_fused = torch.add(self.static_attention_weight * vs_q, (1 - self.static_attention_weight) * vds_q)

        # gripper
        vg_q, _ = self.rgb_gripper_attention(query=vg, key=vdg, value=vdg)
        vdg_q, _ = self.depth_gripper_attention(query=vdg, key=vg, value=vg)
        vg_fused = torch.add(self.gripper_attention_weight * vg_q, (1 - self.gripper_attention_weight) * vdg_q)

        vs_add = torch.add(vs, vs_fused * torch.sigmoid(self.static_atte_weight_param))
        vs_add = torch.add(vs_add, vds * torch.sigmoid(self.static_depth_weight_param))
        vs_add = self.layer_norm(vs_add)
        vg_add = torch.add(vg, vg_fused * torch.sigmoid(self.gripper_atte_weight_param))
        vg_add = torch.add(vg_add, vdg * torch.sigmoid(self.gripper_depth_weight_param))
        vg_add = self.layer_norm(vg_add)
        v_x = torch.cat((vs_add, vg_add), dim=1)

        v_x = self.positional_encoding1(v_x)

        # 处理 language token，添加时序维度后展平
        # print(language_x.shape)
        lang = language_x.unsqueeze(1).unsqueeze(2)
        lang = lang.repeat(1, T, 1, 1)
        # print(B , T, self.decoder_dim)
        lang = lang.view(B * T, 1, self.decoder_dim)

        # TransformerDecoder: tgt=lang, memory=v_x
        x = self.modality_fusioner(tgt=lang, memory=v_x)

        x = rearrange(x, "bt ln ld -> bt ld ln")
        x = self.global_1d_pool(x).squeeze(-1)
        x = x.view(B, T * self.decoder_dim)
        return x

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
        B, dim = language_x.shape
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
                 diffusion_model = "Swin"):
        super(DiffusionActionModel, self).__init__()
        self.pred_horizon = pred_horizon
        self.obs_horizon = obs_horizon
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.have_connector = have_connector

        modules = {}
        modules['modality_fusioner'] = ModalityFusioner(
            vision_encoder=vision_encoder,
            num_history=obs_horizon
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
