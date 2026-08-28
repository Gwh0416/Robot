# 模态融合

## 单一模态

```python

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
        self.num_v_token = 49 * 2  # 每帧 static/gripper 各49 token  ViT-B-16为196
        self.num_l_token = 1  # 现在只有 1 个全局文本 token
        self.decoder_dim = clip_dim
        self.num_history = num_history

        self.vision_encoder = vision_encoder
        self.vision_encoder.output_tokens = True
        self.vision_encoder.proj = None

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
        vs = self.vision_encoder(rs)[1]
        vg = self.vision_encoder(rg)[1]

        v_x = torch.cat((vs, vg,), dim=1)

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
```

## depth cat

```python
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
        self.num_v_token = 49 * 4  # 每帧 static/gripper 各49 token  ViT-B-16为196
        self.num_l_token = 1  # 现在只有 1 个全局文本 token
        self.decoder_dim = clip_dim
        self.num_history = num_history

        self.vision_encoder = vision_encoder
        self.vision_encoder.output_tokens = True
        self.vision_encoder.proj = None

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
        vs = self.vision_encoder(rs)[1]
        vg = self.vision_encoder(rg)[1]

        ds = depth_static.view(B * T, 3, H, W)
        dg = depth_gripper.view(B * T, 3, H, W)
        vds = self.vision_encoder(ds)[1]
        vdg = self.vision_encoder(dg)[1]

        v_x = torch.cat((vs, vg, vds, vdg), dim=1)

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

```

## depth add

```python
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
        self.num_v_token = 49 * 2  # 每帧 static/gripper 各49 token  ViT-B-16为196
        self.num_l_token = 1  # 现在只有 1 个全局文本 token
        self.decoder_dim = clip_dim
        self.num_history = num_history

        self.vision_encoder = vision_encoder
        self.vision_encoder.output_tokens = True
        self.vision_encoder.proj = None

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
        vs = self.vision_encoder(rs)[1]
        vg = self.vision_encoder(rg)[1]

        ds = depth_static.view(B * T, 3, H, W)
        dg = depth_gripper.view(B * T, 3, H, W)
        vds = self.vision_encoder(ds)[1]
        vdg = self.vision_encoder(dg)[1]

        # add depth 可学习权重
        depth_weight = torch.sigmoid(self.depth_weight_param)

        vs = torch.add(vs,vds*depth_weight )
        vg = torch.add(vg,vdg*depth_weight )

        v_x = torch.cat((vs, vg,), dim=1)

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

```

## 交叉注意力融合

```python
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
        self.num_v_token = 49 * 2  # 每帧 static/gripper 各49 token  ViT-B-16为196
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

```

# 动作头

## 原：Unet1D diffusion

```python
from torch import nn
import math
import torch
from typing import Tuple, Sequence, Dict, Union, Optional, Callable

class Downsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)

class Upsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.ConvTranspose1d(dim, dim, 4, 2, 1)

    def forward(self, x):
        return self.conv(x)

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class Conv1dBlock(nn.Module):
    '''
        Conv1d --> GroupNorm --> Mish
    '''

    def __init__(self, inp_channels, out_channels, kernel_size, n_groups=8):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv1d(inp_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x):
        return self.block(x)

class ConditionalResidualBlock1D(nn.Module):
    def __init__(self,
            in_channels,
            out_channels,
            cond_dim,
            kernel_size=3,
            n_groups=8):
        super().__init__()

        self.blocks = nn.ModuleList([
            Conv1dBlock(in_channels, out_channels, kernel_size, n_groups=n_groups),
            Conv1dBlock(out_channels, out_channels, kernel_size, n_groups=n_groups),
        ])

        # FiLM modulation https://arxiv.org/abs/1709.07871
        # predicts per-channel scale and bias
        cond_channels = out_channels * 2
        self.out_channels = out_channels
        self.cond_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, cond_channels),
            nn.Unflatten(-1, (-1, 1))
        )

        # make sure dimensions compatible
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) \
            if in_channels != out_channels else nn.Identity()

    def forward(self, x, cond):
        '''
            x : [ batch_size x in_channels x horizon ]
            cond : [ batch_size x cond_dim]

            returns:
            out : [ batch_size x out_channels x horizon ]
        '''
        out = self.blocks[0](x)
        embed = self.cond_encoder(cond)

        embed = embed.reshape(
            embed.shape[0], 2, self.out_channels, 1)
        scale = embed[:,0,...]
        bias = embed[:,1,...]
        out = scale * out + bias

        out = self.blocks[1](out)
        out = out + self.residual_conv(x)
        return out

class ConditionalUnet1D(nn.Module):
    def __init__(self,
        input_dim,
        global_cond_dim,
        diffusion_step_embed_dim=256,
        down_dims=[256,512,1024],
        kernel_size=5,
        n_groups=8
        ):
        """
        input_dim: Dim of actions.
        global_cond_dim: Dim of global conditioning applied with FiLM
          in addition to diffusion step embedding. This is usually obs_horizon * obs_dim
        diffusion_step_embed_dim: Size of positional encoding for diffusion iteration k
        down_dims: Channel size for each UNet level.
          The length of this array determines numebr of levels.
        kernel_size: Conv kernel size
        n_groups: Number of groups for GroupNorm
        """

        super().__init__()
        all_dims = [input_dim] + list(down_dims)
        start_dim = down_dims[0]

        dsed = diffusion_step_embed_dim
        diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.Mish(),
            nn.Linear(dsed * 4, dsed),
        )
        cond_dim = dsed + global_cond_dim

        in_out = list(zip(all_dims[:-1], all_dims[1:]))
        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList([
            ConditionalResidualBlock1D(
                mid_dim, mid_dim, cond_dim=cond_dim,
                kernel_size=kernel_size, n_groups=n_groups
            ),
            ConditionalResidualBlock1D(
                mid_dim, mid_dim, cond_dim=cond_dim,
                kernel_size=kernel_size, n_groups=n_groups
            ),
        ])

        down_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (len(in_out) - 1)
            down_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(
                    dim_in, dim_out, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups),
                ConditionalResidualBlock1D(
                    dim_out, dim_out, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups),
                Downsample1d(dim_out) if not is_last else nn.Identity()
            ]))

        up_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (len(in_out) - 1)
            up_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(
                    dim_out*2, dim_in, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups),
                ConditionalResidualBlock1D(
                    dim_in, dim_in, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups),
                Upsample1d(dim_in) if not is_last else nn.Identity()
            ]))

        final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size=kernel_size),
            nn.Conv1d(start_dim, input_dim, 1),
        )

        self.diffusion_step_encoder = diffusion_step_encoder
        self.up_modules = up_modules
        self.down_modules = down_modules
        self.final_conv = final_conv

        print("number of parameters: {:e}".format(
            sum(p.numel() for p in self.parameters()))
        )

    def forward(self,
            sample: torch.Tensor,
            timestep: Union[torch.Tensor, float, int],
            global_cond=None):
        """
        x: (B,T,input_dim)
        timestep: (B,) or int, diffusion step
        global_cond: (B,global_cond_dim)
        output: (B,T,input_dim)
        """
        # (B,T,C)
        sample = sample.moveaxis(-1,-2)
        # (B,C,T)

        # 1. time
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps.expand(sample.shape[0])

        global_feature = self.diffusion_step_encoder(timesteps)

        if global_cond is not None:
            global_feature = torch.cat([
                global_feature, global_cond
            ], axis=-1)

        x = sample
        h = []
        for idx, (resnet, resnet2, downsample) in enumerate(self.down_modules):
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            h.append(x)
            x = downsample(x)

        for mid_module in self.mid_modules:
            x = mid_module(x, global_feature)

        for idx, (resnet, resnet2, upsample) in enumerate(self.up_modules):
            x = torch.cat((x, h.pop()), dim=1)
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            x = upsample(x)

        x = self.final_conv(x)

        # (B,C,T)
        x = x.moveaxis(-1,-2)
        # (B,T,C)
        return x
```

## DiT

```

#
# # ---------------------------
# # EMA 工具
# # ---------------------------
# import copy
# class EMAHelper:
#     def __init__(self, model: nn.Module, decay: float = 0.999, device: torch.device = None):
#         self.decay = decay
#         # 直接深拷贝模型，保留全部参数、buffers、hooks
#         self.shadow = copy.deepcopy(model)
#         for p in self.shadow.parameters():
#             p.requires_grad_(False)
#         if device is not None:
#             self.shadow.to(device)
#         self.shadow.eval()
#
#     @torch.no_grad()
#     def update(self, model: nn.Module):
#         # 参数做 EMA
#         for p, sp in zip(model.parameters(), self.shadow.parameters()):
#             if sp.dtype != p.dtype:
#                 sp.data = sp.data.to(dtype=p.dtype)
#             sp.data.mul_(self.decay).add_(p.data, alpha=1.0 - self.decay)
#         # 同步 buffers（如 pos_embed 等）
#         for b, sb in zip(model.buffers(), self.shadow.buffers()):
#             if sb.dtype != b.dtype:
#                 sb.data = sb.data.to(dtype=b.dtype)
#             sb.data.copy_(b.data)
#
#
# # ---------------------------
# # DiffusionActionModel：增加三项可切换功能
# # - use_v_prediction: 切换 v-pred 训练目标
# # - use_ema & ema_in_eval: 评估/采样时使用 EMA 权重
# # - use_cross_attn_cond / cond_num_tokens: 仅对 DiT 生效
# # ---------------------------
# class DiffusionActionModel(nn.Module):
#     def __init__(self,
#                  vision_encoder,
#                  pred_horizon=16,
#                  obs_horizon=2,
#                  obs_dim=768,
#                  action_dim=7,
#                  have_connector=True,
#                  # 新增开关
#                  use_v_prediction=False,
#                  scheduler_num_train_timesteps=100,
#                  use_ema=False,
#                  ema_decay=0.999,
#                  ema_in_eval=False,
#                  # DiT 专用
#                  dit_d_model=768,
#                  dit_n_layers=12,
#                  dit_n_heads=12,
#                  dit_mlp_ratio=4.0,
#                  dit_dropout=0.1,
#                  dit_use_cross_attn_cond=True,
#                  dit_cond_num_tokens=4,
#                  ):
#         super(DiffusionActionModel, self).__init__()
#         self.pred_horizon = pred_horizon
#         self.obs_horizon = obs_horizon
#         self.obs_dim = obs_dim
#         self.action_dim = action_dim
#         self.have_connector = have_connector
#
#         # Feature toggles
#         self.use_v_prediction = use_v_prediction
#         self.use_ema = use_ema
#         self.ema_in_eval = ema_in_eval
#
#         modules = {}
#         modules['modality_fusioner'] = ModalityFusioner(
#             vision_encoder=vision_encoder,
#             num_history=obs_horizon
#         )
#         if have_connector:
#             modules['language_connecter'] = LanguageConnecter()
#
#
#         modules['noise_pred_net'] = ConditionalDiT1D(
#             input_dim=action_dim,
#             global_cond_dim=obs_dim * obs_horizon,
#             d_model=dit_d_model,
#             n_layers=dit_n_layers,
#             n_heads=dit_n_heads,
#             mlp_ratio=dit_mlp_ratio,
#             max_len=pred_horizon,
#             diffusion_step_embed_dim=256,
#             dropout=dit_dropout,
#             use_cross_attn_cond=dit_use_cross_attn_cond,
#             cond_num_tokens=dit_cond_num_tokens
#         )
#
#         self.nets = nn.ModuleDict(modules)
#
#         # Scheduler with selectable prediction type
#         pred_type = 'v_prediction' if self.use_v_prediction else 'epsilon'
#         self.noise_scheduler = DDPMScheduler(
#             num_train_timesteps=scheduler_num_train_timesteps,
#             beta_schedule='squaredcos_cap_v2',
#             clip_sample=True,
#             prediction_type=pred_type
#         )
#
#         # EMA helper (仅对噪声预测网络做 EMA)
#         if self.use_ema:
#             self.ema = EMAHelper(self.nets['noise_pred_net'], decay=ema_decay)
#
#     @torch.no_grad()
#     def update_ema(self):
#         if self.use_ema:
#             self.ema.update(self.nets['noise_pred_net'])
#
#     def _get_noise_target(self, rel_actions, noise, timesteps):
#         """
#         返回训练监督目标：
#         - epsilon 模式：target = noise
#         - v_prediction 模式：target = sqrt(alpha_t)*noise - sqrt(1-alpha_t)*x0
#         """
#         if not self.use_v_prediction:
#             return noise
#
#         device = rel_actions.device
#         alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(device)  # [num_train_timesteps]
#         a_t = alphas_cumprod[timesteps]  # [B]
#         sqrt_at = torch.sqrt(a_t).view(-1, 1, 1)
#         sqrt_om_at = torch.sqrt(1.0 - a_t).view(-1, 1, 1)
#         v_target = sqrt_at * noise - sqrt_om_at * rel_actions
#         return v_target
#
#     def forward(self, rgb_static, rgb_gripper, depth_static, depth_gripper, rel_actions, language_x):
#         """
#         rel_actions: clean target actions (B, T, action_dim)
#         返回：noise_pred, target
#         """
#         device = next(self.parameters()).device
#         B = rgb_static.size(0)
#
#         if self.have_connector:
#             language_x = self.nets['language_connecter'](language_x)
#         obs_cond = self.nets['modality_fusioner'](
#             rgb_static, rgb_gripper, depth_static, depth_gripper, language_x
#         )  # [B, obs_horizon*obs_dim]
#
#         # sample noise and timesteps
#         noise = torch.randn_like(rel_actions, device=device)
#         timesteps = torch.randint(
#             0, self.noise_scheduler.config.num_train_timesteps,
#             (B,), device=device
#         ).long()
#         noisy_actions = self.noise_scheduler.add_noise(
#             rel_actions, noise, timesteps
#         )
#
#         # 选择是否在评估时使用 EMA 网络
#         net = self.nets['noise_pred_net']
#         if self.use_ema and self.ema_in_eval and not self.training:
#             net = self.ema.shadow
#
#         noise_pred = net(
#             noisy_actions, timesteps, global_cond=obs_cond
#         )
#
#         target = self._get_noise_target(rel_actions, noise, timesteps)
#         return noise_pred, target
```

