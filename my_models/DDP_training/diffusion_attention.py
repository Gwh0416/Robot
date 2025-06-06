import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union

# ---------------------------
# 位置编码：SinusoidalPosEmb
# ---------------------------
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps):
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], device='cpu')
        device = timesteps.device
        half_dim = self.dim // 2
        scales = torch.exp(-math.log(10000) * torch.arange(half_dim, device=device) / (half_dim - 1))
        x = timesteps.float().unsqueeze(-1)           # [B,1]
        emb = x * scales.unsqueeze(0)                 # [B,half_dim]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0,1))
        return emb                                    # [B, dim]

# ----------------------------------
# 基础卷积块：Conv → GroupNorm → Mish
# ----------------------------------
class Conv1dBlock(nn.Module):
    def __init__(self, in_ch, out_ch, ksize, n_groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, ksize, padding=ksize//2),
            nn.GroupNorm(n_groups, out_ch),
            nn.Mish()
        )
    def forward(self, x):
        return self.block(x)

# ------------------
# 随机深度：DropPath
# ------------------
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob
    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1 - self.drop_prob
        mask = x.new_empty((x.size(0),) + (1,)*(x.ndim-1)).bernoulli_(keep)
        mask = mask.div(keep)
        return x * mask

# ---------------------------------
# Cross-Attention（条件融合）
# ---------------------------------
class CrossAttention(nn.Module):
    def __init__(self, embed_dim, cond_dim, num_heads=8):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(cond_dim, embed_dim)
        self.v_proj = nn.Linear(cond_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, context):
        # x: [B,L,embed_dim], context: [B,cond_len,cond_dim] or [B,cond_dim]
        if context is None:
            return x
        if context.dim() == 2:
            context = context.unsqueeze(1)  # [B,1,cond_dim]
        B, L, _ = x.shape
        _, Lc, _ = context.shape

        q = self.q_proj(x)              # [B,L,embed_dim]
        k = self.k_proj(context)        # [B,Lc,embed_dim]
        v = self.v_proj(context)        # [B,Lc,embed_dim]

        def reshape_heads(t):
            return t.view(B, -1, self.num_heads, self.head_dim).transpose(1,2)
        q, k, v = reshape_heads(q), reshape_heads(k), reshape_heads(v)  # [B,heads,*,head_dim]

        scores = (q @ k.transpose(-2,-1)) / math.sqrt(self.head_dim)   # [B,heads,L,Lc]
        attn = torch.softmax(scores, dim=-1)
        out = attn @ v                                                 # [B,heads,L,head_dim]

        out = out.transpose(1,2).reshape(B, L, self.num_heads*self.head_dim)
        return self.out_proj(out)

# ---------------------------------------
# 局部自注意力：LocalSelfAttention
# ---------------------------------------
class LocalSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=8, window_size=8):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.window_size = window_size

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        # x: [B,L,C]
        B, L, C = x.shape
        if self.window_size is None or L <= self.window_size:
            return self._attend(x)
        out = torch.zeros_like(x)
        for start in range(0, L, self.window_size):
            end = min(start + self.window_size, L)
            out[:, start:end, :] = self._attend(x[:, start:end, :])
        return out

    def _attend(self, x):
        B, n, C = x.shape
        q = self.q_proj(x).view(B,n,self.num_heads,self.head_dim).transpose(1,2)
        k = self.k_proj(x).view(B,n,self.num_heads,self.head_dim).transpose(1,2)
        v = self.v_proj(x).view(B,n,self.num_heads,self.head_dim).transpose(1,2)

        scores = (q @ k.transpose(-2,-1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)
        out = attn @ v
        out = out.transpose(1,2).reshape(B, n, C)
        return self.out_proj(out)

# -------------------------------------------------
# 带 Cross-Attn、Local-Attn、DropPath 的残差块
# -------------------------------------------------
class ConditionalResidualBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim, kernel_size=3, n_groups=8, drop_prob=0.1):
        super().__init__()
        self.conv1 = Conv1dBlock(in_ch, out_ch, kernel_size, n_groups)
        self.conv2 = Conv1dBlock(out_ch, out_ch, kernel_size, n_groups)

        heads = 8 if out_ch >= 512 else 4
        self.cross_attn = CrossAttention(out_ch, cond_dim, num_heads=heads)
        self.local_attn = LocalSelfAttention(out_ch, num_heads=heads, window_size=8)
        self.drop_path = DropPath(drop_prob)

        self.residual_conv = (nn.Conv1d(in_ch, out_ch, 1)
                              if in_ch != out_ch else nn.Identity())

    def forward(self, x, cond):
        identity = self.residual_conv(x)   # 对齐通道
        out = self.conv1(x)                # [B,out_ch,L]

        out = out.transpose(1,2)           # -> [B,L,out_ch]
        out = self.cross_attn(out, cond)   # Cross-Attn
        out = out.transpose(1,2)           # -> [B,out_ch,L]

        out = self.conv2(out)              # [B,out_ch,L]

        out = out.transpose(1,2)           # -> [B,L,out_ch]
        out = self.local_attn(out)         # Local-Attn
        out = out.transpose(1,2)           # -> [B,out_ch,L]

        out = self.drop_path(out)          # DropPath
        return out + identity

# --------------------------
# 下采样 / 上采样 模块
# --------------------------
class Downsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, stride=2, padding=1)
    def forward(self, x):
        return self.conv(x)

class Upsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # dim 对应上一级 conv2 的输出通道数
        self.conv = nn.ConvTranspose1d(dim, dim, 4, stride=2, padding=1)
    def forward(self, x):
        return self.conv(x)

# -----------------------------------
# 完整：Enhanced ConditionalUnet1D
# -----------------------------------
class ConditionalUnet1D(nn.Module):
    def __init__(
        self,
        input_dim,
        global_cond_dim,
        diffusion_step_embed_dim=256,
        down_dims=[256, 512, 1024],
        kernel_size=5,
        n_groups=8,
        drop_prob=0.1
    ):
        super().__init__()
        # 1) 时序嵌入
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_step_embed_dim),
            nn.Linear(diffusion_step_embed_dim, diffusion_step_embed_dim*4),
            nn.Mish(),
            nn.Linear(diffusion_step_embed_dim*4, diffusion_step_embed_dim)
        )
        cond_dim = diffusion_step_embed_dim + global_cond_dim

        # 2) 下采样(编码) 分支
        all_dims = [input_dim] + down_dims
        self.down_modules = nn.ModuleList()
        for in_ch, out_ch in zip(all_dims[:-1], all_dims[1:]):
            r1 = ConditionalResidualBlock1D(in_ch, out_ch, cond_dim, kernel_size, n_groups, drop_prob)
            r2 = ConditionalResidualBlock1D(out_ch, out_ch, cond_dim, kernel_size, n_groups, drop_prob)
            down = Downsample1d(out_ch)
            self.down_modules.append(nn.ModuleList([r1, r2, down]))

        # 3) 瓶颈
        bottleneck_ch = down_dims[-1]
        self.mid_modules = nn.ModuleList([
            ConditionalResidualBlock1D(bottleneck_ch, bottleneck_ch, cond_dim, kernel_size, n_groups, drop_prob),
            ConditionalResidualBlock1D(bottleneck_ch, bottleneck_ch, cond_dim, kernel_size, n_groups, drop_prob),
        ])

        # 4) 上采样(解码) 分支
        in_out = list(zip(all_dims[:-1], all_dims[1:]))  # e.g. [(7,256),(256,512),(512,1024)]
        self.up_modules = nn.ModuleList()
        for dim_in, dim_out in reversed(in_out[1:]):    # reversed([(256,512),(512,1024)])
            # concat 后通道 = dim_out*2 → conv1 输出 dim_in
            r1 = ConditionalResidualBlock1D(dim_out*2, dim_in,  cond_dim, kernel_size, n_groups, drop_prob)
            r2 = ConditionalResidualBlock1D(dim_in,    dim_in,  cond_dim, kernel_size, n_groups, drop_prob)
            up = Upsample1d(dim_in)  # 接受 dim_in 通道输入，输出同样 dim_in
            self.up_modules.append(nn.ModuleList([r1, r2, up]))

        # 5) 最后一层投影回 input_dim
        start_ch = down_dims[0]
        self.final_conv = nn.Sequential(
            Conv1dBlock(start_ch, start_ch, kernel_size, n_groups),
            nn.Conv1d(start_ch, input_dim, 1)
        )

    def forward(
        self,
        sample: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        global_cond=None
    ):
        # sample: [B, T, input_dim] → [B, input_dim, T]
        B, T, C = sample.shape
        x = sample.moveaxis(-1, -2)

        # 1) 时间嵌入
        t_emb = self.diffusion_step_encoder(timestep)
        cond_vec = torch.cat([t_emb, global_cond], dim=-1) if global_cond is not None else t_emb

        # 2) Encoder
        skip_feats = []
        for r1, r2, down in self.down_modules:
            x = r1(x, cond_vec)
            x = r2(x, cond_vec)
            skip_feats.append(x)
            x = down(x)

        # 3) Bottleneck
        for mid in self.mid_modules:
            x = mid(x, cond_vec)

        # 4) Decoder
        #             first pop → level3 skip, next pop → level2 skip
        for (r1, r2, up), skip in zip(self.up_modules, reversed(skip_feats[1:])):
            # 4.1) 对齐时序长度
            diff = skip.size(-1) - x.size(-1)
            if diff > 0:
                lpad = diff // 2; rpad = diff - lpad
                x = F.pad(x, (lpad, rpad))
            elif diff < 0:
                diff = -diff
                lcrop = diff // 2; rcrop = diff - lcrop
                x = x[..., lcrop : x.size(-1)-rcrop]
            # 4.2) 通道拼接
            x = torch.cat([x, skip], dim=1)
            # 4.3) 两个条件残差块
            x = r1(x, cond_vec)
            x = r2(x, cond_vec)
            # 4.4) 上采样
            x = up(x)

        # 5) 最后投影
        x = self.final_conv(x)  # [B, start_ch, T']
        return x.moveaxis(-1, -2)  # → [B, T', input_dim]
