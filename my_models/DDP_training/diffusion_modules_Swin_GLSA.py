# ============================================================
# Conditional Swin-UNet-1D for Diffusion with GLSA only at Bottleneck
# API-compatible:
#   forward(sample, timestep, global_cond=None) -> (B, T, input_dim)
# ============================================================
import math
from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------
# Utility and conditioning
# ---------------------------
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor):
        # x: (B,)
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return emb


class DropPath(nn.Module):
    # Stochastic Depth per sample (when applied in main path of residual blocks).
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # broadcastable mask
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  # binarize
        return x.div(keep_prob) * random_tensor


class MLP1D(nn.Module):
    def __init__(self, dim: int, hidden_dim: Optional[int] = None, drop: float = 0.0):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# ---------------------------
# Window attention (1D)
# ---------------------------
def window_partition_1d(x: torch.Tensor, window_size: int):
    """
    x: (B, L, C)
    Return:
      windows: (B * num_windows, window_size, C)
      L_padded: int
      pad_len: int
      num_windows_per_sample: int
    """
    B, L, C = x.shape
    pad_len = (window_size - (L % window_size)) % window_size
    if pad_len > 0:
        x = F.pad(x, (0, 0, 0, pad_len))  # pad on length dimension
    L_padded = x.shape[1]
    num_windows = L_padded // window_size
    windows = x.view(B, num_windows, window_size, C).reshape(B * num_windows, window_size, C)
    return windows, L_padded, pad_len, num_windows


def window_reverse_1d(windows: torch.Tensor, B: int, L_padded: int, C: int, window_size: int):
    """
    windows: (B * num_windows, window_size, C)
    Return:
      x: (B, L_padded, C)
    """
    num_windows = L_padded // window_size
    x = windows.view(B, num_windows, window_size, C).reshape(B, L_padded, C)
    return x


def compute_shift_attn_mask_1d(
    B: int,
    L_padded: int,
    window_size: int,
    shift_size: int,
    device: torch.device,
    dtype: torch.dtype,
):
    """
    Build attention mask for shifted windows. Mask shape: (B * num_windows, 1, window_size, window_size)
    """
    if shift_size == 0:
        return None
    assert L_padded % window_size == 0
    ids = torch.arange(L_padded, device=device) // window_size  # (L_padded,)
    ids = torch.roll(ids, shifts=-shift_size, dims=0)
    ids_windows = ids.view(L_padded // window_size, window_size)  # (num_windows, win)
    attn_mask = ids_windows.unsqueeze(2) - ids_windows.unsqueeze(1)  # (num_windows, win, win)
    attn_mask = (attn_mask != 0).to(dtype=dtype) * (-100.0)
    attn_mask = attn_mask.repeat(B, 1, 1)  # (B*num_windows, win, win)
    attn_mask = attn_mask.unsqueeze(1)     # (B*num_windows, 1, win, win)
    return attn_mask


class WindowAttention1D(nn.Module):
    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # relative position bias for 1D: (2*W-1, H)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1, num_heads))
        )
        coords = torch.arange(window_size)
        relative_coords = coords[:, None] - coords[None, :]  # (win, win)
        relative_coords = relative_coords + window_size - 1
        self.register_buffer("relative_position_index", relative_coords, persistent=False)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        """
        x: (B*num_windows, window_size, dim)
        attn_mask: (B*num_windows, 1, window_size, window_size) or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x)  # (B_, N, 3C)
        qkv = qkv.reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B_, heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B_, heads, N, N)

        # relative position bias
        rel_index = self.relative_position_index  # (N, N)
        relative_position_bias = self.relative_position_bias_table[rel_index.reshape(-1)].reshape(
            N, N, self.num_heads
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1)  # (heads, N, N)
        attn = attn + relative_position_bias.unsqueeze(0)

        if attn_mask is not None:
            attn = attn + attn_mask

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v)  # (B_, heads, N, head_dim)
        x = x.transpose(1, 2).reshape(B_, N, C)  # (B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# ---------------------------
# Swin block and layers (1D) - Original Local Block
# ---------------------------
class ConditionalSwinTransformerBlock1D(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        cond_dim: int = 0,
    ):
        super().__init__()
        assert 0 <= shift_size < window_size, "shift_size must be in [0, window_size)"

        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention1D(
            dim=dim,
            window_size=window_size,
            num_heads=num_heads,
            qkv_bias=True,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP1D(dim=dim, hidden_dim=int(dim * mlp_ratio), drop=drop)

        # Conditional FiLM-style modulation (AdaLN-like): produce scale/shift for both pre-attn and pre-mlp norms
        # Output channels: 4 * dim -> [s1, b1, s2, b2]
        self.has_cond = cond_dim is not None and cond_dim > 0
        if self.has_cond:
            self.cond_proj = nn.Sequential(
                nn.Mish(),
                nn.Linear(cond_dim, 4 * dim)
            )

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None):
        """
        x: (B, L, C)
        cond: (B, cond_dim) or None
        """
        B, L, C = x.shape
        window_size = self.window_size
        shift_size = self.shift_size

        # Pre-attention norm with conditioning
        x_norm = self.norm1(x)
        if self.has_cond and cond is not None:
            sc = self.cond_proj(cond).view(B, 4, C)  # (B, 4, C)
            s1, b1, s2, b2 = sc[:, 0], sc[:, 1], sc[:, 2], sc[:, 3]  # each (B, C)
            x_attn_in = x_norm * (1.0 + s1.unsqueeze(1)) + b1.unsqueeze(1)
        else:
            s2 = b2 = None
            x_attn_in = x_norm

        # Pad to multiples of window_size
        pad_len = (window_size - (L % window_size)) % window_size
        if pad_len > 0:
            x_attn_in_pad = F.pad(x_attn_in, (0, 0, 0, pad_len))  # (B, L_padded, C)
        else:
            x_attn_in_pad = x_attn_in
        L_padded = x_attn_in_pad.shape[1]
        assert L_padded % window_size == 0
        # Apply shift by rolling
        if shift_size > 0:
            x_shift = torch.roll(x_attn_in_pad, shifts=-shift_size, dims=1)
        else:
            x_shift = x_attn_in_pad

        # Partition windows
        windows = x_shift.view(B, L_padded // window_size, window_size, C).reshape(
            B * (L_padded // window_size), window_size, C
        )

        # Attention mask for shifted windows
        attn_mask = compute_shift_attn_mask_1d(
            B=B,
            L_padded=L_padded,
            window_size=window_size,
            shift_size=shift_size,
            device=x.device,
            dtype=x.dtype,
        )

        # Window attention
        attn_windows = self.attn(windows, attn_mask)  # (B*num_win, win, C)

        # Merge windows back
        x_merged = window_reverse_1d(attn_windows, B=B, L_padded=L_padded, C=C, window_size=window_size)

        # Reverse shift
        if shift_size > 0:
            x_merged = torch.roll(x_merged, shifts=shift_size, dims=1)

        # Remove padding
        if pad_len > 0:
            x_merged = x_merged[:, :L, :]

        # Residual
        x = x + self.drop_path(x_merged)

        # MLP block with conditioning
        x_norm2 = self.norm2(x)
        if self.has_cond and cond is not None:
            x_mlp_in = x_norm2 * (1.0 + s2.unsqueeze(1)) + b2.unsqueeze(1)
        else:
            x_mlp_in = x_norm2

        x = x + self.drop_path(self.mlp(x_mlp_in))
        return x


class PatchMerging1D(nn.Module):
    """
    Downsample length by 2, increase channels by 2x (like Swin).
    """
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim * 2)
        self.reduction = nn.Linear(dim * 2, dim * 2, bias=False)

    def forward(self, x: torch.Tensor):
        """
        x: (B, L, C)
        return: (B, ceil(L/2), 2*C)
        """
        B, L, C = x.shape
        pad_len = L % 2
        if pad_len > 0:
            x = F.pad(x, (0, 0, 0, pad_len))  # pad 1 on length if odd
            L = x.shape[1]
        x = x.view(B, L // 2, 2, C)  # (B, L/2, 2, C)
        x = x.reshape(B, L // 2, 2 * C)
        x = self.norm(x)
        x = self.reduction(x)  # (B, L/2, 2C)
        return x


class PatchExpand1D(nn.Module):
    """
    Upsample length by 2, reduce channels by 2x (inverse of PatchMerging1D).
    """
    def __init__(self, dim_in: int, dim_out: int):
        """
        dim_in: input channel dim
        dim_out: output channel dim after upsample
        """
        super().__init__()
        self.proj = nn.Linear(dim_in, 2 * dim_out, bias=False)
        self.norm = nn.LayerNorm(2 * dim_out)
        self.dim_out = dim_out

    def forward(self, x: torch.Tensor):
        """
        x: (B, L, C_in)
        return: (B, 2*L, C_out)
        """
        B, L, _ = x.shape
        x = self.proj(x)               # (B, L, 2*C_out)
        x = self.norm(x)
        x = x.view(B, L, 2, self.dim_out).permute(0, 2, 1, 3).reshape(B, 2 * L, self.dim_out)
        return x


# ---------------------------
# Global-Local Spatial Attention (GLSA)
# ---------------------------
class CrossAttention1D(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        # q: (B, Lq, C), k,v: (B, Lk, C)
        B, Lq, C = q.shape
        Lk = k.shape[1]

        q = self.q_proj(q).view(B, Lq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # (B,H,Lq,D)
        k = self.k_proj(k).view(B, Lk, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # (B,H,Lk,D)
        v = self.v_proj(v).view(B, Lk, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # (B,H,Lk,D)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B,H,Lq,Lk)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = attn @ v  # (B,H,Lq,D)
        x = x.permute(0, 2, 1, 3).reshape(B, Lq, C)  # (B,Lq,C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class ConditionalSwinGLSABlock1D(nn.Module):
    """
    与 ConditionalSwinTransformerBlock1D 基本一致，但增加全局-局部双分支注意力并融合。
    """
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        cond_dim: int = 0,
        num_global_tokens: int = 16,   # 全局token数量（自适应池化输出）
        gate_init: float = 0.0,        # 门参数初始化（建议0，使之初始等价于原Swin）
    ):
        super().__init__()
        assert 0 <= shift_size < window_size, "shift_size must be in [0, window_size)"

        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        self.num_global_tokens = num_global_tokens

        # Local branch (window self-attn)
        self.norm1 = nn.LayerNorm(dim)
        self.attn_local = WindowAttention1D(
            dim=dim,
            window_size=window_size,
            num_heads=num_heads,
            qkv_bias=True,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        # Global branch (cross-attn: Q=token序列, K/V=自适应池化得到的全局token)
        self.attn_global = CrossAttention1D(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=True,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        # 门控参数（标量）
        self.global_gate = nn.Parameter(torch.tensor(gate_init, dtype=torch.float32))

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP1D(dim=dim, hidden_dim=int(dim * mlp_ratio), drop=drop)

        # 条件FiLM（与原版相同）
        self.has_cond = cond_dim is not None and cond_dim > 0
        if self.has_cond:
            self.cond_proj = nn.Sequential(
                nn.Mish(),
                nn.Linear(cond_dim, 4 * dim)
            )

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None):
        """
        x: (B, L, C)
        cond: (B, cond_dim) or None
        """
        B, L, C = x.shape
        window_size = self.window_size
        shift_size = self.shift_size

        # Pre-attn norm + 条件调制
        x_norm = self.norm1(x)
        if self.has_cond and cond is not None:
            sc = self.cond_proj(cond).view(B, 4, C)  # (B, 4, C)
            s1, b1, s2, b2 = sc[:, 0], sc[:, 1], sc[:, 2], sc[:, 3]
            x_attn_in = x_norm * (1.0 + s1.unsqueeze(1)) + b1.unsqueeze(1)
        else:
            s2 = b2 = None
            x_attn_in = x_norm

        # ========= Local branch (shifted window self-attn) =========
        pad_len = (window_size - (L % window_size)) % window_size
        if pad_len > 0:
            x_local_pad = F.pad(x_attn_in, (0, 0, 0, pad_len))  # (B, L_padded, C)
        else:
            x_local_pad = x_attn_in
        L_padded = x_local_pad.shape[1]

        if shift_size > 0:
            x_shift = torch.roll(x_local_pad, shifts=-shift_size, dims=1)
        else:
            x_shift = x_local_pad

        num_windows = L_padded // window_size
        windows = x_shift.view(B, num_windows, window_size, C).reshape(
            B * num_windows, window_size, C
        )

        attn_mask = compute_shift_attn_mask_1d(
            B=B,
            L_padded=L_padded,
            window_size=window_size,
            shift_size=shift_size,
            device=x.device,
            dtype=x.dtype,
        )

        attn_windows = self.attn_local(windows, attn_mask)  # (B*num_win, win, C)
        x_local = window_reverse_1d(attn_windows, B=B, L_padded=L_padded, C=C, window_size=window_size)

        if shift_size > 0:
            x_local = torch.roll(x_local, shifts=shift_size, dims=1)

        if pad_len > 0:
            x_local = x_local[:, :L, :]

        # ========= Global branch (cross-attn to pooled global tokens) =========
        if pad_len > 0:
            x_global_pad = F.pad(x_attn_in, (0, 0, 0, pad_len))  # (B, L_padded, C)
        else:
            x_global_pad = x_attn_in

        # 自适应池化到固定数量的全局tokens: (B, G, C)
        G = self.num_global_tokens
        global_tokens = F.adaptive_avg_pool1d(
            x_global_pad.permute(0, 2, 1), output_size=G
        ).permute(0, 2, 1)  # (B, G, C)

        # 跨注意力：Q=序列，K/V=全局tokens
        x_global_pad_out = self.attn_global(q=x_global_pad, k=global_tokens, v=global_tokens)  # (B, L_padded, C)

        # 去除pad
        x_global = x_global_pad_out[:, :L, :] if pad_len > 0 else x_global_pad_out

        # ========= Fuse local + global and residual =========
        x = x + self.drop_path(x_local + self.global_gate * x_global)

        # ========= MLP with conditioning =========
        x_norm2 = self.norm2(x)
        if self.has_cond and cond is not None:
            x_mlp_in = x_norm2 * (1.0 + s2.unsqueeze(1)) + b2.unsqueeze(1)
        else:
            x_mlp_in = x_norm2

        x = x + self.drop_path(self.mlp(x_mlp_in))
        return x


# ---------------------------
# BasicLayer supports custom block class
# ---------------------------
class BasicLayer1D(nn.Module):
    """
    A Swin-Transformer stage consisting of several consecutive blocks with alternating shifts.
    Supports passing a custom block class (e.g., GLSA block).
    """
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float,
        drop: float,
        attn_drop: float,
        drop_path: List[float],
        cond_dim: int,
        block_cls=ConditionalSwinTransformerBlock1D,
        block_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        block_kwargs = block_kwargs or {}
        blocks = []
        for i in range(depth):
            shift_size = 0 if (i % 2 == 0) else window_size // 2
            blocks.append(
                block_cls(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=shift_size,
                    mlp_ratio=mlp_ratio,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    cond_dim=cond_dim,
                    **block_kwargs,
                )
            )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None):
        for blk in self.blocks:
            x = blk(x, cond=cond)
        return x


# ---------------------------
# Conditional Swin-UNet-1D (GLSA only at bottleneck)
# ---------------------------
class ConditionalSwinUnet1D(nn.Module):
    def __init__(
        self,
        input_dim: int,
        global_cond_dim: int,
        diffusion_step_embed_dim: int = 256,
        embed_dim: int = 256,
        depths: List[int] = [2, 2, 2],       # number of blocks per stage (down)
        num_heads: List[int] = [4, 8, 16],   # heads per stage
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path_rate: float = 0.1,
        glsa_num_global_tokens: int = 16,    # 仅用于bottleneck的GLSA全局token数量
        glsa_gate_init: float = 0.0,         # 仅用于bottleneck的GLSA门控初始化
    ):
        """
        input_dim: Dim of actions (C_in).
        global_cond_dim: Dim of global conditioning (e.g., obs_horizon * obs_dim). Will be concatenated with timestep embedding internally.
        diffusion_step_embed_dim: Size of timestep encoding.
        embed_dim: Base embedding dim for the first stage (C0).
        depths: List of depths for each encoder stage, len = num_stages.
        num_heads: List of heads per stage, len = num_stages and bottleneck.
        window_size: Local attention window length along time.
        """
        super().__init__()
        assert len(depths) == len(num_heads), "depths and num_heads must match in length"
        self.num_stages = len(depths)
        self.window_size = window_size

        # Time embedding for diffusion step k
        dsed = diffusion_step_embed_dim
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.Mish(),
            nn.Linear(dsed * 4, dsed),
        )
        # Final conditioning dim = timestep emb + global_cond_dim
        self.cond_dim = dsed + global_cond_dim
        self.global_cond_dim = global_cond_dim

        # Input projection (per time step)
        self.in_proj = nn.Linear(input_dim, embed_dim)

        # Stochastic depth schedule across all blocks
        # encoder + bottleneck + decoder
        dpr = torch.linspace(0, drop_path_rate, steps=sum(depths) + 2 + sum(depths)).tolist()

        # Encoder (local-only blocks)
        self.enc_layers = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        dims = [embed_dim * (2 ** i) for i in range(self.num_stages)]
        dpr_ptr = 0
        for i in range(self.num_stages):
            layer = BasicLayer1D(
                dim=dims[i],
                depth=depths[i],
                num_heads=num_heads[i],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=dpr[dpr_ptr:dpr_ptr + depths[i]],
                cond_dim=self.cond_dim,
                block_cls=ConditionalSwinTransformerBlock1D,  # 只用局部Swin
                block_kwargs={},
            )
            dpr_ptr += depths[i]
            self.enc_layers.append(layer)
            if i < self.num_stages - 1:
                self.downsamples.append(PatchMerging1D(dims[i]))

        # Bottleneck (GLSA blocks)
        bottleneck_dim = dims[-1]
        self.bottleneck = BasicLayer1D(
            dim=bottleneck_dim,
            depth=1,
            num_heads=num_heads[-1],
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=dpr[dpr_ptr:dpr_ptr + 1],
            cond_dim=self.cond_dim,
            block_cls=ConditionalSwinGLSABlock1D,  # 仅在bottleneck启用GLSA
            block_kwargs=dict(num_global_tokens=glsa_num_global_tokens, gate_init=glsa_gate_init),
        )
        dpr_ptr += 1

        # Decoder (local-only blocks)
        self.upsamples = nn.ModuleList()
        self.dec_reductions = nn.ModuleList()
        self.dec_layers = nn.ModuleList()
        for i in reversed(range(self.num_stages - 1)):
            # upsample from dims[i+1] -> dims[i]
            self.upsamples.append(PatchExpand1D(dim_in=dims[i + 1], dim_out=dims[i]))
            # after concat with skip (dims[i] + dims[i]) -> reduce back to dims[i]
            self.dec_reductions.append(nn.Linear(dims[i] * 2, dims[i]))
            # apply local Swin stage at this resolution
            layer = BasicLayer1D(
                dim=dims[i],
                depth=depths[i],
                num_heads=num_heads[i],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=dpr[dpr_ptr:dpr_ptr + depths[i]],
                cond_dim=self.cond_dim,
                block_cls=ConditionalSwinTransformerBlock1D,  # 只用局部Swin
                block_kwargs={},
            )
            dpr_ptr += depths[i]
            self.dec_layers.append(layer)

        # Output projection
        self.out_norm = nn.LayerNorm(embed_dim)
        self.out_proj = nn.Linear(embed_dim, input_dim)

        total = sum(p.numel() for p in self.parameters())
        print(f"ConditionalSwinUnet1D params: {total} ({total / 1e6:.3f}M)")

    def forward(
        self,
        sample: torch.Tensor,                 # (B, T, input_dim)
        timestep: Union[torch.Tensor, float, int],
        global_cond: Optional[torch.Tensor] = None  # (B, global_cond_dim)
    ):
        B, T, C_in = sample.shape

        # Timestep encoding
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif timesteps.ndim == 0:
            timesteps = timesteps[None].to(sample.device)
        timesteps = timesteps.expand(B)
        t_feat = self.diffusion_step_encoder(timesteps)  # (B, dsed)

        # Combine conditioning
        if global_cond is None:
            # 若未提供global_cond，则用零向量占位（确保维度匹配）
            global_cond = torch.zeros(B, self.global_cond_dim, device=sample.device, dtype=sample.dtype)
        cond = torch.cat([t_feat, global_cond], dim=-1)  # (B, cond_dim)

        # Stem
        x = self.in_proj(sample)  # (B, T, embed_dim)

        # Encoder with skip connections
        skips = []
        cur = x
        for i in range(self.num_stages):
            cur = self.enc_layers[i](cur, cond=cond)   # (B, L_i, C_i)
            skips.append(cur)
            if i < self.num_stages - 1:
                cur = self.downsamples[i](cur)         # (B, L_{i+1}, 2*C_i)

        # Bottleneck (GLSA)
        cur = self.bottleneck(cur, cond=cond)          # (B, L_bot, C_bot)

        # Decoder
        up_idx = 0
        for i in reversed(range(self.num_stages - 1)):
            cur = self.upsamples[up_idx](cur)          # (B, L_i, C_i)
            # Align lengths if minor mismatches due to padding (crop or pad to match skip)
            skip = skips[i]
            if cur.shape[1] != skip.shape[1]:
                if cur.shape[1] > skip.shape[1]:
                    cur = cur[:, :skip.shape[1], :]
                else:
                    cur = F.pad(cur, (0, 0, 0, skip.shape[1] - cur.shape[1]))
            cur = torch.cat([cur, skip], dim=-1)       # (B, L_i, 2*C_i)
            cur = self.dec_reductions[up_idx](cur)     # (B, L_i, C_i)
            cur = self.dec_layers[up_idx](cur, cond=cond)
            up_idx += 1

        # Output head (back to input_dim)
        out = self.out_norm(cur)                       # (B, T, embed_dim)
        out = self.out_proj(out)                       # (B, T, input_dim)
        return out
