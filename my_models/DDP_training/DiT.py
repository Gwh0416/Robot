import math
from typing import Union, Optional
import torch
from torch import nn
from einops import rearrange
from diffusers import DDPMScheduler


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


# ---------------------------
# DiT (Transformer) 噪声预测网络 with AdaLN + 可选 cross-attn
# ---------------------------
class AdaLayerNorm(nn.Module):
    def __init__(self, d_model, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * d_model)
        )

    def forward(self, x, cond):
        # x: [B,T,D], cond: [B,cond_dim]
        scale_shift = self.mlp(cond)  # [B,2D]
        scale, shift = scale_shift.chunk(2, dim=-1)
        x = self.norm(x)
        x = x * (1 + scale[:, None, :]) + shift[:, None, :]
        return x

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, mlp_ratio, dropout, cond_dim, use_cross_attn=False):
        super().__init__()
        self.use_cross_attn = use_cross_attn

        self.ada1 = AdaLayerNorm(d_model, cond_dim)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)

        if use_cross_attn:
            self.ada_ca = AdaLayerNorm(d_model, cond_dim)
            self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.drop_ca = nn.Dropout(dropout)

        self.ada2 = AdaLayerNorm(d_model, cond_dim)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model)
        )
        self.drop2 = nn.Dropout(dropout)

        # DiT-Zero init for MLP last layer
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x, cond, cond_tokens: Optional[torch.Tensor] = None):
        # Self-Attn
        y = self.ada1(x, cond)
        y, _ = self.attn(y, y, y, need_weights=False)
        x = x + self.drop1(y)

        # Cross-Attn (optional): query=x, key/value=cond_tokens
        if self.use_cross_attn and cond_tokens is not None:
            y = self.ada_ca(x, cond)
            y, _ = self.cross_attn(y, cond_tokens, cond_tokens, need_weights=False)
            x = x + self.drop_ca(y)

        # MLP
        y = self.ada2(x, cond)
        y = self.mlp(y)
        x = x + self.drop2(y)
        return x

class ConditionalDiT1D(nn.Module):
    def __init__(
        self,
        input_dim = 7,              # action_dim
        global_cond_dim = 768*2,        # obs_dim * obs_horizon
        d_model=768,
        n_layers=12,
        n_heads=12,
        mlp_ratio=4.0,
        max_len=16,
        diffusion_step_embed_dim=256,
        dropout=0.1,
        use_cross_attn_cond=True,
        cond_num_tokens=4,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.max_len = max_len
        self.use_cross_attn_cond = use_cross_attn_cond
        self.cond_num_tokens = cond_num_tokens

        # 动作 token 化
        self.in_proj = nn.Linear(input_dim, d_model)

        # 学习型位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # 时间步嵌入
        dsed = diffusion_step_embed_dim
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.SiLU(),
            nn.Linear(dsed * 4, dsed),
        )

        # 条件 dim
        self.cond_dim = dsed + global_cond_dim

        # 条件 tokens（可选：用于 cross-attn）
        if self.use_cross_attn_cond:
            self.cond_token_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(self.cond_dim, d_model * cond_num_tokens)
            )

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, mlp_ratio, dropout, cond_dim=self.cond_dim, use_cross_attn=use_cross_attn_cond)
            for _ in range(n_layers)
        ])

        # 末端 AdaLN + 输出头
        self.final_ada = AdaLayerNorm(d_model, cond_dim=self.cond_dim)
        self.out_proj = nn.Linear(d_model, input_dim)

        # DiT-Zero init for output head
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        print("DiT1D number of parameters: {:e}".format(sum(p.numel() for p in self.parameters())))

    def forward(self, sample, timestep, global_cond=None):
        """
        sample: (B, T, input_dim)
        timestep: (B,) or scalar
        global_cond: (B, global_cond_dim)
        """
        B, T, C = sample.shape
        assert C == self.input_dim
        assert T <= self.max_len, "Increase max_len for longer sequences."

        # time embedding
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        timesteps = timesteps.expand(B)

        t_emb = self.time_mlp(timesteps)  # [B, dsed]
        cond_vec = t_emb if global_cond is None else torch.cat([t_emb, global_cond], dim=-1)  # [B, cond_dim]

        # tokenize + pos
        x = self.in_proj(sample)          # [B,T,D]
        x = x + self.pos_embed[:, :T, :]

        # cond tokens for cross-attn
        cond_tokens = None
        if self.use_cross_attn_cond:
            ct = self.cond_token_mlp(cond_vec)             # [B, K*D]
            cond_tokens = ct.view(B, self.cond_num_tokens, self.d_model)  # [B,K,D]

        # transformer stack
        for blk in self.blocks:
            x = blk(x, cond_vec, cond_tokens)

        x = self.final_ada(x, cond_vec)
        out = self.out_proj(x)  # [B,T,input_dim]
        return out