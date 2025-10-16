from torch import nn
import math
import torch
import torch.nn.functional as F
from typing import Tuple, Sequence, Dict, Union, Optional, Callable
from einops import rearrange


class VectorQuantizer(nn.Module):
    """
    VQ-VAE的量化层，将连续动作离散化
    """

    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super(VectorQuantizer, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost

        self.embeddings = nn.Embedding(self.num_embeddings, self.embedding_dim)
        self.embeddings.weight.data.uniform_(-1 / self.num_embeddings, 1 / self.num_embeddings)

    def forward(self, inputs):
        # 将输入从B,T,C转换为B*T,C
        flat_input = inputs.reshape(-1, self.embedding_dim)

        # 计算输入与所有嵌入向量之间的距离
        distances = (torch.sum(flat_input ** 2, dim=1, keepdim=True)
                     + torch.sum(self.embeddings.weight ** 2, dim=1)
                     - 2 * torch.matmul(flat_input, self.embeddings.weight.t()))

        # 获取最近邻的编码索引
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self.num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)

        # 量化向量
        quantized = torch.matmul(encodings, self.embeddings.weight).reshape(inputs.shape)

        # 计算损失
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        loss = q_latent_loss + self.commitment_cost * e_latent_loss

        # 保留梯度
        quantized = inputs + (quantized - inputs).detach()

        return quantized, loss, encoding_indices.reshape(inputs.shape[0], inputs.shape[1])

    def get_codebook_entry(self, indices):
        # 根据索引获取量化向量
        indices = indices.reshape(-1)
        quantized = self.embeddings(indices)
        return quantized.reshape(indices.shape[0], 1, -1)


class ActionDiscretizer(nn.Module):
    """
    动作离散化模块，将连续动作转换为离散token
    """

    def __init__(self, action_dim, num_embeddings=512, embedding_dim=64):
        super(ActionDiscretizer, self).__init__()
        self.action_dim = action_dim
        self.embedding_dim = embedding_dim

        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, embedding_dim)
        )

        # 向量量化
        self.vq = VectorQuantizer(num_embeddings, embedding_dim)

        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, actions):
        # 编码
        z = self.encoder(actions)

        # 向量量化
        z_q, vq_loss, indices = self.vq(z)

        # 解码
        reconstructed = self.decoder(z_q)

        return reconstructed, vq_loss, indices

    def encode(self, actions):
        z = self.encoder(actions)
        _, _, indices = self.vq(z)
        return indices

    def decode(self, indices):
        z_q = self.vq.get_codebook_entry(indices)
        return self.decoder(z_q)


class TransformerActionPredictor(nn.Module):
    """
    基于Transformer的离散动作预测器
    """

    def __init__(self,
                 cond_dim,
                 num_embeddings=512,
                 embedding_dim=64,
                 num_layers=6,
                 nhead=8,
                 pred_horizon=16):
        super(TransformerActionPredictor, self).__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.pred_horizon = pred_horizon

        # 条件编码
        self.cond_proj = nn.Linear(cond_dim, embedding_dim)

        # Token嵌入
        self.token_emb = nn.Embedding(num_embeddings, embedding_dim)

        # 位置编码
        self.pos_emb = nn.Parameter(torch.randn(1, pred_horizon, embedding_dim))

        # Transformer解码器
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embedding_dim, nhead=nhead, batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # 预测头
        self.head = nn.Linear(embedding_dim, num_embeddings)

    def forward(self, cond, action_tokens):
        """
        cond: 条件特征 [B, cond_dim]
        action_tokens: 动作token [B, T] (在训练时是真实token，在推理时是起始token或之前预测的token)
        """
        B = cond.shape[0]

        # 条件编码
        cond_emb = self.cond_proj(cond).unsqueeze(1)  # [B, 1, E]

        # Token嵌入
        token_emb = self.token_emb(action_tokens)  # [B, T, E]

        # 添加位置编码
        token_emb = token_emb + self.pos_emb[:, :action_tokens.size(1), :]

        # 因果掩码 - 防止看到未来信息
        tgt_len = action_tokens.size(1)
        mask = torch.triu(torch.ones(tgt_len, tgt_len) * float('-inf'), diagonal=1).to(action_tokens.device)

        # Transformer解码
        output = self.transformer(
            token_emb,
            cond_emb,
            tgt_mask=mask,
            tgt_is_causal=True
        )

        # 预测下一个token
        logits = self.head(output)  # [B, T, num_embeddings]

        return logits