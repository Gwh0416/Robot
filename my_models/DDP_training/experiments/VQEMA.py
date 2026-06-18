import torch
from torch import nn
import torch.nn.functional as F

class VectorQuantizerEMA(nn.Module):
    """
    修正版：embedding 存为 registered buffer（shape: [embedding_dim, num_embeddings])
    EMA 更新在 torch.no_grad() 中并就地更新 buffer（避免反复分配新 Tensor）
    """
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25, decay=0.99, eps=1e-5):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.eps = eps

        # embedding shape: (embedding_dim, num_embeddings)
        embed = torch.randn(self.embedding_dim, self.num_embeddings) * 0.01
        self.register_buffer("embedding", embed)  # buffer, 不作为参数
        self.register_buffer("ema_cluster_size", torch.zeros(self.num_embeddings))
        self.register_buffer("ema_w", embed.clone())

    def forward(self, x):
        """
        x: (B, T, C) 这里要求 C == embedding_dim
        returns: quantized (B, T, C), vq_loss scalar tensor, indices (B, T)
        """
        B, T, C = x.shape
        assert C == self.embedding_dim, f"Input channels {C} != embedding_dim {self.embedding_dim}"

        flat_x = x.contiguous().view(-1, C)  # (N, C) where N = B*T
        device = flat_x.device

        # Ensure embedding on same device
        emb = self.embedding.to(device)  # (C, M)

        # compute dist in memory-efficient form:
        # dist = ||x||^2 - 2 x^T e + ||e||^2
        # flat_x.pow(2).sum(1, keepdim=True): (N,1)
        # emb.pow(2).sum(0, keepdim=True): (1,M)
        x_norm2 = flat_x.pow(2).sum(1, keepdim=True)  # (N,1)
        e_norm2 = emb.pow(2).sum(0, keepdim=True)     # (1,M)
        # flat_x @ emb : (N, M)
        # Note: ensure types and devices match
        prod = torch.matmul(flat_x, emb)  # (N, M)
        dist = x_norm2 - 2 * prod + e_norm2  # (N, M)

        # nearest embedding indices
        indices = torch.argmin(dist, dim=1)  # (N,)

        # gather embeddings -> quantized vectors (N, C)
        # emb has shape (C, M); we need (N, C)
        quantized_flat = emb[:, indices].T  # (N, C)
        quantized = quantized_flat.view(B, T, C)

        # commitment loss (detach embedding for this loss)
        vq_loss = self.commitment_cost * F.mse_loss(quantized.detach(), x)

        # straight-through estimator
        quantized_st = x + (quantized - x).detach()

        if self.training:
            # EMA update must not track autograd
            with torch.no_grad():
                # one_hot (N, M)
                one_hot = F.one_hot(indices, num_classes=self.num_embeddings).type(flat_x.dtype).to(device)
                cluster_size = one_hot.sum(0)  # (M,)
                # update ema_cluster_size & ema_w in-place
                self.ema_cluster_size.mul_(self.decay).add_(cluster_size, alpha=1 - self.decay)
                # embed_sum: (C, M) = flat_x.T @ one_hot
                embed_sum = torch.matmul(flat_x.T, one_hot)
                self.ema_w.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)

                # Laplace smoothing of cluster size
                n = self.ema_cluster_size.sum()
                # avoid division by zero
                cluster_size_smooth = (self.ema_cluster_size + self.eps) / (n + self.num_embeddings * self.eps) * n

                # new_emb = self.ema_w / cluster_size_smooth.unsqueeze(0)
                new_emb = self.ema_w / cluster_size_smooth.unsqueeze(0)  # (C, M)

                # in-place copy into registered buffer to avoid reallocating attribute
                # ensure same device as buffer
                new_emb = new_emb.to(self.embedding.device)
                self.embedding.data.copy_(new_emb)

        return quantized_st, vq_loss, indices.view(B, T)

    def decode(self, indices):
        """
        indices: (B, T) long
        return: (B, T, embedding_dim)
        """
        device = self.embedding.device
        emb = self.embedding.to(device)
        flat = emb[:, indices.view(-1)].T  # (B*T, C)
        return flat.view(indices.size(0), indices.size(1), self.embedding_dim)


class MaskBitActionHeadEMA(nn.Module):
    def __init__(
        self,
        input_dim,
        global_cond_dim,
        pred_horizon=16,
        codebook_size=512,
        codebook_dim=64,
        model_dim=512,
        num_layers=6,
        num_heads=8,
        dropout=0.1
    ):
        super().__init__()
        self.pred_horizon = pred_horizon
        self.input_dim = input_dim

        # map action (7-d) -> codebook_dim
        self.input_proj = nn.Linear(input_dim, codebook_dim)
        self.output_to_action = nn.Linear(codebook_dim, input_dim)

        # VQ-EMA
        self.vq = VectorQuantizerEMA(codebook_size, codebook_dim)

        # condition projection
        self.cond_proj = nn.Linear(global_cond_dim, model_dim)

        # token embedding (codebook_size + 1 for [MASK])
        self.token_emb = nn.Embedding(codebook_size + 1, model_dim)
        self.mask_token_id = codebook_size

        # transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # output logits for codebook (not including [MASK])
        self.output_proj = nn.Linear(model_dim, codebook_size)

    def forward(self, sample, global_cond=None, mask_ratio=0.3):
        """
        sample: (B, T, input_dim) continuous actions
        returns: logits (B, T, codebook_size), target_indices (B,T), mask (B,T), vq_loss (tensor)
        """
        device = sample.device
        # project to codebook_dim
        sample_proj = self.input_proj(sample)  # (B, T, codebook_dim)

        # vq returns quantized_st (B,T,codebook_dim), vq_loss, indices (B,T)
        quantized_st, vq_loss, target_indices = self.vq(sample_proj)

        # build mask on same device
        mask = (torch.rand(target_indices.shape, device=device) < mask_ratio)

        masked_indices = target_indices.clone()
        masked_indices[mask] = self.mask_token_id

        # token embedding
        x = self.token_emb(masked_indices)  # (B,T,model_dim)

        # add cond token if provided
        if global_cond is not None:
            cond_token = self.cond_proj(global_cond).unsqueeze(1).to(device)
            x = torch.cat([cond_token, x], dim=1)  # (B,1+T,model_dim)

        x = self.transformer(x)

        if global_cond is not None:
            x = x[:, 1:, :]

        logits = self.output_proj(x)  # (B,T,codebook_size)

        return logits, target_indices, mask, vq_loss

    def decode_tokens(self, indices):
        # indices on device
        codebook_vecs = self.vq.decode(indices)  # (B,T,codebook_dim)
        return self.output_to_action(codebook_vecs)  # (B,T,input_dim)

    @torch.no_grad()
    def generate(self, obs_cond, num_steps=5):
        device = obs_cond.device
        B = obs_cond.size(0)
        pred_tokens = torch.full((B, self.pred_horizon), self.mask_token_id, dtype=torch.long, device=device)

        for _ in range(num_steps):
            x = self.token_emb(pred_tokens)
            cond_token = self.cond_proj(obs_cond).unsqueeze(1)
            x = torch.cat([cond_token, x], dim=1)
            x = self.transformer(x)[:, 1:, :]
            logits = self.output_proj(x)
            pred_ids = logits.argmax(dim=-1)
            mask_pos = pred_tokens == self.mask_token_id
            pred_tokens[mask_pos] = pred_ids[mask_pos]

        return self.decode_tokens(pred_tokens)
