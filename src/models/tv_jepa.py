"""Temporal Vehicle JEPA (TV-JEPA) model architecture.

Combines:
1. Spatiotemporal Tubelet Tokenization: converts continuous decoded tracklet
   volumes (B, C, T, H, W) into 3D (t, h, w) tubelet tokens without manual
   keyframe selection.
2. Latent Dynamics Prediction: Context Encoder + EMA Target Encoder + Latent
   Dynamics Predictor trained with a self-supervised latent prediction +
   variance-regularized JEPA loss.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class TubeletEmbed3D(nn.Module):
    """Partition `(B, C, T, H, W)` tracklets into 3D `(t, h, w)` spatiotemporal tubelets."""

    def __init__(
        self,
        in_chans: int = 3,
        embed_dim: int = 256,
        tubelet_size: tuple[int, int, int] = (2, 16, 16),
        image_size: int = 128,
        max_temporal_tokens: int = 64,
    ) -> None:
        super().__init__()
        self.tubelet_size = tuple(tubelet_size)
        self.embed_dim = embed_dim
        self.image_size = image_size

        self.proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=self.tubelet_size,
            stride=self.tubelet_size,
        )
        self.grid_h = image_size // self.tubelet_size[1]
        self.grid_w = image_size // self.tubelet_size[2]
        self.spatial_tokens = self.grid_h * self.grid_w

        # Factorized 3D spatiotemporal positional embeddings so arbitrary T works seamlessly
        self.spatial_pos_embed = nn.Parameter(torch.zeros(1, 1, self.spatial_tokens, embed_dim))
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, max_temporal_tokens, 1, embed_dim))
        nn.init.trunc_normal_(self.spatial_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.temporal_pos_embed, std=0.02)

    def get_pos_embed(self, num_t: int, num_h: int, num_w: int, device: torch.device) -> torch.Tensor:
        """Build `(1, num_t * num_h * num_w, D)` factorized 3D positional embeddings."""
        spatial = self.spatial_pos_embed
        if num_h != self.grid_h or num_w != self.grid_w:
            spatial_2d = spatial.view(1, self.grid_h, self.grid_w, self.embed_dim).permute(0, 3, 1, 2)
            spatial_2d = F.interpolate(spatial_2d, size=(num_h, num_w), mode="bilinear", align_corners=False)
            spatial = spatial_2d.permute(0, 2, 3, 1).reshape(1, 1, num_h * num_w, self.embed_dim)

        if num_t <= self.temporal_pos_embed.shape[1]:
            temporal = self.temporal_pos_embed[:, :num_t, :, :]
        else:
            temp_1d = self.temporal_pos_embed.squeeze(2).permute(0, 2, 1)  # (1, D, max_t)
            temp_1d = F.interpolate(temp_1d, size=num_t, mode="linear", align_corners=False)
            temporal = temp_1d.permute(0, 2, 1).unsqueeze(2)

        pos = (temporal + spatial).reshape(1, num_t * num_h * num_w, self.embed_dim)
        return pos.to(device=device)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """Tokenize `(B, C, T, H, W)` -> `(B, N, D)` and grid `(N_t, N_h, N_w)`."""
        t_patch = self.tubelet_size[0]
        t_len = x.shape[2]
        rem = t_len % t_patch
        if rem != 0:
            pad_t = t_patch - rem
            x = F.pad(x, (0, 0, 0, 0, 0, pad_t), mode="replicate")

        feat = self.proj(x)  # (B, D, N_t, N_h, N_w)
        _, _, num_t, num_h, num_w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # (B, N, D)
        pos = self.get_pos_embed(num_t, num_h, num_w, tokens.device)
        return tokens + pos, (num_t, num_h, num_w)


class TransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer block for lightweight T4 execution."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class TVJEPAEncoder(nn.Module):
    """Spatiotemporal tubelet encoder (used for both Context and EMA Target encoders)."""

    def __init__(
        self,
        in_chans: int = 3,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 4,
        tubelet_size: tuple[int, int, int] = (2, 16, 16),
        image_size: int = 128,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.patch_embed = TubeletEmbed3D(
            in_chans=in_chans,
            embed_dim=embed_dim,
            tubelet_size=tubelet_size,
            image_size=image_size,
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, mlp_ratio=mlp_ratio, dropout=dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        keep_indices: torch.Tensor | None = None,
        token_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """Encode full or masked tubelet sequences.

        Args:
            x: `(B, C, T, H, W)` tracklet tensor.
            keep_indices: Optional `(B, K)` indices of visible tubelets.
            token_padding_mask: Optional `(B, L)` boolean mask (`True` = padded/ignored).
        """
        tokens, grid = self.patch_embed(x)
        if keep_indices is not None:
            idx = keep_indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
            tokens = torch.gather(tokens, dim=1, index=idx)

        for blk in self.blocks:
            tokens = blk(tokens, key_padding_mask=token_padding_mask)
        return self.norm(tokens), grid


class LatentDynamicsPredictor(nn.Module):
    """Predicts target tubelet latents at masked & future spatiotemporal coordinates."""

    def __init__(
        self,
        embed_dim: int = 256,
        predictor_dim: int = 192,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(embed_dim, predictor_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_dim))
        self.pos_proj = nn.Linear(embed_dim, predictor_dim)
        self.blocks = nn.ModuleList(
            [TransformerBlock(predictor_dim, num_heads, mlp_ratio=mlp_ratio, dropout=dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(predictor_dim)
        self.output_proj = nn.Linear(predictor_dim, embed_dim)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(
        self,
        context_latents: torch.Tensor,
        context_indices: torch.Tensor,
        target_indices: torch.Tensor,
        pos_embed_full: torch.Tensor,
    ) -> torch.Tensor:
        """Predict target latent representations for `target_indices`.

        Returns tensor of shape `(B, N_target, embed_dim)`.
        """
        bsz = context_latents.shape[0]
        pos_pred = self.pos_proj(pos_embed_full).expand(bsz, -1, -1)

        ctx_pos = torch.gather(pos_pred, 1, context_indices.unsqueeze(-1).expand(-1, -1, pos_pred.shape[-1]))
        tgt_pos = torch.gather(pos_pred, 1, target_indices.unsqueeze(-1).expand(-1, -1, pos_pred.shape[-1]))

        ctx_tokens = self.input_proj(context_latents) + ctx_pos
        n_tgt = target_indices.shape[1]
        tgt_tokens = self.mask_token.expand(bsz, n_tgt, -1) + tgt_pos

        seq = torch.cat([ctx_tokens, tgt_tokens], dim=1)
        for blk in self.blocks:
            seq = blk(seq)
        seq = self.norm(seq)
        pred_tgt = seq[:, -n_tgt:, :]
        return self.output_proj(pred_tgt)


def generate_spatiotemporal_masks(
    batch_size: int,
    num_t: int,
    num_h: int,
    num_w: int,
    device: torch.device,
    context_ratio: float = 0.5,
    spatial_mask_ratio: float = 0.35,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build context and target tubelet indices combining future dynamics + spatial masking.

    Past temporal slices (`t < t_split`) retain `(1 - spatial_mask_ratio)` visible
    context tubelets; future temporal slices (`t >= t_split`) are masked as
    latent dynamics prediction targets.
    """
    spatial_n = num_h * num_w
    total_n = num_t * spatial_n

    if num_t >= 2:
        t_split = max(1, min(num_t - 1, int(round(num_t * context_ratio))))
    else:
        t_split = 1

    past_spatial_keep = max(1, int(round(spatial_n * (1.0 - spatial_mask_ratio))))
    # Deterministic per-batch-item randomized spatial masks inside past frames
    ctx_list: list[torch.Tensor] = []
    tgt_list: list[torch.Tensor] = []

    future_indices = torch.arange(t_split * spatial_n, total_n, device=device)

    for _ in range(batch_size):
        past_keep_parts: list[torch.Tensor] = []
        past_mask_parts: list[torch.Tensor] = []
        # Use a consistent spatial block pattern across past steps for stronger temporal modeling
        perm = torch.randperm(spatial_n, device=device)
        keep_sp = torch.sort(perm[:past_spatial_keep]).values
        mask_sp = torch.sort(perm[past_spatial_keep:]).values

        for t_idx in range(t_split):
            offset = t_idx * spatial_n
            past_keep_parts.append(keep_sp + offset)
            if mask_sp.numel() > 0:
                past_mask_parts.append(mask_sp + offset)

        ctx_idx = torch.cat(past_keep_parts, dim=0)
        tgt_parts = past_mask_parts + ([future_indices] if future_indices.numel() > 0 else [])
        tgt_idx = torch.cat(tgt_parts, dim=0) if tgt_parts else torch.arange(total_n, device=device)

        ctx_list.append(ctx_idx)
        tgt_list.append(tgt_idx)

    return torch.stack(ctx_list, dim=0), torch.stack(tgt_list, dim=0)


class TVJEPA(nn.Module):
    """Temporal Vehicle Joint-Embedding Predictive Architecture (TV-JEPA)."""

    def __init__(
        self,
        in_chans: int = 3,
        image_size: int = 128,
        tubelet_size: tuple[int, int, int] = (2, 16, 16),
        embed_dim: int = 256,
        encoder_depth: int = 6,
        encoder_heads: int = 4,
        predictor_dim: int = 192,
        predictor_depth: int = 4,
        predictor_heads: int = 4,
        embedding_dim: int = 256,
        context_ratio: float = 0.5,
        spatial_mask_ratio: float = 0.35,
        var_loss_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.tubelet_size = tuple(tubelet_size)
        self.embed_dim = embed_dim
        self.embedding_dim = embedding_dim
        self.context_ratio = context_ratio
        self.spatial_mask_ratio = spatial_mask_ratio
        self.var_loss_weight = var_loss_weight

        self.context_encoder = TVJEPAEncoder(
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=encoder_depth,
            num_heads=encoder_heads,
            tubelet_size=self.tubelet_size,
            image_size=image_size,
        )
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad = False

        self.predictor = LatentDynamicsPredictor(
            embed_dim=embed_dim,
            predictor_dim=predictor_dim,
            depth=predictor_depth,
            num_heads=predictor_heads,
        )

        # Lightweight attention pooling + projection for vehicle tracklet Re-ID embeddings
        self.pool_attn = nn.Linear(embed_dim, 1)
        self.embed_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embedding_dim),
        )

    @torch.no_grad()
    def update_target_encoder(self, momentum: float = 0.996) -> None:
        """EMA update of target encoder parameters from context encoder."""
        for ctx_p, tgt_p in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            tgt_p.data.mul_(momentum).add_(ctx_p.data, alpha=1.0 - momentum)

    def _valid_tubelet_mask(
        self,
        valid_lengths: torch.Tensor | None,
        grid: tuple[int, int, int],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Return `(B, N_total)` padding mask (`True` = padded tubelet) when `valid_lengths` is given."""
        if valid_lengths is None:
            return None
        num_t, num_h, num_w = grid
        t_patch = self.tubelet_size[0]
        valid_t_steps = torch.clamp((valid_lengths + t_patch - 1) // t_patch, min=1, max=num_t)
        t_arange = torch.arange(num_t, device=device).unsqueeze(0)  # (1, num_t)
        padded_t = t_arange >= valid_t_steps.unsqueeze(1)  # (B, num_t)
        return padded_t.unsqueeze(-1).expand(batch_size, num_t, num_h * num_w).reshape(batch_size, -1)

    def compute_jepa_loss(
        self,
        pred_latents: torch.Tensor,
        target_latents: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute latent Smooth-L1 prediction loss + anti-collapse variance hinge."""
        pred_norm = F.normalize(pred_latents, p=2, dim=-1)
        tgt_norm = F.normalize(target_latents, p=2, dim=-1)
        pred_loss = F.smooth_l1_loss(pred_norm, tgt_norm)

        # Variance regularization across batch on pooled predicted representations
        pooled = pred_latents.mean(dim=1)  # (B, D)
        if pooled.shape[0] > 1:
            std = torch.sqrt(pooled.var(dim=0, unbiased=False) + 1e-4)
            var_loss = torch.mean(F.relu(1.0 - std))
        else:
            var_loss = pooled.new_tensor(0.0)

        total_loss = pred_loss + self.var_loss_weight * var_loss
        return total_loss, pred_loss, var_loss

    def forward_ssl(
        self,
        clips: torch.Tensor,
        valid_lengths: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Self-supervised JEPA forward pass predicting masked/future latent dynamics."""
        bsz = clips.shape[0]
        with torch.no_grad():
            full_target_latents, grid = self.target_encoder(clips)
            full_target_latents = F.layer_norm(full_target_latents, (self.embed_dim,))

        num_t, num_h, num_w = grid
        ctx_idx, tgt_idx = generate_spatiotemporal_masks(
            batch_size=bsz,
            num_t=num_t,
            num_h=num_h,
            num_w=num_w,
            device=clips.device,
            context_ratio=self.context_ratio,
            spatial_mask_ratio=self.spatial_mask_ratio,
        )

        # If valid_lengths is provided, mask padded context tokens in attention
        pad_mask_full = self._valid_tubelet_mask(valid_lengths, grid, bsz, clips.device)
        ctx_pad_mask = (
            torch.gather(pad_mask_full, 1, ctx_idx) if pad_mask_full is not None else None
        )

        ctx_latents, _ = self.context_encoder(
            clips, keep_indices=ctx_idx, token_padding_mask=ctx_pad_mask
        )
        pos_full = self.context_encoder.patch_embed.get_pos_embed(num_t, num_h, num_w, clips.device)
        pred_latents = self.predictor(ctx_latents, ctx_idx, tgt_idx, pos_full)

        tgt_latents = torch.gather(
            full_target_latents, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
        )
        loss, pred_loss, var_loss = self.compute_jepa_loss(pred_latents, tgt_latents)

        return {
            "loss": loss,
            "pred_loss": pred_loss,
            "var_loss": var_loss,
            "pred_latents": pred_latents,
            "target_latents": tgt_latents,
            "context_idx": ctx_idx,
            "target_idx": tgt_idx,
            "grid": grid,
        }

    def extract_embedding(
        self,
        clips: torch.Tensor,
        valid_lengths: torch.Tensor | None = None,
        use_target_encoder: bool = True,
    ) -> torch.Tensor:
        """Generate L2-normalized `(B, embedding_dim)` vehicle tracklet embeddings."""
        encoder = self.target_encoder if use_target_encoder else self.context_encoder
        # Probe grid dimensions via patch_embed once to construct padding mask if needed
        tokens, grid = encoder.patch_embed(clips)
        pad_mask = self._valid_tubelet_mask(valid_lengths, grid, clips.shape[0], clips.device)
        for blk in encoder.blocks:
            tokens = blk(tokens, key_padding_mask=pad_mask)
        tokens = encoder.norm(tokens)

        attn_logits = self.pool_attn(tokens).squeeze(-1)  # (B, N)
        if pad_mask is not None:
            attn_logits = attn_logits.masked_fill(pad_mask, torch.finfo(attn_logits.dtype).min)
        attn_weights = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)
        pooled = torch.sum(tokens * attn_weights, dim=1)

        emb = self.embed_head(pooled)
        return F.normalize(emb, p=2, dim=-1)

    def forward(
        self,
        clips: torch.Tensor,
        valid_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Default forward returns L2-normalized vehicle embeddings `(B, embedding_dim)`."""
        return self.extract_embedding(clips, valid_lengths=valid_lengths)


def cosine_ema_momentum(step: int, total_steps: int, start: float = 0.996, end: float = 1.0) -> float:
    """Cosine EMA schedule from `start` to `end`."""
    if total_steps <= 1:
        return end
    progress = min(1.0, max(0.0, step / float(total_steps - 1)))
    return end - (end - start) * 0.5 * (1.0 + math.cos(math.pi * progress))
