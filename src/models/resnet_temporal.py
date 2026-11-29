"""Baseline 1: ResNet-50 + Temporal Pooling for self-supervised vehicle Re-ID."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50


class ResNet50TemporalPool(nn.Module):
    """Frame-level ResNet-50 encoder followed by temporal pooling and L2 projection."""

    def __init__(
        self,
        embedding_dim: int = 256,
        pretrained_backbone: bool = True,
        temporal_pooling: str = "mean",
    ) -> None:
        super().__init__()
        if temporal_pooling not in {"mean", "attention"}:
            raise ValueError(f"Unsupported temporal_pooling: {temporal_pooling}")

        weights = ResNet50_Weights.DEFAULT if pretrained_backbone else None
        backbone = resnet50(weights=weights)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.temporal_pooling = temporal_pooling
        self.attn_layer = nn.Linear(feat_dim, 1) if temporal_pooling == "attention" else None
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, embedding_dim),
        )

    def _pool_frames(
        self,
        frame_feats: torch.Tensor,
        valid_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pool `(B, T, D)` frame features into `(B, D)` respecting valid lengths."""
        bsz, t_len, _ = frame_feats.shape
        if valid_lengths is not None:
            t_idx = torch.arange(t_len, device=frame_feats.device).unsqueeze(0)
            valid_mask = t_idx < valid_lengths.unsqueeze(1)  # (B, T)
        else:
            valid_mask = torch.ones((bsz, t_len), dtype=torch.bool, device=frame_feats.device)

        if self.temporal_pooling == "mean":
            weights = valid_mask.float().unsqueeze(-1)
            denom = weights.sum(dim=1).clamp(min=1.0)
            return (frame_feats * weights).sum(dim=1) / denom

        assert self.attn_layer is not None
        logits = self.attn_layer(frame_feats).squeeze(-1)
        logits = logits.masked_fill(~valid_mask, torch.finfo(logits.dtype).min)
        attn = torch.softmax(logits, dim=-1).unsqueeze(-1)
        return torch.sum(frame_feats * attn, dim=1)

    def extract_embedding(
        self,
        clips: torch.Tensor,
        valid_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode `(B, C, T, H, W)` -> L2-normalized `(B, embedding_dim)`."""
        bsz, chans, t_len, h, w = clips.shape
        frames = clips.permute(0, 2, 1, 3, 4).reshape(bsz * t_len, chans, h, w)
        frame_feats = self.backbone(frames).view(bsz, t_len, -1)
        pooled = self._pool_frames(frame_feats, valid_lengths=valid_lengths)
        emb = self.proj(pooled)
        return F.normalize(emb, p=2, dim=-1)

    def forward_ssl(
        self,
        view1: torch.Tensor,
        view2: torch.Tensor,
        valid_lengths1: torch.Tensor | None = None,
        valid_lengths2: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode two augmented temporal views of unlabeled tracklets for SSL training."""
        z1 = self.extract_embedding(view1, valid_lengths=valid_lengths1)
        z2 = self.extract_embedding(view2, valid_lengths=valid_lengths2)
        return z1, z2

    def forward(
        self,
        clips: torch.Tensor,
        valid_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.extract_embedding(clips, valid_lengths=valid_lengths)
