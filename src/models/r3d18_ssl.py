"""Baseline 2: 3D ResNet-18 (R3D-18) for self-supervised video-based vehicle Re-ID."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.video import R3D_18_Weights, r3d_18


class R3D18VehicleReID(nn.Module):
    """3D CNN baseline using torchvision `r3d_18` + projection head."""

    def __init__(
        self,
        embedding_dim: int = 256,
        pretrained_backbone: bool = False,
        min_temporal_frames: int = 8,
    ) -> None:
        super().__init__()
        self.min_temporal_frames = min_temporal_frames
        weights = R3D_18_Weights.DEFAULT if pretrained_backbone else None
        backbone = r3d_18(weights=weights)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, embedding_dim),
        )

    def _pad_temporal_if_needed(self, clips: torch.Tensor) -> torch.Tensor:
        t_len = clips.shape[2]
        if t_len >= self.min_temporal_frames:
            return clips
        pad_t = self.min_temporal_frames - t_len
        return F.pad(clips, (0, 0, 0, 0, 0, pad_t), mode="replicate")

    def extract_embedding(
        self,
        clips: torch.Tensor,
        valid_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode `(B, C, T, H, W)` -> L2-normalized `(B, embedding_dim)`."""
        _ = valid_lengths  # R3D-18 operates densely on the padded/windowed 3D volume
        clips = self._pad_temporal_if_needed(clips)
        feats = self.backbone(clips)
        emb = self.proj(feats)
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
