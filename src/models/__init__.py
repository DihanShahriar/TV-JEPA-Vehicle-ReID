"""Model architectures and unified builder for TV-JEPA, ResNet-50 + Temporal Pooling, and R3D-18."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from src.models.r3d18_ssl import R3D18VehicleReID
from src.models.resnet_temporal import ResNet50TemporalPool
from src.models.tv_jepa import TVJEPA, cosine_ema_momentum

__all__ = [
    "TVJEPA",
    "ResNet50TemporalPool",
    "R3D18VehicleReID",
    "build_model",
    "count_parameters",
    "cosine_ema_momentum",
]


def build_model(model_name: str, cfg: dict[str, Any], pretrained_override: bool | None = None) -> nn.Module:
    """Instantiate one of the three compared models from config."""
    models_cfg = cfg["models"]
    ds_cfg = cfg["dataset"]
    emb_dim = int(models_cfg["embedding_dim"])
    image_size = int(ds_cfg["crop_size"])

    key = model_name.lower()
    if key == "tv_jepa":
        jepa_cfg = models_cfg["tv_jepa"]
        return TVJEPA(
            image_size=image_size,
            tubelet_size=tuple(jepa_cfg["tubelet_size"]),
            embed_dim=int(jepa_cfg["embed_dim"]),
            encoder_depth=int(jepa_cfg["encoder_depth"]),
            encoder_heads=int(jepa_cfg["encoder_heads"]),
            predictor_dim=int(jepa_cfg["predictor_dim"]),
            predictor_depth=int(jepa_cfg["predictor_depth"]),
            predictor_heads=int(jepa_cfg["predictor_heads"]),
            embedding_dim=emb_dim,
            context_ratio=float(jepa_cfg["context_ratio"]),
            spatial_mask_ratio=float(jepa_cfg["spatial_mask_ratio"]),
        )
    if key in {"resnet50_temporal", "resnet50"}:
        r_cfg = models_cfg["resnet50_temporal"]
        pretrained = bool(r_cfg["pretrained_backbone"]) if pretrained_override is None else pretrained_override
        return ResNet50TemporalPool(
            embedding_dim=emb_dim,
            pretrained_backbone=pretrained,
            temporal_pooling=str(r_cfg["temporal_pooling"]),
        )
    if key == "r3d_18":
        r3d_cfg = models_cfg["r3d_18"]
        pretrained = bool(r3d_cfg["pretrained_backbone"]) if pretrained_override is None else pretrained_override
        return R3D18VehicleReID(
            embedding_dim=emb_dim,
            pretrained_backbone=pretrained,
        )
    raise ValueError(f"Unknown model name: {model_name}")


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
