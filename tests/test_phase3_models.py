"""Forward-pass, tensor-shape, masking, and EMA tests for Phase 3 models."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from src.models import (
    R3D18VehicleReID,
    ResNet50TemporalPool,
    TVJEPA,
    build_model,
    count_parameters,
)


@pytest.mark.parametrize("t_len", [16, 21])
def test_tv_jepa_forward_ssl_and_embedding_shapes(t_len: int) -> None:
    torch.manual_seed(0)
    model = TVJEPA(image_size=128, tubelet_size=(2, 16, 16), embed_dim=256, embedding_dim=256)
    clips = torch.randn(3, 3, t_len, 128, 128)
    valid_lengths = torch.tensor([t_len, max(4, t_len - 4), t_len])

    out = model.forward_ssl(clips, valid_lengths=valid_lengths)
    assert out["loss"].ndim == 0
    assert torch.isfinite(out["loss"])
    assert out["pred_latents"].shape == out["target_latents"].shape
    assert out["pred_latents"].shape[-1] == 256

    out["loss"].backward()
    ctx_grads = [p.grad for p in model.context_encoder.parameters() if p.grad is not None]
    pred_grads = [p.grad for p in model.predictor.parameters() if p.grad is not None]
    tgt_reqs = [p.requires_grad for p in model.target_encoder.parameters()]
    assert len(ctx_grads) > 0
    assert len(pred_grads) > 0
    assert not any(tgt_reqs)

    # Verify EMA update shifts target weights toward context weights
    before = next(model.target_encoder.parameters()).detach().clone()
    with torch.no_grad():
        for p in model.context_encoder.parameters():
            p.add_(1.0)
    model.update_target_encoder(momentum=0.9)
    after = next(model.target_encoder.parameters()).detach()
    assert not torch.allclose(before, after)

    model.eval()
    with torch.no_grad():
        emb = model(clips, valid_lengths=valid_lengths)
    assert emb.shape == (3, 256)
    norms = torch.linalg.norm(emb, dim=-1)
    assert torch.allclose(norms, torch.ones(3), atol=1e-5)


def test_resnet50_temporal_pool_shapes_and_gradients() -> None:
    model = ResNet50TemporalPool(embedding_dim=256, pretrained_backbone=False, temporal_pooling="mean")
    view1 = torch.randn(2, 3, 16, 128, 128)
    view2 = torch.randn(2, 3, 12, 128, 128)
    valid_lengths = torch.tensor([16, 10])

    z1, z2 = model.forward_ssl(view1, view2, valid_lengths1=valid_lengths)
    assert z1.shape == (2, 256)
    assert z2.shape == (2, 256)
    assert torch.allclose(torch.linalg.norm(z1, dim=-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(torch.linalg.norm(z2, dim=-1), torch.ones(2), atol=1e-5)

    loss = (1.0 - (z1 * z2).sum(dim=-1)).mean()
    loss.backward()
    assert any(p.grad is not None for p in model.backbone.parameters())

    model.eval()
    with torch.no_grad():
        emb = model(view1, valid_lengths=valid_lengths)
    assert emb.shape == (2, 256)


@pytest.mark.parametrize("t_len", [6, 16])
def test_r3d18_shapes_and_gradients(t_len: int) -> None:
    model = R3D18VehicleReID(embedding_dim=256, pretrained_backbone=False)
    view1 = torch.randn(2, 3, t_len, 128, 128)
    view2 = torch.randn(2, 3, 16, 128, 128)

    z1, z2 = model.forward_ssl(view1, view2)
    assert z1.shape == (2, 256)
    assert z2.shape == (2, 256)
    assert torch.allclose(torch.linalg.norm(z1, dim=-1), torch.ones(2), atol=1e-5)

    loss = (1.0 - (z1 * z2).sum(dim=-1)).mean()
    loss.backward()
    assert any(p.grad is not None for p in model.backbone.parameters())


def test_build_model_factory_from_config() -> None:
    cfg_path = Path("configs/default.yaml")
    with cfg_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    clips = torch.randn(2, 3, 16, 128, 128)
    for name in ["tv_jepa", "resnet50_temporal", "r3d_18"]:
        model = build_model(name, cfg, pretrained_override=False)
        model.eval()
        with torch.no_grad():
            emb = model(clips)
        assert emb.shape == (2, 256)
        params = count_parameters(model)
        assert params["total"] > 0
        assert params["trainable"] > 0
