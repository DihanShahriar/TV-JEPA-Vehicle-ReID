"""Tests for Phase 4 self-supervised training pipeline, leakage guards, and checkpointing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from src.training.benchmark_gpu import run_gpu_benchmark
from src.training.dataset import TrackletSSLDataset
from src.training.ssl_losses import nt_xent_loss
from src.training.trainer import train_ssl_model


def test_ssl_dataset_rejects_validation_and_identity_labels(tmp_path: Path) -> None:
    bad_val_manifest = tmp_path / "val_manifest.json"
    bad_val_manifest.write_text(json.dumps({"split": "validation", "tracklets": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="split='train'"):
        TrackletSSLDataset(bad_val_manifest)

    bad_scenario_manifest = tmp_path / "scenario_manifest.json"
    bad_scenario_manifest.write_text(
        json.dumps(
            {
                "split": "train",
                "tracklets": [
                    {
                        "tracklet_uid": "leak1",
                        "split": "train",
                        "scenario": "S02",
                        "camera": "c006",
                        "vehicle_id": None,
                        "npz_path": "dummy.npz",
                        "num_frames": 16,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden scenario"):
        TrackletSSLDataset(bad_scenario_manifest)

    bad_id_manifest = tmp_path / "id_manifest.json"
    bad_id_manifest.write_text(
        json.dumps(
            {
                "split": "train",
                "tracklets": [
                    {
                        "tracklet_uid": "leak2",
                        "split": "train",
                        "scenario": "S01",
                        "camera": "c001",
                        "vehicle_id": 42,
                        "npz_path": "dummy.npz",
                        "num_frames": 16,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="identity label"):
        TrackletSSLDataset(bad_id_manifest)


def test_nt_xent_loss_decreases_when_views_align() -> None:
    torch.manual_seed(0)
    z1 = torch.nn.functional.normalize(torch.randn(4, 32), dim=-1)
    z2_random = torch.nn.functional.normalize(torch.randn(4, 32), dim=-1)
    loss_random = nt_xent_loss(z1, z2_random, temperature=0.1)
    loss_aligned = nt_xent_loss(z1, z1.clone(), temperature=0.1)
    assert loss_aligned < loss_random


def test_smoke_training_pipeline_all_three_models_on_smoke_manifest(tmp_path: Path) -> None:
    smoke_manifest = Path(
        r"C:/Users/Administrator/.gemini/antigravity/brain/da715e67-6bee-4b8a-a2ab-5e1a24b1458c/scratch/smoke_processed/train/manifest.json"
    )
    if not smoke_manifest.exists():
        pytest.skip("Smoke processed train manifest not present")

    with Path("configs/default.yaml").open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    ckpt_dir = tmp_path / "checkpoints"
    res_dir = tmp_path / "results"

    for model_name in ["tv_jepa", "resnet50_temporal", "r3d_18"]:
        summary = train_ssl_model(
            model_name=model_name,
            manifest_path=smoke_manifest,
            cfg=cfg,
            checkpoints_dir=ckpt_dir,
            results_dir=res_dir,
            epochs_override=3,
            batch_size_override=4,
            pretrained_override=False,
            device_str="cpu",
            cache_in_memory=True,
        )
        assert (ckpt_dir / model_name / "best.pt").exists()
        assert (ckpt_dir / model_name / "last.pt").exists()
        assert (res_dir / f"training_history_{model_name}.json").exists()
        losses = [h["ssl_train_loss"] for h in summary["history"]]
        assert len(losses) == 3
        assert all(torch.isfinite(torch.tensor(losses)))


def test_gpu_benchmark_script_schema_cpu_synthetic(tmp_path: Path) -> None:
    with Path("configs/default.yaml").open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    out_json = tmp_path / "bench.json"
    report = run_gpu_benchmark(
        cfg=cfg,
        manifest_path=None,
        output_path=out_json,
        subset_size=4,
        full_train_count=40,
        epochs=1,
        batch_size=2,
        pretrained_override=False,
        device_str="cpu",
    )
    assert out_json.exists()
    assert set(report["models"].keys()) == {"tv_jepa", "resnet50_temporal", "r3d_18"}
    for m_res in report["models"].values():
        assert m_res["data_source"] == "synthetic_shape_benchmark"
        assert m_res["est_full_epoch_sec"] > 0
        assert m_res["est_30_epochs_min"] > 0
