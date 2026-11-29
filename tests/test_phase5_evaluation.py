"""Tests for Phase 5 Re-ID evaluation metrics and 3-model benchmark pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.evaluation.benchmark import benchmark_models
from src.evaluation.metrics import compute_reid_metrics


def test_compute_reid_metrics_exact_perfect_and_same_camera_exclusion() -> None:
    # Query 0 (id=1, cam=c006) matches Gallery 1 (id=1, cam=c007),
    # while Gallery 0 (id=1, cam=c006) must be excluded as same-camera.
    q_emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    q_ids = [1, 2]
    q_cams = ["S02/c006", "S02/c006"]

    g_emb = np.array(
        [
            [1.0, 0.0],   # same cam as q0 -> excluded for q0
            [0.9, 0.1],   # cross-cam match for q0 (rank 1)
            [0.1, 0.9],   # cross-cam match for q1 (rank 1)
            [-1.0, 0.0],  # distractor
        ],
        dtype=np.float32,
    )
    g_ids = [1, 1, 2, 99]
    g_cams = ["S02/c006", "S02/c007", "S02/c008", "S02/c009"]

    res = compute_reid_metrics(q_emb, q_ids, q_cams, g_emb, g_ids, g_cams, exclude_same_camera=True)
    assert res["rank1"] == 1.0
    assert res["rank5"] == 1.0
    assert res["mAP"] == 1.0
    assert res["num_valid_queries"] == 2
    assert res["num_skipped_queries"] == 0


def test_compute_reid_metrics_hand_calculated_ap() -> None:
    # Single query (id=10, cam=A); gallery ranked order: [id=99, id=10, id=99, id=10]
    # Matches at rank 2 (1/2) and rank 4 (2/4) -> AP = (0.5 + 0.5) / 2 = 0.5, Rank-1 = 0.0, Rank-5 = 1.0
    q_emb = np.array([[1.0, 0.0]], dtype=np.float32)
    g_emb = np.array(
        [
            [1.0, 0.0],
            [0.8, 0.2],
            [0.6, 0.4],
            [0.2, 0.8],
        ],
        dtype=np.float32,
    )
    res = compute_reid_metrics(
        q_emb,
        [10],
        ["A"],
        g_emb,
        [99, 10, 99, 10],
        ["B", "B", "B", "B"],
        exclude_same_camera=True,
    )
    assert res["rank1"] == 0.0
    assert res["rank5"] == 1.0
    assert abs(res["mAP"] - 0.5) < 1e-6


def test_benchmark_models_smoke_on_validation_manifest(tmp_path: Path) -> None:
    val_manifest = Path(
        r"C:/Users/Administrator/.gemini/antigravity/brain/da715e67-6bee-4b8a-a2ab-5e1a24b1458c/scratch/smoke_processed/validation/manifest.json"
    )
    if not val_manifest.exists():
        pytest.skip("Smoke processed validation manifest not present")

    with Path("configs/default.yaml").open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    out_json = tmp_path / "benchmark_results.json"
    out_plot = tmp_path / "benchmark_comparison.png"
    report = benchmark_models(
        cfg=cfg,
        val_manifest_path=val_manifest,
        checkpoints_dir=tmp_path / "empty_ckpts",
        output_json=out_json,
        batch_size=8,
        pretrained_override=False,
        allow_untrained=True,
        device_str="cpu",
        plot_path=out_plot,
    )
    assert out_json.exists()
    assert out_plot.exists()
    assert set(report["models"].keys()) == {"tv_jepa", "resnet50_temporal", "r3d_18"}
    for m_res in report["models"].values():
        assert 0.0 <= m_res["rank1"] <= 1.0
        assert 0.0 <= m_res["rank5"] <= 1.0
        assert 0.0 <= m_res["mAP"] <= 1.0
        assert m_res["inference_time_ms_per_tracklet"] > 0
        assert m_res["num_valid_queries"] == 9
        assert m_res["num_gallery"] == 21
