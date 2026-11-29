"""Unit and integration tests for Phase 2 detection, tracking, and tracklet extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.extract_tracklets import (
    assign_query_gallery_roles,
    match_tracklet_to_gt_id,
    verify_eval_query_gallery_separation,
)
from src.detection.detector_tracker import (
    box_in_roi,
    crop_and_encode_frame,
    load_tracklet_npz,
    save_tracklet_npz,
)


def test_npz_roundtrip_without_pickle(tmp_path: Path) -> None:
    frames = [np.full((240, 320, 3), fill_value=i * 30, dtype=np.uint8) for i in range(4)]
    bboxes = [[20.0 + i, 30.0, 120.0 + i, 150.0] for i in range(4)]
    encoded = [crop_and_encode_frame(img, box, crop_size=64) for img, box in zip(frames, bboxes)]
    assert all(buf is not None for buf in encoded)

    out_path = tmp_path / "sample_tracklet.npz"
    size_bytes = save_tracklet_npz(
        out_path,
        frame_indices=[1, 2, 3, 4],
        bboxes_xyxy=bboxes,
        encoded_frames=[buf for buf in encoded if buf is not None],
        confidences=[0.9, 0.91, 0.92, 0.93],
    )
    assert size_bytes > 0

    loaded = load_tracklet_npz(out_path, as_rgb=True)
    assert loaded["frames"].shape == (4, 64, 64, 3)
    assert loaded["frames"].dtype == np.uint8
    assert loaded["frame_indices"].tolist() == [1, 2, 3, 4]
    assert loaded["bboxes_xyxy"].shape == (4, 4)
    assert loaded["confidences"].shape == (4,)


def test_roi_mask_filtering() -> None:
    roi = np.zeros((100, 100), dtype=bool)
    roi[50:90, 50:90] = True
    assert box_in_roi([55, 55, 85, 85], roi, min_overlap=0.3) is True
    assert box_in_roi([0, 0, 30, 30], roi, min_overlap=0.3) is False
    assert box_in_roi([0, 0, 30, 30], None) is True


def test_query_gallery_separation_enforces_cross_camera_matches() -> None:
    records = [
        {"tracklet_uid": "t1", "scenario": "S02", "camera": "c006", "start_frame": 10, "vehicle_id": 101},
        {"tracklet_uid": "t2", "scenario": "S02", "camera": "c007", "start_frame": 50, "vehicle_id": 101},
        {"tracklet_uid": "t3", "scenario": "S02", "camera": "c008", "start_frame": 90, "vehicle_id": 101},
        # Single-camera vehicle: must remain in gallery only
        {"tracklet_uid": "t4", "scenario": "S02", "camera": "c006", "start_frame": 20, "vehicle_id": 202},
    ]
    assigned = assign_query_gallery_roles(records)
    summary = verify_eval_query_gallery_separation(assigned)
    roles = {r["tracklet_uid"]: r["eval_role"] for r in assigned}

    assert roles == {"t1": "query", "t2": "gallery", "t3": "gallery", "t4": "gallery"}
    assert summary["num_queries"] == 1
    assert summary["num_gallery"] == 3
    assert summary["query_gallery_uid_overlap"] == 0
    assert summary["queries_without_cross_cam_match"] == 0


def test_match_tracklet_to_gt_id() -> None:
    gt_by_frame = {
        1: [(10, [10.0, 10.0, 50.0, 50.0]), (20, [100.0, 100.0, 150.0, 150.0])],
        2: [(10, [12.0, 10.0, 52.0, 50.0]), (20, [102.0, 100.0, 152.0, 150.0])],
    }
    matched = match_tracklet_to_gt_id(
        [1, 2],
        [[10.0, 11.0, 50.0, 51.0], [12.0, 11.0, 52.0, 51.0]],
        gt_by_frame,
    )
    assert matched == 10
