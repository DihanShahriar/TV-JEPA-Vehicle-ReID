"""Automated quality check for extracted NPZ vehicle tracklets.

Validates:
1. Valid decoded RGB crops (shape, dtype, dynamic range / non-blank / non-corrupt).
2. Sufficient usable frames per tracklet, monotonic frame indices, no duplicates.
3. Array length consistency, no empty/corrupted/NaN/Inf boxes or confidences.
4. Intra-tracklet temporal & spatial continuity (IoU / box-jump & ID consistency checks).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.detection.detector_tracker import load_tracklet_npz


def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def inspect_tracklet_quality(
    record: dict[str, Any],
    min_frames: int = 16,
    expected_crop_size: int = 128,
    min_std: float = 5.0,
) -> dict[str, Any]:
    """Run quality checks on a single manifest tracklet entry."""
    issues: list[str] = []
    npz_path = Path(record["npz_path"])
    if not npz_path.exists():
        return {"tracklet_uid": record["tracklet_uid"], "ok": False, "issues": [f"Missing NPZ: {npz_path}"]}

    data = load_tracklet_npz(npz_path, as_rgb=True)
    frames = data["frames"]
    frame_indices = data["frame_indices"]
    bboxes = data["bboxes_xyxy"]
    confs = data["confidences"]

    n = int(frames.shape[0])
    if n == 0:
        issues.append("Empty decoded frame array")
        return {"tracklet_uid": record["tracklet_uid"], "ok": False, "issues": issues}

    if n < min_frames:
        issues.append(f"Too few frames: {n} < {min_frames}")

    if frames.ndim != 4 or frames.shape[1:] != (expected_crop_size, expected_crop_size, 3):
        issues.append(f"Unexpected frame shape: {tuple(frames.shape)}")
    if frames.dtype != np.uint8:
        issues.append(f"Unexpected frame dtype: {frames.dtype}")

    if not (len(frame_indices) == len(bboxes) == len(confs) == n):
        issues.append(
            f"Length mismatch: frames={n}, idx={len(frame_indices)}, bboxes={len(bboxes)}, confs={len(confs)}"
        )

    if record.get("num_frames") != n:
        issues.append(f"Manifest num_frames ({record.get('num_frames')}) != decoded ({n})")

    if not np.isfinite(bboxes).all() or not np.isfinite(confs).all():
        issues.append("Non-finite values in bboxes or confidences")

    # Frame monotonicity & duplicate check
    if len(frame_indices) > 1:
        diffs = np.diff(frame_indices)
        if np.any(diffs <= 0):
            issues.append("Non-monotonic or duplicate frame_indices")
        max_gap = int(diffs.max())
    else:
        max_gap = 0

    # Per-frame crop content checks (detect blank, saturated, or flat crops)
    per_frame_std = frames.reshape(n, -1).std(axis=1)
    low_var_frames = int((per_frame_std < min_std).sum())
    if low_var_frames > 0:
        issues.append(f"{low_var_frames} near-blank/low-variance frames (std < {min_std})")

    # Spatial continuity / potential ID-switch check between consecutive frames
    adjacent_ious: list[float] = []
    large_jumps = 0
    for i in range(len(bboxes) - 1):
        if frame_indices[i + 1] - frame_indices[i] == 1:
            iou_val = _iou(bboxes[i], bboxes[i + 1])
            adjacent_ious.append(iou_val)
            if iou_val < 0.15:
                large_jumps += 1

    min_adj_iou = round(min(adjacent_ious), 4) if adjacent_ious else None
    mean_adj_iou = round(float(np.mean(adjacent_ious)), 4) if adjacent_ious else None
    if large_jumps > 0:
        issues.append(f"{large_jumps} sudden adjacent-frame bbox jump(s) (IoU < 0.15)")

    # Bbox geometry sanity & displacement
    widths = bboxes[:, 2] - bboxes[:, 0]
    heights = bboxes[:, 3] - bboxes[:, 1]
    if np.any(widths <= 1.0) or np.any(heights <= 1.0):
        issues.append("Degenerate bbox width/height <= 1 px")
    centers = np.stack([(bboxes[:, 0] + bboxes[:, 2]) * 0.5, (bboxes[:, 1] + bboxes[:, 3]) * 0.5], axis=1)
    displacement_px = float(np.linalg.norm(centers[-1] - centers[0])) if n > 1 else 0.0

    return {
        "tracklet_uid": record["tracklet_uid"],
        "ok": len(issues) == 0,
        "num_frames": n,
        "max_frame_gap": max_gap,
        "mean_conf": round(float(confs.mean()), 4),
        "min_frame_std": round(float(per_frame_std.min()), 2),
        "min_box_dim_px": round(float(min(widths.min(), heights.min())), 1),
        "bbox_displacement_px": round(displacement_px, 1),
        "mean_adj_iou": mean_adj_iou,
        "min_adj_iou": min_adj_iou,
        "issues": issues,
    }


def run_quality_check(processed_root: Path, min_frames: int = 16, expected_crop_size: int = 128) -> dict[str, Any]:
    """Validate all manifests found under `processed_root`."""
    report: dict[str, Any] = {"processed_root": str(processed_root), "splits": {}}
    for split_dir in sorted(p for p in processed_root.iterdir() if p.is_dir()):
        manifest_path = split_dir / "manifest.json"
        if not manifest_path.exists():
            continue
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)

        records = manifest.get("tracklets", [])
        results = [
            inspect_tracklet_quality(r, min_frames=min_frames, expected_crop_size=expected_crop_size)
            for r in records
        ]
        failed = [r for r in results if not r["ok"]]

        # Check tracklet_uid uniqueness and split-specific ID rules
        uids = [r["tracklet_uid"] for r in records]
        duplicate_uids = len(uids) - len(set(uids))

        split_summary: dict[str, Any] = {
            "num_tracklets": len(records),
            "passed_tracklets": len(results) - len(failed),
            "failed_tracklets": len(failed),
            "duplicate_tracklet_uids": duplicate_uids,
            "tracklet_details": results,
        }
        if manifest.get("split") == "train":
            split_summary["non_null_train_vehicle_ids"] = sum(
                1 for r in records if r.get("vehicle_id") is not None
            )

        report["splits"][split_dir.name] = split_summary
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Quality check extracted NPZ tracklets.")
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--min-frames", type=int, default=16)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = run_quality_check(args.processed_root, args.min_frames, args.crop_size)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
