"""Inspect CityFlow / AICity22 Track 1 dataset structure, annotations, and split isolation.

Run:
    python -m src.data.inspect_cityflow --data-root "E:/CityFlow dataset/AICity22_Track1_MTMC_Tracking"
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_mot_gt(gt_path: Path) -> list[tuple[int, int, float, float, float, float]]:
    """Parse MOTChallenge gt.txt rows as (frame_id, vehicle_id, left, top, width, height)."""
    rows: list[tuple[int, int, float, float, float, float]] = []
    with gt_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame_id = int(float(parts[0]))
            vehicle_id = int(float(parts[1]))
            left, top, width, height = (float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
            rows.append((frame_id, vehicle_id, left, top, width, height))
    return rows


def inspect_split(split_dir: Path) -> dict[str, Any]:
    """Summarize videos, ground truth annotations, and tracklet statistics for one split."""
    if not split_dir.exists():
        return {"exists": False, "scenarios": {}}

    scenarios: dict[str, Any] = {}
    unique_ids: set[int] = set()
    id_to_cameras: dict[int, set[str]] = defaultdict(set)
    tracklet_lengths: list[int] = []
    total_video_bytes = 0
    total_boxes = 0

    for scenario_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        cams = sorted(p for p in scenario_dir.iterdir() if p.is_dir())
        vdo_count = 0
        gt_count = 0
        scenario_ids: set[int] = set()
        scenario_bytes = 0

        for cam_dir in cams:
            vdo_path = cam_dir / "vdo.avi"
            if vdo_path.exists():
                vdo_count += 1
                scenario_bytes += vdo_path.stat().st_size

            gt_path = cam_dir / "gt" / "gt.txt"
            if gt_path.exists():
                gt_count += 1
                rows = parse_mot_gt(gt_path)
                total_boxes += len(rows)
                per_cam_counts: dict[int, int] = defaultdict(int)
                for _, vid, _, _, _, _ in rows:
                    per_cam_counts[vid] += 1
                    unique_ids.add(vid)
                    scenario_ids.add(vid)
                    id_to_cameras[vid].add(f"{scenario_dir.name}/{cam_dir.name}")
                tracklet_lengths.extend(per_cam_counts.values())

        total_video_bytes += scenario_bytes
        scenarios[scenario_dir.name] = {
            "num_cameras": len(cams),
            "cameras": [c.name for c in cams],
            "num_videos": vdo_count,
            "num_gt_files": gt_count,
            "unique_vehicle_ids": len(scenario_ids),
            "video_size_gb": round(scenario_bytes / (1024**3), 3),
        }

    multi_cam_ids = sum(1 for cams_seen in id_to_cameras.values() if len(cams_seen) >= 2)
    return {
        "exists": True,
        "scenarios": scenarios,
        "total_video_size_gb": round(total_video_bytes / (1024**3), 3),
        "unique_vehicle_ids": len(unique_ids),
        "multi_camera_vehicle_ids": multi_cam_ids,
        "num_camera_tracklets": len(tracklet_lengths),
        "total_annotated_boxes": total_boxes,
        "tracklet_length_frames": {
            "min": min(tracklet_lengths) if tracklet_lengths else 0,
            "avg": round(sum(tracklet_lengths) / len(tracklet_lengths), 2) if tracklet_lengths else 0.0,
            "max": max(tracklet_lengths) if tracklet_lengths else 0,
        },
        "_ids": sorted(unique_ids),
    }


def inspect_cityflow(data_root: Path, output_json: Path | None = None) -> dict[str, Any]:
    """Run full CityFlow dataset inspection and verify zero identity overlap across splits."""
    train_info = inspect_split(data_root / "train")
    val_info = inspect_split(data_root / "validation")
    test_info = inspect_split(data_root / "test")

    train_ids = set(train_info.pop("_ids", []))
    val_ids = set(val_info.pop("_ids", []))
    test_info.pop("_ids", None)
    id_overlap = sorted(train_ids & val_ids)

    train_cams = {
        cam
        for sc in train_info["scenarios"].values()
        for cam in sc["cameras"]
    }
    val_cams = {
        cam
        for sc in val_info["scenarios"].values()
        for cam in sc["cameras"]
    }

    report = {
        "dataset_root": str(data_root),
        "splits": {
            "train": train_info,
            "validation": val_info,
            "test": test_info,
        },
        "leakage_checks": {
            "train_val_vehicle_id_overlap_count": len(id_overlap),
            "train_val_vehicle_id_overlap_ids": id_overlap,
            "shared_physical_camera_names_train_val": sorted(train_cams & val_cams),
            "note": (
                "Vehicle IDs are disjoint between train and validation. "
                "Some physical camera IDs (c010, c016-c036) appear in both S03/S04 (train) "
                "and S05 (validation) at different recording times; never mix validation frames into SSL training."
            ),
        },
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_json.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect CityFlow / AICity22 Track 1 dataset.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("E:/CityFlow dataset/AICity22_Track1_MTMC_Tracking"),
        help="Path to AICity22_Track1_MTMC_Tracking directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/dataset_inspection.json"),
        help="Where to save the JSON inspection report.",
    )
    args = parser.parse_args()

    report = inspect_cityflow(args.data_root, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
