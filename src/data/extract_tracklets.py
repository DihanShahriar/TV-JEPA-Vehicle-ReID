"""Extract continuous vehicle tracklets from CityFlow videos for SSL training, evaluation, and qualitative testing.

Strict isolation rules:
- `train` (`S01`, `S03`, `S04`): Uses YOLO + ByteTrack ONLY (never reads `gt/gt.txt`).
  Split internally by camera into `ssl_train` and `ssl_val`.
- `validation` (`S02`, `S05`): Completely excluded from training & tuning.
  Extracts evaluation tracklets with ground-truth `vehicle_id` and assigns an
  explicit, disjoint `query` / `gallery` partition.
- `test` (`S06`): Uses YOLO + ByteTrack ONLY (no GT labels); reserved for qualitative testing.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from src.data.inspect_cityflow import parse_mot_gt
from src.detection.detector_tracker import (
    VehicleDetectorTracker,
    crop_and_encode_frame,
    save_tracklet_npz,
)


DEFAULT_SSL_VAL_CAMERAS = {
    "S01/c005",
    "S03/c015",
    "S04/c036",
    "S04/c037",
    "S04/c038",
    "S04/c039",
    "S04/c040",
}


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _compute_iou_xyxy(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def match_tracklet_to_gt_id(
    frame_indices: list[int],
    bboxes_xyxy: list[list[float]],
    gt_by_frame: dict[int, list[tuple[int, list[float]]]],
    min_mean_iou: float = 0.4,
    min_match_ratio: float = 0.5,
) -> int | None:
    """Match a detector tracklet to a GT vehicle_id via frame-level IoU overlap."""
    id_ious: dict[int, list[float]] = defaultdict(list)
    for fidx, det_box in zip(frame_indices, bboxes_xyxy):
        candidates = gt_by_frame.get(fidx, [])
        best_vid = None
        best_iou = 0.0
        for vid, gt_box in candidates:
            iou = _compute_iou_xyxy(det_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_vid = vid
        if best_vid is not None and best_iou >= min_mean_iou:
            id_ious[best_vid].append(best_iou)

    if not id_ious:
        return None
    best_vid, ious = max(id_ious.items(), key=lambda item: (len(item[1]), sum(item[1])))
    if len(ious) / max(1, len(frame_indices)) < min_match_ratio:
        return None
    return best_vid


def assign_query_gallery_roles(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign strict, disjoint `query` or `gallery` roles to validation tracklets.

    A vehicle's first tracklet (ordered deterministically by scenario/camera/start_frame)
    becomes `query` ONLY if that vehicle also has >= 1 tracklet in a different camera
    assigned to `gallery`. All other tracklets go to `gallery`.
    """
    by_vid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        vid = rec.get("vehicle_id")
        if vid is None:
            rec["eval_role"] = "gallery"
            continue
        by_vid[int(vid)].append(rec)

    for vid, vid_records in by_vid.items():
        vid_records.sort(key=lambda r: (r["scenario"], r["camera"], r["start_frame"], r["tracklet_uid"]))
        distinct_cams = {r["camera"] for r in vid_records}
        if len(distinct_cams) < 2:
            for r in vid_records:
                r["eval_role"] = "gallery"
            continue

        query_rec = vid_records[0]
        has_cross_cam_gallery = any(r["camera"] != query_rec["camera"] for r in vid_records[1:])
        if has_cross_cam_gallery:
            query_rec["eval_role"] = "query"
            for r in vid_records[1:]:
                r["eval_role"] = "gallery"
        else:
            for r in vid_records:
                r["eval_role"] = "gallery"

    return records


def verify_eval_query_gallery_separation(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify strict query/gallery disjointness and valid cross-camera matches."""
    queries = [r for r in records if r.get("eval_role") == "query"]
    gallery = [r for r in records if r.get("eval_role") == "gallery"]

    query_uids = {r["tracklet_uid"] for r in queries}
    gallery_uids = {r["tracklet_uid"] for r in gallery}
    overlap = query_uids & gallery_uids

    gallery_by_vid: dict[int, set[str]] = defaultdict(set)
    for r in gallery:
        if r.get("vehicle_id") is not None:
            gallery_by_vid[int(r["vehicle_id"])].add(r["camera"])

    queries_without_cross_cam_match = 0
    for q in queries:
        vid = int(q["vehicle_id"])
        other_cams = gallery_by_vid.get(vid, set()) - {q["camera"]}
        if not other_cams:
            queries_without_cross_cam_match += 1

    if overlap:
        raise AssertionError(f"Query/gallery overlap detected: {len(overlap)} tracklets")
    if queries_without_cross_cam_match > 0:
        raise AssertionError(
            f"{queries_without_cross_cam_match} queries lack a cross-camera match in gallery"
        )

    return {
        "num_queries": len(queries),
        "num_gallery": len(gallery),
        "query_gallery_uid_overlap": len(overlap),
        "queries_without_cross_cam_match": queries_without_cross_cam_match,
    }


def _extract_gt_tracklets_for_camera(
    video_path: Path,
    gt_path: Path,
    out_dir: Path,
    scenario: str,
    camera: str,
    crop_size: int,
    pad_ratio: float,
    jpeg_quality: int,
    min_tracklet_frames: int,
    max_frames: int | None = None,
    skip_existing: bool = False,
) -> list[dict[str, Any]]:
    """Decode video frames once and crop ground-truth tracklets for evaluation."""
    rows = parse_mot_gt(gt_path)
    gt_by_frame: dict[int, list[tuple[int, list[float]]]] = defaultdict(list)
    track_counts: dict[int, int] = defaultdict(int)

    for frame_id, vid, left, top, w, h in rows:
        if max_frames is not None and frame_id > max_frames:
            continue
        gt_by_frame[frame_id].append((vid, [left, top, left + w, top + h]))
        track_counts[vid] += 1

    eligible_vids = {vid for vid, cnt in track_counts.items() if cnt >= min_tracklet_frames}
    if not eligible_vids:
        return []

    buffers: dict[int, dict[str, Any]] = {
        vid: {"frame_indices": [], "bboxes_xyxy": [], "encoded_frames": []}
        for vid in eligible_vids
    }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 10.0)
    frame_idx = 0
    try:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_idx += 1
            for vid, bbox in gt_by_frame.get(frame_idx, []):
                if vid not in buffers:
                    continue
                encoded = crop_and_encode_frame(
                    frame_bgr,
                    bbox,
                    crop_size=crop_size,
                    pad_ratio=pad_ratio,
                    jpeg_quality=jpeg_quality,
                )
                if encoded is None:
                    continue
                buffers[vid]["frame_indices"].append(frame_idx)
                buffers[vid]["bboxes_xyxy"].append([round(v, 2) for v in bbox])
                buffers[vid]["encoded_frames"].append(encoded)
    finally:
        cap.release()

    records: list[dict[str, Any]] = []
    for vid in sorted(buffers):
        buf = buffers[vid]
        n_frames = len(buf["frame_indices"])
        if n_frames < min_tracklet_frames:
            continue
        uid = f"validation_{scenario}_{camera}_vid{vid}"
        npz_path = out_dir / "tracklets" / f"{uid}.npz"
        if skip_existing and npz_path.exists():
            file_bytes = npz_path.stat().st_size
        else:
            file_bytes = save_tracklet_npz(
                npz_path,
                buf["frame_indices"],
                buf["bboxes_xyxy"],
                buf["encoded_frames"],
            )
        records.append(
            {
                "tracklet_uid": uid,
                "split": "validation",
                "scenario": scenario,
                "camera": camera,
                "vehicle_id": int(vid),
                "source": "gt",
                "num_frames": n_frames,
                "start_frame": int(buf["frame_indices"][0]),
                "end_frame": int(buf["frame_indices"][-1]),
                "fps": fps,
                "crop_size": crop_size,
                "npz_path": str(npz_path.as_posix()),
                "file_bytes": file_bytes,
            }
        )
    return records


def _iter_camera_dirs(
    data_root: Path,
    split_name: str,
    scenarios: list[str],
    camera_filter: set[str] | None = None,
) -> list[tuple[str, str, Path]]:
    items: list[tuple[str, str, Path]] = []
    split_dir = data_root / split_name
    for scenario in scenarios:
        sc_dir = split_dir / scenario
        if not sc_dir.exists():
            continue
        for cam_dir in sorted(p for p in sc_dir.iterdir() if p.is_dir()):
            key = f"{scenario}/{cam_dir.name}"
            if camera_filter and key not in camera_filter and cam_dir.name not in camera_filter:
                continue
            items.append((scenario, cam_dir.name, cam_dir))
    return items


def extract_split(
    split_name: str,
    data_root: Path,
    output_root: Path,
    cfg: dict[str, Any],
    val_mode: str = "gt",
    camera_filter: set[str] | None = None,
    max_frames: int | None = None,
    device: str | None = None,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Extract tracklets and build a manifest for one dataset split (`train`, `validation`, or `test`)."""
    ds_cfg = cfg["dataset"]
    det_cfg = cfg["detection_tracking"]

    crop_size = int(ds_cfg["crop_size"])
    pad_ratio = float(ds_cfg.get("pad_ratio", 0.08))
    jpeg_quality = int(ds_cfg.get("jpeg_quality", 90))
    min_frames = int(ds_cfg["min_tracklet_frames"])
    ssl_val_cams = set(ds_cfg.get("ssl_val_cameras", DEFAULT_SSL_VAL_CAMERAS))

    if split_name == "train":
        scenarios = list(ds_cfg["splits"]["train_scenarios"])
    elif split_name == "validation":
        scenarios = list(ds_cfg["splits"]["val_scenarios"])
    elif split_name == "test":
        scenarios = list(ds_cfg["splits"]["test_scenarios"])
    else:
        raise ValueError(f"Unsupported split: {split_name}")

    cam_items = _iter_camera_dirs(data_root, split_name, scenarios, camera_filter)
    out_dir = output_root / split_name
    out_dir.mkdir(parents=True, exist_ok=True)

    use_detector = (split_name in {"train", "test"}) or (split_name == "validation" and val_mode == "detector")
    tracker = None
    if use_detector:
        tracker = VehicleDetectorTracker(
            yolo_weights=det_cfg["yolo_weights"],
            tracker_config=det_cfg["tracker_config"],
            vehicle_classes=tuple(det_cfg["vehicle_classes"]),
            conf_threshold=float(det_cfg["conf_threshold"]),
            iou_threshold=float(det_cfg["iou_threshold"]),
            device=device,
            crop_size=crop_size,
            pad_ratio=pad_ratio,
            jpeg_quality=jpeg_quality,
            min_box_size=int(det_cfg.get("min_box_size", 16)),
        )

    all_records: list[dict[str, Any]] = []
    for scenario, camera, cam_dir in tqdm(cam_items, desc=f"Extracting [{split_name}]"):
        vdo_path = cam_dir / "vdo.avi"
        if not vdo_path.exists():
            continue

        if split_name == "validation" and val_mode == "gt":
            gt_path = cam_dir / "gt" / "gt.txt"
            if not gt_path.exists():
                continue
            cam_records = _extract_gt_tracklets_for_camera(
                video_path=vdo_path,
                gt_path=gt_path,
                out_dir=out_dir,
                scenario=scenario,
                camera=camera,
                crop_size=crop_size,
                pad_ratio=pad_ratio,
                jpeg_quality=jpeg_quality,
                min_tracklet_frames=min_frames,
                max_frames=max_frames,
                skip_existing=skip_existing,
            )
            all_records.extend(cam_records)
            continue

        assert tracker is not None
        roi_path = (cam_dir / "roi.jpg") if det_cfg.get("use_roi_mask", True) else None
        tracked = tracker.track_video(
            video_path=vdo_path,
            roi_path=roi_path,
            min_tracklet_frames=min_frames,
            max_frames=max_frames,
            collect_crops=True,
        )

        gt_by_frame: dict[int, list[tuple[int, list[float]]]] | None = None
        if split_name == "validation" and val_mode == "detector":
            gt_path = cam_dir / "gt" / "gt.txt"
            if gt_path.exists():
                gt_by_frame = defaultdict(list)
                for fidx, vid, left, top, w, h in parse_mot_gt(gt_path):
                    gt_by_frame[fidx].append((vid, [left, top, left + w, top + h]))

        for trk in tracked["tracklets"]:
            matched_vid: int | None = None
            if split_name == "validation" and gt_by_frame is not None:
                matched_vid = match_tracklet_to_gt_id(
                    trk.frame_indices, trk.bboxes_xyxy, gt_by_frame
                )
                if matched_vid is None:
                    continue

            uid = f"{split_name}_{scenario}_{camera}_trk{trk.track_id}"
            npz_path = out_dir / "tracklets" / f"{uid}.npz"
            if skip_existing and npz_path.exists():
                file_bytes = npz_path.stat().st_size
            else:
                file_bytes = save_tracklet_npz(
                    npz_path,
                    trk.frame_indices,
                    trk.bboxes_xyxy,
                    trk.encoded_frames,
                    trk.confidences,
                )

            if split_name == "train":
                sub_split = "ssl_val" if f"{scenario}/{camera}" in ssl_val_cams else "ssl_train"
            elif split_name == "test":
                sub_split = "qualitative_test"
            else:
                sub_split = "validation"

            rec: dict[str, Any] = {
                "tracklet_uid": uid,
                "split": split_name,
                "sub_split": sub_split,
                "scenario": scenario,
                "camera": camera,
                "track_id": trk.track_id,
                "class_id": trk.class_id,
                "vehicle_id": matched_vid,  # Strictly None for train and test
                "source": "yolo_bytetrack",
                "num_frames": len(trk),
                "start_frame": int(trk.frame_indices[0]),
                "end_frame": int(trk.frame_indices[-1]),
                "fps": tracked["fps"],
                "crop_size": crop_size,
                "npz_path": str(npz_path.as_posix()),
                "file_bytes": file_bytes,
            }
            all_records.append(rec)

    eval_summary: dict[str, Any] | None = None
    if split_name == "validation":
        all_records = assign_query_gallery_roles(all_records)
        eval_summary = verify_eval_query_gallery_separation(all_records)

    total_bytes = sum(int(r["file_bytes"]) for r in all_records)
    total_frames = sum(int(r["num_frames"]) for r in all_records)

    sub_counts: dict[str, int] = defaultdict(int)
    for r in all_records:
        key = r.get("eval_role") or r.get("sub_split") or split_name
        sub_counts[key] += 1

    manifest = {
        "split": split_name,
        "scenarios": scenarios,
        "cameras_processed": len(cam_items),
        "num_tracklets": len(all_records),
        "total_tracklet_frames": total_frames,
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / (1024**2), 3),
        "sub_split_counts": dict(sub_counts),
        "eval_partition_check": eval_summary,
        "tracklets": all_records,
    }

    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract vehicle tracklets from CityFlow videos.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--split", choices=["train", "validation", "test", "all"], default="train")
    parser.add_argument("--val-mode", choices=["gt", "detector"], default="gt")
    parser.add_argument(
        "--cameras",
        nargs="*",
        default=None,
        help="Optional list of scenario/camera filters, e.g. S01/c001 S02/c006.",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap per video for smoke tests.")
    parser.add_argument("--device", type=str, default=None, help="Device for YOLO inference (e.g. cpu, 0).")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_root = args.data_root or Path(cfg["paths"]["cityflow_root"])
    output_root = args.output_root or Path(cfg["paths"]["processed_dir"])
    camera_filter = set(args.cameras) if args.cameras else None

    splits = ["train", "validation", "test"] if args.split == "all" else [args.split]
    summaries = {}
    for sp in splits:
        manifest = extract_split(
            split_name=sp,
            data_root=data_root,
            output_root=output_root,
            cfg=cfg,
            val_mode=args.val_mode,
            camera_filter=camera_filter,
            max_frames=args.max_frames,
            device=args.device,
            skip_existing=args.skip_existing,
        )
        summaries[sp] = {
            "num_tracklets": manifest["num_tracklets"],
            "total_tracklet_frames": manifest["total_tracklet_frames"],
            "total_size_mb": manifest["total_size_mb"],
            "sub_split_counts": manifest["sub_split_counts"],
            "eval_partition_check": manifest["eval_partition_check"],
        }
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
