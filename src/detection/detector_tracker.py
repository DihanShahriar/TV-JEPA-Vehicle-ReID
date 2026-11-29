"""YOLO vehicle detection and ByteTrack multi-object tracking pipeline.

Decodes videos frame-by-frame internally, runs Ultralytics YOLO + ByteTrack,
optionally filters detections by a CityFlow ROI mask, and extracts padded
square vehicle crops into lightweight pickle-free NPZ tracklet bundles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


VEHICLE_CLASS_IDS = (2, 3, 5, 7)  # COCO: car, motorcycle, bus, truck


@dataclass
class TrackletRecord:
    """In-memory buffer for a single tracked vehicle trajectory."""

    track_id: int
    class_id: int
    frame_indices: list[int] = field(default_factory=list)  # 1-based frame index
    bboxes_xyxy: list[list[float]] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)
    encoded_frames: list[bytes] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.frame_indices)


def crop_and_encode_frame(
    frame_bgr: np.ndarray,
    bbox_xyxy: Iterable[float],
    crop_size: int = 128,
    pad_ratio: float = 0.08,
    jpeg_quality: int = 90,
) -> bytes | None:
    """Crop a bounding box with slight context padding, resize, and JPEG-encode."""
    img_h, img_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)

    pad_w = w * pad_ratio
    pad_h = h * pad_ratio
    ix1 = max(0, int(round(x1 - pad_w)))
    iy1 = max(0, int(round(y1 - pad_h)))
    ix2 = min(img_w, int(round(x2 + pad_w)))
    iy2 = min(img_h, int(round(y2 + pad_h)))

    if ix2 <= ix1 + 1 or iy2 <= iy1 + 1:
        return None

    crop = frame_bgr[iy1:iy2, ix1:ix2]
    resized = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        return None
    return buf.tobytes()


def save_tracklet_npz(
    output_path: Path,
    frame_indices: list[int],
    bboxes_xyxy: list[list[float]],
    encoded_frames: list[bytes],
    confidences: list[float] | None = None,
) -> int:
    """Save a tracklet's JPEG-encoded crops and metadata without pickle.

    Returns total file size in bytes.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(b) for b in encoded_frames], dtype=np.int64)
    offsets = np.zeros(len(encoded_frames) + 1, dtype=np.int64)
    if len(encoded_frames) > 0:
        offsets[1:] = np.cumsum(lengths)
        stream = np.frombuffer(b"".join(encoded_frames), dtype=np.uint8)
    else:
        stream = np.zeros((0,), dtype=np.uint8)

    confs = (
        np.asarray(confidences, dtype=np.float32)
        if confidences is not None
        else np.ones(len(frame_indices), dtype=np.float32)
    )
    np.savez(
        output_path,
        jpeg_stream=stream,
        jpeg_offsets=offsets,
        frame_indices=np.asarray(frame_indices, dtype=np.int32),
        bboxes_xyxy=np.asarray(bboxes_xyxy, dtype=np.float32),
        confidences=confs,
    )
    return output_path.stat().st_size


def load_tracklet_npz(npz_path: Path, as_rgb: bool = True) -> dict[str, Any]:
    """Decode a saved tracklet NPZ bundle into uint8 frames `(T, H, W, 3)` and metadata."""
    with np.load(npz_path, allow_pickle=False) as data:
        stream = data["jpeg_stream"].tobytes()
        offsets = data["jpeg_offsets"]
        frame_indices = data["frame_indices"]
        bboxes_xyxy = data["bboxes_xyxy"]
        confidences = data["confidences"]

    frames: list[np.ndarray] = []
    for i in range(len(offsets) - 1):
        chunk = np.frombuffer(stream[int(offsets[i]) : int(offsets[i + 1])], dtype=np.uint8)
        img = cv2.imdecode(chunk, cv2.IMREAD_COLOR)
        if img is None:
            continue
        if as_rgb:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frames.append(img)

    frames_arr = np.stack(frames, axis=0) if frames else np.zeros((0, 0, 0, 3), dtype=np.uint8)
    return {
        "frames": frames_arr,
        "frame_indices": frame_indices,
        "bboxes_xyxy": bboxes_xyxy,
        "confidences": confidences,
    }


def load_roi_mask(roi_path: Path | None) -> np.ndarray | None:
    """Load binary ROI mask (True = valid annotated road area)."""
    if roi_path is None or not roi_path.exists():
        return None
    roi = cv2.imread(str(roi_path), cv2.IMREAD_GRAYSCALE)
    if roi is None:
        return None
    return roi > 127


def box_in_roi(bbox_xyxy: Iterable[float], roi_mask: np.ndarray | None, min_overlap: float = 0.3) -> bool:
    """Check whether a bounding box overlaps the ROI mask sufficiently."""
    if roi_mask is None:
        return True
    h, w = roi_mask.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    ix1 = max(0, min(w - 1, int(round(x1))))
    iy1 = max(0, min(h - 1, int(round(y1))))
    ix2 = max(ix1 + 1, min(w, int(round(x2))))
    iy2 = max(iy1 + 1, min(h, int(round(y2))))
    region = roi_mask[iy1:iy2, ix1:ix2]
    if region.size == 0:
        return False
    return float(region.mean()) >= min_overlap


class VehicleDetectorTracker:
    """Streaming YOLO vehicle detector + ByteTrack multi-object tracker."""

    def __init__(
        self,
        yolo_weights: str = "yolov8n.pt",
        tracker_config: str = "bytetrack.yaml",
        vehicle_classes: tuple[int, ...] = VEHICLE_CLASS_IDS,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.50,
        device: str | None = None,
        crop_size: int = 128,
        pad_ratio: float = 0.08,
        jpeg_quality: int = 90,
        min_box_size: int = 16,
    ) -> None:
        self.yolo_weights = yolo_weights
        self.tracker_config = tracker_config
        self.vehicle_classes = list(vehicle_classes)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.crop_size = crop_size
        self.pad_ratio = pad_ratio
        self.jpeg_quality = jpeg_quality
        self.min_box_size = min_box_size
        self._model = None

    def _get_fresh_model(self):
        """Instantiate a fresh YOLO model per video so ByteTrack state never leaks across videos."""
        from ultralytics import YOLO

        model = YOLO(self.yolo_weights)
        return model

    def track_video(
        self,
        video_path: Path,
        roi_path: Path | None = None,
        min_tracklet_frames: int = 16,
        max_frames: int | None = None,
        collect_crops: bool = True,
    ) -> dict[str, Any]:
        """Decode video frames sequentially and run YOLO + ByteTrack.

        Returns a dict with video metadata and filtered `tracklets` list.
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 10.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        roi_mask = load_roi_mask(roi_path)

        model = self._get_fresh_model()
        tracks: dict[int, TrackletRecord] = {}
        processed_frames = 0

        try:
            while True:
                if max_frames is not None and processed_frames >= max_frames:
                    break
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                processed_frames += 1  # 1-based frame index matching CityFlow

                track_kwargs: dict[str, Any] = {
                    "persist": True,
                    "tracker": self.tracker_config,
                    "classes": self.vehicle_classes,
                    "conf": self.conf_threshold,
                    "iou": self.iou_threshold,
                    "verbose": False,
                }
                if self.device is not None:
                    track_kwargs["device"] = self.device

                results = model.track(frame_bgr, **track_kwargs)
                if not results:
                    continue
                boxes = results[0].boxes
                if boxes is None or boxes.id is None:
                    continue

                xyxy_arr = boxes.xyxy.cpu().numpy()
                id_arr = boxes.id.int().cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                cls_arr = boxes.cls.int().cpu().numpy()

                for bbox, tid, conf, cls_id in zip(xyxy_arr, id_arr, conf_arr, cls_arr):
                    x1, y1, x2, y2 = bbox.tolist()
                    if (x2 - x1) < self.min_box_size or (y2 - y1) < self.min_box_size:
                        continue
                    if not box_in_roi(bbox, roi_mask):
                        continue

                    tid_int = int(tid)
                    rec = tracks.get(tid_int)
                    if rec is None:
                        rec = TrackletRecord(track_id=tid_int, class_id=int(cls_id))
                        tracks[tid_int] = rec

                    if collect_crops:
                        encoded = crop_and_encode_frame(
                            frame_bgr,
                            bbox,
                            crop_size=self.crop_size,
                            pad_ratio=self.pad_ratio,
                            jpeg_quality=self.jpeg_quality,
                        )
                        if encoded is None:
                            continue
                        rec.encoded_frames.append(encoded)

                    rec.frame_indices.append(processed_frames)
                    rec.bboxes_xyxy.append([round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)])
                    rec.confidences.append(round(float(conf), 4))
        finally:
            cap.release()

        valid_tracklets = [
            t for t in tracks.values() if len(t) >= min_tracklet_frames
        ]
        valid_tracklets.sort(key=lambda t: (t.frame_indices[0], t.track_id))

        return {
            "video_path": str(video_path),
            "fps": fps,
            "total_video_frames": total_frames,
            "processed_frames": processed_frames,
            "width": width,
            "height": height,
            "raw_track_count": len(tracks),
            "valid_track_count": len(valid_tracklets),
            "tracklets": valid_tracklets,
        }
