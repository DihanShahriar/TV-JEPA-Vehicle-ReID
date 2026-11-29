"""Self-supervised tracklet dataset with strict split & label isolation.

Only loads unlabeled tracklets from the `train` split (`S01`, `S03`, `S04`).
Raises immediately if any validation (`S02`, `S05`), test (`S06`), or
ground-truth `vehicle_id` metadata is present.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.detection.detector_tracker import load_tracklet_npz

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FORBIDDEN_SCENARIOS = {"S02", "S05", "S06"}


def _frames_to_tensor(frames_uint8: np.ndarray) -> torch.Tensor:
    """Convert `(T, H, W, 3)` uint8 RGB array to `(3, T, H, W)` float32 in `[0, 1]`."""
    arr = np.ascontiguousarray(frames_uint8)
    tensor = torch.from_numpy(arr).permute(3, 0, 1, 2).float() / 255.0
    return tensor


def _normalize_video_tensor(clip: torch.Tensor) -> torch.Tensor:
    """Apply ImageNet channel normalization to `(3, T, H, W)` tensor."""
    mean = clip.new_tensor(IMAGENET_MEAN).view(3, 1, 1, 1)
    std = clip.new_tensor(IMAGENET_STD).view(3, 1, 1, 1)
    return (clip - mean) / std


def _augment_clip_consistent(
    clip: torch.Tensor,
    rng: random.Random,
    image_size: int,
    strong: bool = True,
) -> torch.Tensor:
    """Apply temporally consistent spatial augmentations to a `(3, T, H, W)` clip."""
    _, t_len, h, w = clip.shape

    if strong:
        # Random spatial crop (scale 0.75..1.0) applied identically across all frames
        scale = rng.uniform(0.75, 1.0)
        crop_h = max(16, int(round(h * scale)))
        crop_w = max(16, int(round(w * scale)))
        top = rng.randint(0, max(0, h - crop_h))
        left = rng.randint(0, max(0, w - crop_w))
        clip = clip[:, :, top : top + crop_h, left : left + crop_w]

    if clip.shape[-2] != image_size or clip.shape[-1] != image_size:
        # Resize `(T, C, H, W)` cleanly and restore `(C, T, H, W)`
        clip = F.interpolate(
            clip.permute(1, 0, 2, 3),
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        ).permute(1, 0, 2, 3)

    if rng.random() < 0.5:
        clip = torch.flip(clip, dims=[-1])

    if strong and rng.random() < 0.8:
        brightness = rng.uniform(0.85, 1.15)
        contrast = rng.uniform(0.85, 1.15)
        mean_val = clip.mean(dim=(-2, -1), keepdim=True)
        clip = (clip - mean_val) * contrast + mean_val * brightness
        clip = clip.clamp(0.0, 1.0)

    return _normalize_video_tensor(clip)


def _sample_continuous_window(
    frames: np.ndarray,
    window_frames: int,
    rng: random.Random | None,
) -> tuple[np.ndarray, int]:
    """Extract a continuous temporal slice `(window_frames, H, W, 3)` and valid frame count."""
    total = int(frames.shape[0])
    if total == 0:
        raise ValueError("Tracklet contains 0 frames")

    if total >= window_frames:
        if rng is None:
            start = max(0, (total - window_frames) // 2)
        else:
            start = rng.randint(0, total - window_frames)
        window = frames[start : start + window_frames]
        return window, window_frames

    # Pad short tracklets by repeating the final frame and report true valid_length
    pad_count = window_frames - total
    pad = np.repeat(frames[-1:], pad_count, axis=0)
    window = np.concatenate([frames, pad], axis=0)
    return window, total


class TrackletSSLDataset(Dataset):
    """Self-supervised dataset reading unlabeled `train` tracklets."""

    def __init__(
        self,
        manifest_path: Path,
        sub_split: str | None = "ssl_train",
        window_frames: int = 16,
        image_size: int = 128,
        dual_view: bool = False,
        is_train: bool = True,
        seed: int = 42,
        cache_in_memory: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.window_frames = int(window_frames)
        self.image_size = int(image_size)
        self.dual_view = dual_view
        self.is_train = is_train
        self.rng = random.Random(seed)
        self.cache_in_memory = cache_in_memory
        self._cache: dict[str, np.ndarray] = {}

        with self.manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)

        if manifest.get("split") != "train":
            raise ValueError(
                f"Leakage guard: SSL training requires split='train', got {manifest.get('split')!r}"
            )

        raw_records = manifest.get("tracklets", [])
        self.records: list[dict[str, Any]] = []
        for rec in raw_records:
            scenario = str(rec.get("scenario", ""))
            if scenario in FORBIDDEN_SCENARIOS:
                raise ValueError(f"Leakage guard: forbidden scenario {scenario!r} found in SSL manifest")
            if rec.get("split") != "train":
                raise ValueError(f"Leakage guard: non-train record {rec.get('tracklet_uid')} found")
            if rec.get("vehicle_id") is not None:
                raise ValueError(
                    f"Leakage guard: identity label present on SSL record {rec.get('tracklet_uid')}"
                )
            if sub_split is not None and rec.get("sub_split") != sub_split:
                continue
            # Store sanitized metadata without any identity keys
            self.records.append(
                {
                    "tracklet_uid": rec["tracklet_uid"],
                    "scenario": scenario,
                    "camera": rec["camera"],
                    "sub_split": rec.get("sub_split", "ssl_train"),
                    "npz_path": rec["npz_path"],
                    "num_frames": int(rec["num_frames"]),
                }
            )

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_npz_path(self, npz_path: str) -> Path:
        raw = Path(npz_path)
        if raw.exists():
            return raw
        rel = self.manifest_path.parent / "tracklets" / raw.name
        if rel.exists():
            return rel
        return raw

    def _load_frames(self, npz_path: str) -> np.ndarray:
        if self.cache_in_memory and npz_path in self._cache:
            return self._cache[npz_path]
        resolved = self._resolve_npz_path(npz_path)
        frames = load_tracklet_npz(resolved, as_rgb=True)["frames"]
        if self.cache_in_memory:
            self._cache[npz_path] = frames
        return frames

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index]
        frames = self._load_frames(rec["npz_path"])
        sample_rng = self.rng if self.is_train else None

        if self.dual_view:
            win1, len1 = _sample_continuous_window(frames, self.window_frames, sample_rng)
            win2, len2 = _sample_continuous_window(frames, self.window_frames, sample_rng)
            aug_rng = self.rng if self.is_train else random.Random(index)
            v1 = _augment_clip_consistent(_frames_to_tensor(win1), aug_rng, self.image_size, strong=self.is_train)
            v2 = _augment_clip_consistent(_frames_to_tensor(win2), aug_rng, self.image_size, strong=self.is_train)
            return {
                "view1": v1,
                "view2": v2,
                "valid_length1": torch.tensor(len1, dtype=torch.long),
                "valid_length2": torch.tensor(len2, dtype=torch.long),
                "tracklet_uid": rec["tracklet_uid"],
            }

        win, valid_len = _sample_continuous_window(frames, self.window_frames, sample_rng)
        aug_rng = self.rng if self.is_train else random.Random(index)
        clip = _augment_clip_consistent(_frames_to_tensor(win), aug_rng, self.image_size, strong=self.is_train)
        return {
            "clip": clip,
            "valid_length": torch.tensor(valid_len, dtype=torch.long),
            "tracklet_uid": rec["tracklet_uid"],
        }
