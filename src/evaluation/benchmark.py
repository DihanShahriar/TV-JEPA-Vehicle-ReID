"""Benchmark TV-JEPA, ResNet-50 + Temporal Pooling, and R3D-18 on held-out validation data.

Enforces strict query/gallery separation on `validation` (`S02`, `S05`),
measures Rank-1, Rank-5, mAP, and per-tracklet inference latency, and saves
verified results to `results/benchmark_results.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from src.data.extract_tracklets import verify_eval_query_gallery_separation
from src.detection.detector_tracker import load_tracklet_npz
from src.evaluation.metrics import compute_reid_metrics
from src.models import build_model, count_parameters
from src.training.dataset import _augment_clip_consistent, _frames_to_tensor, _sample_continuous_window


class TrackletEvalDataset(Dataset):
    """Evaluation dataset for `validation` (`query` or `gallery`) tracklets."""

    def __init__(
        self,
        manifest_path: Path,
        role: str,
        window_frames: int = 16,
        image_size: int = 128,
    ) -> None:
        if role not in {"query", "gallery"}:
            raise ValueError(f"role must be 'query' or 'gallery', got {role!r}")

        self.manifest_path = Path(manifest_path)
        self.role = role
        self.window_frames = int(window_frames)
        self.image_size = int(image_size)

        with self.manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)

        if manifest.get("split") != "validation":
            raise ValueError(
                f"Evaluation requires split='validation', got {manifest.get('split')!r}"
            )

        all_records = manifest.get("tracklets", [])
        verify_eval_query_gallery_separation(all_records)

        self.records = [r for r in all_records if r.get("eval_role") == role]
        if not self.records:
            raise RuntimeError(f"No evaluation records with eval_role={role!r} in {manifest_path}")

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_npz_path(self, npz_path: str) -> Path:
        raw = Path(npz_path)
        if raw.exists():
            return raw
        rel = self.manifest_path.parent / "tracklets" / raw.name
        return rel if rel.exists() else raw

    def __getitem__(self, index: int) -> dict[str, Any]:
        import random

        rec = self.records[index]
        frames = load_tracklet_npz(self._resolve_npz_path(rec["npz_path"]), as_rgb=True)["frames"]
        win, valid_len = _sample_continuous_window(frames, self.window_frames, rng=None)
        clip = _augment_clip_consistent(
            _frames_to_tensor(win),
            rng=random.Random(0),
            image_size=self.image_size,
            strong=False,
        )
        return {
            "clip": clip,
            "valid_length": torch.tensor(valid_len, dtype=torch.long),
            "vehicle_id": int(rec["vehicle_id"]),
            "camera": f"{rec['scenario']}/{rec['camera']}",
            "tracklet_uid": rec["tracklet_uid"],
        }


@torch.no_grad()
def extract_embeddings_and_latency(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    warmup_batches: int = 2,
) -> tuple[np.ndarray, list[int], list[str], float]:
    """Extract L2-normalized embeddings and measure inference time (ms / tracklet)."""
    model.eval()
    embeddings: list[np.ndarray] = []
    vehicle_ids: list[int] = []
    cameras: list[str] = []

    # Warmup on first few batches to avoid CUDA kernel init skew
    for idx, batch in enumerate(loader):
        if idx >= warmup_batches:
            break
        clips = batch["clip"].to(device, non_blocking=True)
        lens = batch["valid_length"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            _ = model(clips, valid_lengths=lens)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    total_items = 0
    for batch in loader:
        clips = batch["clip"].to(device, non_blocking=True)
        lens = batch["valid_length"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            emb = model(clips, valid_lengths=lens)
        embeddings.append(emb.float().cpu().numpy())
        vehicle_ids.extend(int(v) for v in batch["vehicle_id"])
        cameras.extend(str(c) for c in batch["camera"])
        total_items += clips.shape[0]

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    ms_per_tracklet = elapsed_ms / max(1, total_items)

    return np.concatenate(embeddings, axis=0), vehicle_ids, cameras, ms_per_tracklet


def _load_model_for_eval(
    model_name: str,
    cfg: dict[str, Any],
    ckpt_path: Path | None,
    device: torch.device,
    pretrained_override: bool | None,
) -> tuple[torch.nn.Module, str]:
    model = build_model(model_name, cfg, pretrained_override=pretrained_override).to(device)
    if ckpt_path is not None and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        return model, str(ckpt_path)
    return model, "untrained_init"


def save_benchmark_plot(report: dict[str, Any], plot_path: Path) -> None:
    """Save a comparison bar chart for Rank-1, Rank-5, and mAP."""
    import matplotlib.pyplot as plt

    names = list(report["models"].keys())
    rank1 = [report["models"][n]["rank1"] * 100.0 for n in names]
    rank5 = [report["models"][n]["rank5"] * 100.0 for n in names]
    m_ap = [report["models"][n]["mAP"] * 100.0 for n in names]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - width, rank1, width, label="Rank-1 (%)")
    ax.bar(x, rank5, width, label="Rank-5 (%)")
    ax.bar(x + width, m_ap, width, label="mAP (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Score (%)")
    ax.set_title("Cross-Camera Vehicle Re-ID Benchmark (Validation: S02 + S05)")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def benchmark_models(
    cfg: dict[str, Any],
    val_manifest_path: Path,
    checkpoints_dir: Path,
    output_json: Path,
    models: list[str] | None = None,
    batch_size: int | None = None,
    pretrained_override: bool | None = None,
    allow_untrained: bool = False,
    device_str: str | None = None,
    plot_path: Path | None = None,
) -> dict[str, Any]:
    """Run fair cross-camera Re-ID evaluation across all models."""
    device = torch.device(
        device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    eval_cfg = cfg["evaluation"]
    jepa_cfg = cfg["models"]["tv_jepa"]

    bs = int(batch_size if batch_size is not None else eval_cfg.get("batch_size", 64))
    use_amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"
    exclude_same_cam = bool(eval_cfg.get("exclude_same_camera", True))
    window_frames = int(jepa_cfg.get("window_frames", 16))
    image_size = int(cfg["dataset"]["crop_size"])
    num_workers = int(cfg["training"].get("num_workers", 2)) if device.type == "cuda" else 0

    query_ds = TrackletEvalDataset(val_manifest_path, "query", window_frames=window_frames, image_size=image_size)
    gallery_ds = TrackletEvalDataset(val_manifest_path, "gallery", window_frames=window_frames, image_size=image_size)

    query_loader = DataLoader(query_ds, batch_size=bs, shuffle=False, num_workers=num_workers)
    gallery_loader = DataLoader(gallery_ds, batch_size=bs, shuffle=False, num_workers=num_workers)

    model_list = models or ["tv_jepa", "resnet50_temporal", "r3d_18"]
    results: dict[str, Any] = {}

    for name in model_list:
        ckpt_path = checkpoints_dir / name / "best.pt"
        if not ckpt_path.exists() and not allow_untrained:
            raise FileNotFoundError(
                f"Checkpoint not found at {ckpt_path}. Train first or pass --allow-untrained."
            )

        model, ckpt_used = _load_model_for_eval(name, cfg, ckpt_path, device, pretrained_override)
        q_emb, q_ids, q_cams, q_ms = extract_embeddings_and_latency(model, query_loader, device, use_amp)
        g_emb, g_ids, g_cams, g_ms = extract_embeddings_and_latency(model, gallery_loader, device, use_amp)

        metrics = compute_reid_metrics(
            query_embeddings=q_emb,
            query_ids=q_ids,
            query_cameras=q_cams,
            gallery_embeddings=g_emb,
            gallery_ids=g_ids,
            gallery_cameras=g_cams,
            exclude_same_camera=exclude_same_cam,
            ranks=(1, 5, 10),
        )
        avg_ms = round(0.5 * (q_ms + g_ms), 4)
        results[name] = {
            **metrics,
            "inference_time_ms_per_tracklet": avg_ms,
            "checkpoint": ckpt_used,
            "parameters": count_parameters(model),
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "validation_manifest": str(val_manifest_path),
        "device": str(device),
        "amp_enabled": use_amp,
        "exclude_same_camera": exclude_same_cam,
        "window_frames": window_frames,
        "image_size": image_size,
        "models": results,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    if plot_path is not None:
        save_benchmark_plot(report, plot_path)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 3 models on CityFlow validation Re-ID.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--val-manifest", type=Path, default=Path("data/processed/validation/manifest.json"))
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output", type=Path, default=Path("results/benchmark_results.json"))
    parser.add_argument("--plot", type=Path, default=Path("results/benchmark_comparison.png"))
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--allow-untrained", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    report = benchmark_models(
        cfg=cfg,
        val_manifest_path=args.val_manifest,
        checkpoints_dir=args.checkpoints_dir,
        output_json=args.output,
        models=args.models,
        batch_size=args.batch_size,
        pretrained_override=False if args.no_pretrained else None,
        allow_untrained=args.allow_untrained,
        device_str=args.device,
        plot_path=args.plot,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
