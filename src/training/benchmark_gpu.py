"""Benchmark per-epoch training time and peak GPU VRAM on Colab T4 for all 3 models.

Measures real wall-clock epoch time (with CUDA synchronization) and peak
allocated GPU memory across a representative subset of `train` tracklets (or a
synthetic-shape fallback strictly tagged as synthetic for hardware-only checks).
Never fabricates results.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader, Subset, TensorDataset

from src.models import TVJEPA, build_model, count_parameters
from src.training.dataset import TrackletSSLDataset
from src.training.ssl_losses import nt_xent_loss
from src.training.trainer import set_seed


def _benchmark_single_model(
    model_name: str,
    cfg: dict[str, Any],
    manifest_path: Path | None,
    subset_size: int,
    full_train_count: int | None,
    epochs: int,
    batch_size: int,
    pretrained_override: bool | None,
    device: torch.device,
) -> dict[str, Any]:
    set_seed(int(cfg["project"].get("seed", 42)))
    jepa_cfg = cfg["models"]["tv_jepa"]
    train_cfg = cfg["training"]

    window_frames = int(jepa_cfg.get("window_frames", 16))
    image_size = int(cfg["dataset"]["crop_size"])
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    dual_view = model_name != "tv_jepa"

    if manifest_path is not None and manifest_path.exists():
        full_ds = TrackletSSLDataset(
            manifest_path=manifest_path,
            sub_split="ssl_train",
            window_frames=window_frames,
            image_size=image_size,
            dual_view=dual_view,
            is_train=True,
            seed=int(cfg["project"].get("seed", 42)),
        )
        total_available = len(full_ds)
        if total_available == 0:
            raise RuntimeError(f"No `ssl_train` tracklets found in {manifest_path}")
        used_count = min(subset_size, total_available)
        ds: Any = Subset(full_ds, list(range(used_count)))
        data_source = "real_manifest"
        num_workers = int(train_cfg.get("num_workers", 2)) if device.type == "cuda" else 0
    else:
        used_count = subset_size
        total_available = full_train_count or subset_size
        data_source = "synthetic_shape_benchmark"
        num_workers = 0
        if dual_view:
            v1 = torch.randn(used_count, 3, window_frames, image_size, image_size)
            v2 = torch.randn(used_count, 3, window_frames, image_size, image_size)
            l1 = torch.full((used_count,), window_frames, dtype=torch.long)
            l2 = torch.full((used_count,), window_frames, dtype=torch.long)
            ds = TensorDataset(v1, v2, l1, l2)
        else:
            clips = torch.randn(used_count, 3, window_frames, image_size, image_size)
            lens = torch.full((used_count,), window_frames, dtype=torch.long)
            ds = TensorDataset(clips, lens)

    target_full_count = full_train_count if full_train_count is not None else total_available
    loader = DataLoader(
        ds,
        batch_size=min(batch_size, used_count),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(model_name, cfg, pretrained_override=pretrained_override).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    epoch_times: list[float] = []
    losses: list[float] = []

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        total_loss = 0.0
        n_batches = 0
        for step_idx, batch in enumerate(loader):
            with torch.amp.autocast("cuda", enabled=use_amp):
                if isinstance(batch, dict):
                    if model_name == "tv_jepa":
                        assert isinstance(model, TVJEPA)
                        loss = model.forward_ssl(
                            batch["clip"].to(device, non_blocking=True),
                            valid_lengths=batch["valid_length"].to(device, non_blocking=True),
                        )["loss"]
                    else:
                        z1, z2 = model.forward_ssl(
                            batch["view1"].to(device, non_blocking=True),
                            batch["view2"].to(device, non_blocking=True),
                            valid_lengths1=batch["valid_length1"].to(device, non_blocking=True),
                            valid_lengths2=batch["valid_length2"].to(device, non_blocking=True),
                        )
                        loss = nt_xent_loss(z1, z2, temperature=0.2)
                else:
                    if model_name == "tv_jepa":
                        assert isinstance(model, TVJEPA)
                        loss = model.forward_ssl(
                            batch[0].to(device, non_blocking=True),
                            valid_lengths=batch[1].to(device, non_blocking=True),
                        )["loss"]
                    else:
                        z1, z2 = model.forward_ssl(
                            batch[0].to(device, non_blocking=True),
                            batch[1].to(device, non_blocking=True),
                            valid_lengths1=batch[2].to(device, non_blocking=True),
                            valid_lengths2=batch[3].to(device, non_blocking=True),
                        )
                        loss = nt_xent_loss(z1, z2, temperature=0.2)

                scaled_loss = loss / grad_accum

            scaler.scale(scaled_loss).backward()
            total_loss += float(loss.item())
            n_batches += 1

            if ((step_idx + 1) % grad_accum == 0) or ((step_idx + 1) == len(loader)):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if model_name == "tv_jepa":
                    assert isinstance(model, TVJEPA)
                    model.update_target_encoder(momentum=0.996)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_times.append(time.perf_counter() - t0)
        losses.append(total_loss / max(1, n_batches))

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    # Drop first epoch if >1 epoch to avoid CUDA kernel warmup skew
    measured_times = epoch_times[1:] if len(epoch_times) > 1 else epoch_times
    avg_subset_sec = sum(measured_times) / len(measured_times)
    scale_factor = float(target_full_count) / float(max(1, used_count))
    est_full_epoch_sec = avg_subset_sec * scale_factor
    est_30_epochs_min = (est_full_epoch_sec * 30.0) / 60.0

    del model, optimizer, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "data_source": data_source,
        "parameters": count_parameters_safe(cfg, model_name, pretrained_override),
        "subset_tracklets": used_count,
        "extrapolated_full_train_tracklets": target_full_count,
        "measured_subset_epoch_times_sec": [round(t, 3) for t in epoch_times],
        "avg_subset_epoch_sec": round(avg_subset_sec, 3),
        "est_full_epoch_sec": round(est_full_epoch_sec, 2),
        "est_30_epochs_min": round(est_30_epochs_min, 2),
        "peak_gpu_memory_mb": round(peak_vram_mb, 2),
        "peak_gpu_memory_gb": round(peak_vram_mb / 1024.0, 3),
        "sample_losses": [round(v, 5) for v in losses],
    }


def count_parameters_safe(cfg: dict[str, Any], model_name: str, pretrained_override: bool | None) -> dict[str, int]:
    m = build_model(model_name, cfg, pretrained_override=pretrained_override)
    return count_parameters(m)


def run_gpu_benchmark(
    cfg: dict[str, Any],
    manifest_path: Path | None,
    output_path: Path,
    subset_size: int = 200,
    full_train_count: int | None = None,
    epochs: int = 2,
    batch_size: int | None = None,
    pretrained_override: bool | None = None,
    device_str: str | None = None,
) -> dict[str, Any]:
    device = torch.device(
        device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    bs = int(batch_size if batch_size is not None else cfg["training"]["batch_size"])

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU (no CUDA GPU detected)"
    total_vram_gb = (
        round(torch.cuda.get_device_properties(device).total_memory / (1024**3), 2)
        if device.type == "cuda"
        else 0.0
    )

    models_results: dict[str, Any] = {}
    for model_name in ["tv_jepa", "resnet50_temporal", "r3d_18"]:
        models_results[model_name] = _benchmark_single_model(
            model_name=model_name,
            cfg=cfg,
            manifest_path=manifest_path,
            subset_size=subset_size,
            full_train_count=full_train_count,
            epochs=epochs,
            batch_size=bs,
            pretrained_override=pretrained_override,
            device=device,
        )

    report = {
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_total_vram_gb": total_vram_gb,
        "amp_enabled": bool(cfg["training"].get("amp", True)) and device.type == "cuda",
        "batch_size": bs,
        "grad_accum_steps": int(cfg["training"].get("grad_accum_steps", 1)),
        "window_frames": int(cfg["models"]["tv_jepa"].get("window_frames", 16)),
        "image_size": int(cfg["dataset"]["crop_size"]),
        "models": models_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark GPU training time and VRAM for all 3 models.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/train/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("results/gpu_benchmark_t4.json"))
    parser.add_argument("--subset-size", type=int, default=200)
    parser.add_argument("--full-train-count", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    manifest = args.manifest if args.manifest.exists() else None
    if manifest is None and not args.allow_synthetic:
        raise FileNotFoundError(
            f"Manifest not found at {args.manifest}. Extract `train` tracklets first or pass --allow-synthetic for hardware-only timing."
        )

    report = run_gpu_benchmark(
        cfg=cfg,
        manifest_path=manifest,
        output_path=args.output,
        subset_size=args.subset_size,
        full_train_count=args.full_train_count,
        epochs=args.epochs,
        batch_size=args.batch_size,
        pretrained_override=False if args.no_pretrained else None,
        device_str=args.device,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
