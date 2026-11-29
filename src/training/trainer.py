"""Self-supervised training pipeline for TV-JEPA, ResNet-50 + Temporal Pooling, and R3D-18.

Strictly uses unlabeled `train` tracklets (`S01`, `S03`, `S04`) and saves
checkpoints (`best.pt`, `last.pt`) plus JSON training logs.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.models import TVJEPA, build_model, cosine_ema_momentum, count_parameters
from src.training.dataset import TrackletSSLDataset
from src.training.ssl_losses import cosine_lr_with_warmup, nt_xent_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_batch_loss(model: torch.nn.Module, model_name: str, batch: dict[str, Any], device: torch.device) -> torch.Tensor:
    if model_name == "tv_jepa":
        clips = batch["clip"].to(device, non_blocking=True)
        valid_lengths = batch["valid_length"].to(device, non_blocking=True)
        assert isinstance(model, TVJEPA)
        return model.forward_ssl(clips, valid_lengths=valid_lengths)["loss"]

    v1 = batch["view1"].to(device, non_blocking=True)
    v2 = batch["view2"].to(device, non_blocking=True)
    l1 = batch["valid_length1"].to(device, non_blocking=True)
    l2 = batch["valid_length2"].to(device, non_blocking=True)
    z1, z2 = model.forward_ssl(v1, v2, valid_lengths1=l1, valid_lengths2=l2)
    return nt_xent_loss(z1, z2, temperature=0.2)


@torch.no_grad()
def evaluate_ssl_loss(
    model: torch.nn.Module,
    model_name: str,
    val_loader: DataLoader | None,
    device: torch.device,
    use_amp: bool,
) -> float | None:
    if val_loader is None or len(val_loader) == 0:
        return None
    model.eval()
    losses: list[float] = []
    for batch in val_loader:
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss = _compute_batch_loss(model, model_name, batch, device)
        losses.append(float(loss.item()))
    return float(sum(losses) / len(losses)) if losses else None


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    model_name: str,
    metrics: dict[str, Any],
    cfg: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "config": cfg,
        },
        path,
    )


def train_ssl_model(
    model_name: str,
    manifest_path: Path,
    cfg: dict[str, Any],
    checkpoints_dir: Path | None = None,
    results_dir: Path | None = None,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    max_steps_per_epoch: int | None = None,
    pretrained_override: bool | None = None,
    device_str: str | None = None,
    cache_in_memory: bool = False,
) -> dict[str, Any]:
    """Train one of the 3 models with self-supervised objectives only."""
    set_seed(int(cfg["project"].get("seed", 42)))

    device = torch.device(
        device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    train_cfg = cfg["training"]
    jepa_cfg = cfg["models"]["tv_jepa"]

    epochs = int(epochs_override if epochs_override is not None else train_cfg["epochs"])
    batch_size = int(batch_size_override if batch_size_override is not None else train_cfg["batch_size"])
    grad_accum = int(train_cfg.get("grad_accum_steps", 1))
    num_workers = int(train_cfg.get("num_workers", 2)) if device.type == "cuda" else 0
    lr = float(train_cfg["learning_rate"])
    weight_decay = float(train_cfg["weight_decay"])
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    save_every = int(train_cfg.get("save_every_epochs", 5))

    window_frames = int(jepa_cfg.get("window_frames", 16))
    image_size = int(cfg["dataset"]["crop_size"])
    dual_view = model_name != "tv_jepa"

    train_ds = TrackletSSLDataset(
        manifest_path=manifest_path,
        sub_split="ssl_train",
        window_frames=window_frames,
        image_size=image_size,
        dual_view=dual_view,
        is_train=True,
        seed=int(cfg["project"].get("seed", 42)),
        cache_in_memory=cache_in_memory,
    )
    if len(train_ds) == 0:
        raise RuntimeError(f"No `ssl_train` tracklets found in {manifest_path}")

    val_ds = TrackletSSLDataset(
        manifest_path=manifest_path,
        sub_split="ssl_val",
        window_frames=window_frames,
        image_size=image_size,
        dual_view=dual_view,
        is_train=False,
        seed=int(cfg["project"].get("seed", 42)),
        cache_in_memory=cache_in_memory,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=min(batch_size, len(val_ds)),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )
        if len(val_ds) > 0
        else None
    )

    model = build_model(model_name, cfg, pretrained_override=pretrained_override).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    steps_per_epoch = min(len(train_loader), max_steps_per_epoch) if max_steps_per_epoch else len(train_loader)
    total_opt_steps = max(1, epochs * max(1, (steps_per_epoch + grad_accum - 1) // grad_accum))
    warmup_steps = max(0, int(0.1 * total_opt_steps))

    ckpt_root = (checkpoints_dir or Path(cfg["paths"]["checkpoints_dir"])) / model_name
    res_root = results_dir or Path(cfg["paths"]["results_dir"])
    res_root.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_score = float("inf")
    global_opt_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(train_loader):
            if max_steps_per_epoch is not None and batch_idx >= max_steps_per_epoch:
                break

            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = _compute_batch_loss(model, model_name, batch, device)
                scaled_loss = loss / grad_accum

            scaler.scale(scaled_loss).backward()
            running_loss += float(loss.item())
            n_batches += 1

            is_step_boundary = ((batch_idx + 1) % grad_accum == 0) or ((batch_idx + 1) == steps_per_epoch)
            if is_step_boundary:
                cur_lr = cosine_lr_with_warmup(
                    global_opt_step,
                    total_opt_steps,
                    base_lr=lr,
                    min_lr=1e-6,
                    warmup_steps=warmup_steps,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], grad_clip
                    )

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                if model_name == "tv_jepa":
                    assert isinstance(model, TVJEPA)
                    mom = cosine_ema_momentum(
                        global_opt_step,
                        total_opt_steps,
                        start=float(jepa_cfg["ema_momentum_start"]),
                        end=float(jepa_cfg["ema_momentum_end"]),
                    )
                    model.update_target_encoder(momentum=mom)

                global_opt_step += 1

        train_loss = running_loss / max(1, n_batches)
        val_loss = evaluate_ssl_loss(model, model_name, val_loader, device, use_amp)
        elapsed = round(time.perf_counter() - t0, 3)

        epoch_metrics = {
            "epoch": epoch,
            "ssl_train_loss": round(train_loss, 6),
            "ssl_val_loss": round(val_loss, 6) if val_loss is not None else None,
            "lr": round(optimizer.param_groups[0]["lr"], 8),
            "epoch_time_sec": elapsed,
        }
        history.append(epoch_metrics)

        score = val_loss if val_loss is not None else train_loss
        if score < best_score:
            best_score = score
            save_checkpoint(ckpt_root / "best.pt", model, optimizer, epoch, model_name, epoch_metrics, cfg)

        if epoch % save_every == 0 or epoch == epochs:
            save_checkpoint(ckpt_root / "last.pt", model, optimizer, epoch, model_name, epoch_metrics, cfg)

    summary = {
        "model_name": model_name,
        "device": str(device),
        "amp_enabled": use_amp,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "window_frames": window_frames,
        "image_size": image_size,
        "num_ssl_train_tracklets": len(train_ds),
        "num_ssl_val_tracklets": len(val_ds),
        "parameters": count_parameters(model),
        "best_loss": round(best_score, 6),
        "history": history,
    }

    log_path = res_root / f"training_history_{model_name}.json"
    with log_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-supervised training for TV-JEPA and baselines.")
    parser.add_argument("--model", required=True, choices=["tv_jepa", "resnet50_temporal", "r3d_18"])
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/train/manifest.json"))
    parser.add_argument("--checkpoints-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--cache", action="store_true")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    summary = train_ssl_model(
        model_name=args.model,
        manifest_path=args.manifest,
        cfg=cfg,
        checkpoints_dir=args.checkpoints_dir,
        results_dir=args.results_dir,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        max_steps_per_epoch=args.max_steps,
        pretrained_override=False if args.no_pretrained else None,
        device_str=args.device,
        cache_in_memory=args.cache,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
