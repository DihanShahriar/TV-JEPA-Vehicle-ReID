"""Self-supervised loss functions and learning-rate schedules."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Symmetric NT-Xent (InfoNCE) contrastive loss on L2-normalized `(B, D)` views."""
    bsz = z1.shape[0]
    if bsz < 2:
        # Fallback alignment loss when batch_size == 1 (e.g. edge-case last batch)
        return (1.0 - (z1 * z2).sum(dim=-1)).mean()

    z1 = F.normalize(z1.float(), p=2, dim=-1)
    z2 = F.normalize(z2.float(), p=2, dim=-1)
    reps = torch.cat([z1, z2], dim=0)  # (2B, D)

    with torch.amp.autocast("cuda", enabled=False):
        sim = torch.matmul(reps.float(), reps.float().T) / temperature
        mask = torch.eye(2 * bsz, dtype=torch.bool, device=sim.device)
        sim = sim.masked_fill(mask, torch.finfo(sim.dtype).min)

        targets = torch.cat(
            [
                torch.arange(bsz, 2 * bsz, device=sim.device),
                torch.arange(0, bsz, device=sim.device),
            ],
            dim=0,
        )
        return F.cross_entropy(sim, targets)


def cosine_lr_with_warmup(
    step: int,
    total_steps: int,
    base_lr: float,
    min_lr: float = 1e-6,
    warmup_steps: int = 0,
) -> float:
    """Compute cosine-annealed learning rate with linear warmup."""
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / float(denom)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
