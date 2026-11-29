"""Cross-camera Re-ID evaluation metrics and 3-model benchmark runner."""

from src.evaluation.benchmark import TrackletEvalDataset, benchmark_models
from src.evaluation.metrics import compute_reid_metrics

__all__ = [
    "compute_reid_metrics",
    "TrackletEvalDataset",
    "benchmark_models",
]
