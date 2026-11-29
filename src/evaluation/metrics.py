"""Cross-camera Vehicle Re-Identification evaluation metrics (Rank-1, Rank-5, mAP)."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return x / norms


def compute_reid_metrics(
    query_embeddings: np.ndarray,
    query_ids: Sequence[int],
    query_cameras: Sequence[str],
    gallery_embeddings: np.ndarray,
    gallery_ids: Sequence[int],
    gallery_cameras: Sequence[str],
    exclude_same_camera: bool = True,
    ranks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float | int]:
    """Compute CMC (Rank-k) and mean Average Precision (mAP) for Re-ID.

    For each query, gallery items from the same camera are excluded when
    `exclude_same_camera=True` (standard cross-camera Re-ID protocol).
    """
    q_emb = _l2_normalize(np.asarray(query_embeddings, dtype=np.float32))
    g_emb = _l2_normalize(np.asarray(gallery_embeddings, dtype=np.float32))
    q_ids = np.asarray(query_ids, dtype=np.int64)
    g_ids = np.asarray(gallery_ids, dtype=np.int64)
    q_cams = np.asarray(query_cameras)
    g_cams = np.asarray(gallery_cameras)

    if q_emb.shape[0] == 0 or g_emb.shape[0] == 0:
        raise ValueError("Query and gallery embeddings must be non-empty.")

    # Cosine similarity matrix (Q, G)
    sim_matrix = q_emb @ g_emb.T

    max_rank = max(ranks)
    cmc_hits = {k: 0 for k in ranks}
    aps: list[float] = []
    valid_queries = 0
    skipped_queries = 0

    for i in range(q_emb.shape[0]):
        if exclude_same_camera:
            valid_mask = g_cams != q_cams[i]
        else:
            valid_mask = np.ones(g_emb.shape[0], dtype=bool)

        cand_sims = sim_matrix[i][valid_mask]
        cand_ids = g_ids[valid_mask]
        if cand_sims.size == 0:
            skipped_queries += 1
            continue

        order = np.argsort(-cand_sims, kind="mergesort")
        matches = (cand_ids[order] == q_ids[i]).astype(np.float64)
        num_rel = int(matches.sum())
        if num_rel == 0:
            skipped_queries += 1
            continue

        valid_queries += 1
        for k in ranks:
            top_k = min(k, matches.shape[0])
            if matches[:top_k].any():
                cmc_hits[k] += 1

        cum_rel = np.cumsum(matches)
        rank_positions = np.arange(1, matches.shape[0] + 1, dtype=np.float64)
        precisions = cum_rel / rank_positions
        ap = float((precisions * matches).sum() / num_rel)
        aps.append(ap)

    if valid_queries == 0:
        raise RuntimeError("No valid queries with cross-camera gallery matches were found.")

    results: dict[str, float | int] = {
        f"rank{k}": round(cmc_hits[k] / float(valid_queries), 6) for k in ranks
    }
    results["mAP"] = round(float(sum(aps) / len(aps)), 6)
    results["num_valid_queries"] = valid_queries
    results["num_skipped_queries"] = skipped_queries
    results["num_gallery"] = int(g_emb.shape[0])
    results["max_rank_evaluated"] = max_rank
    return results
