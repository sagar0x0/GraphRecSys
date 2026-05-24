from __future__ import annotations

import numpy as np


def scalarize(
    p_click: np.ndarray,
    e_value: np.ndarray,
    w_engagement: float = 0.6,
    w_revenue: float = 0.4,
) -> np.ndarray:
    """
    score_i = w_engagement * p_click_i
            + w_revenue * log(1 + e_value_i)
    """
    p_click = np.asarray(p_click, dtype="float32")
    e_value = np.asarray(e_value, dtype="float32")
    if p_click.shape != e_value.shape:
        raise ValueError("p_click and e_value must have matching shapes")
    return w_engagement * p_click + w_revenue * np.log1p(e_value)


def _cosine_matrix(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-12)
    normalized = vectors / norms
    return normalized @ normalized.T


def mmr_rerank(
    item_ids: np.ndarray,
    item_embeddings: np.ndarray,
    scores: np.ndarray,
    top_n: int = 10,
    lambda_diversity: float = 0.3,
) -> list[int]:
    """
    Maximal Marginal Relevance diversity reranking.
    """
    item_ids = np.asarray(item_ids)
    scores = np.asarray(scores, dtype="float32")
    if len(item_ids) == 0:
        return []
    top_n = min(top_n, len(item_ids))
    similarity = _cosine_matrix(np.asarray(item_embeddings, dtype="float32"))
    selected: list[int] = []
    remaining = list(range(len(item_ids)))
    while len(selected) < top_n and remaining:
        best_idx = None
        best_score = -np.inf
        for idx in remaining:
            diversity_penalty = max(similarity[idx, selected]) if selected else 0.0
            mmr_score = lambda_diversity * scores[idx] - (1 - lambda_diversity) * diversity_penalty
            if mmr_score > best_score:
                best_score = float(mmr_score)
                best_idx = idx
        selected.append(int(best_idx))
        remaining.remove(int(best_idx))
    return [int(item_ids[idx]) for idx in selected]

