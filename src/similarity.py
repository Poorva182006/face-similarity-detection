
"""Similarity computation module for facial embeddings."""

from typing import Dict
import numpy as np


def cosine_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """Compute cosine similarity between two face embeddings."""

    e1 = np.asarray(embedding1, dtype=np.float32).flatten()
    e2 = np.asarray(embedding2, dtype=np.float32).flatten()

    norm1 = np.linalg.norm(e1)
    norm2 = np.linalg.norm(e2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    dot = np.dot(e1, e2)
    return float(np.clip(dot / (norm1 * norm2), -1.0, 1.0))


def euclidean_distance(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """Compute Euclidean distance between normalized embeddings."""

    e1 = np.asarray(embedding1, dtype=np.float32).flatten()
    e2 = np.asarray(embedding2, dtype=np.float32).flatten()

    norm1 = np.linalg.norm(e1)
    norm2 = np.linalg.norm(e2)

    if norm1 > 0:
        e1 = e1 / norm1
    if norm2 > 0:
        e2 = e2 / norm2

    return float(np.linalg.norm(e1 - e2))


def compute_similarity_metrics(
    embedding1: np.ndarray, embedding2: np.ndarray
) -> Dict[str, float]:
    """Compute similarity and distance metrics for two face embeddings."""

    cos_sim = cosine_similarity(embedding1, embedding2)
    cos_dist = 1.0 - cos_sim
    euc_dist = euclidean_distance(embedding1, embedding2)

    # Heuristic display score; NOT a calibrated probability.
    if cos_sim < 0.65:
        match_pct = max(0.0, (cos_sim / 0.65) * 50.0)
    else:
        match_pct = min(100.0, 50.0 + ((cos_sim - 0.65) / 0.25) * 50.0)

    return {
        "cosine_similarity": round(cos_sim, 4),
        "cosine_distance": round(cos_dist, 4),
        "euclidean_distance": round(euc_dist, 4),
        "match_percentage": round(match_pct, 2),
    }
