"""Similarity computation module for facial embeddings."""
from typing import Dict, Union
import numpy as np


def cosine_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """
    Computes cosine similarity between two 1D or 2D embeddings.
    Returns float in range [-1.0, 1.0], where 1.0 indicates identical directions.
    """
    e1 = np.asarray(embedding1, dtype=np.float32).flatten()
    e2 = np.asarray(embedding2, dtype=np.float32).flatten()

    norm1 = np.linalg.norm(e1)
    norm2 = np.linalg.norm(e2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    dot = np.dot(e1, e2)
    return float(np.clip(dot / (norm1 * norm2), -1.0, 1.0))


def euclidean_distance(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """
    Computes Euclidean (L2) distance between two embeddings.
    For L2-normalized embeddings, range is [0.0, 2.0].
    Lower values indicate closer match.
    """
    e1 = np.asarray(embedding1, dtype=np.float32).flatten()
    e2 = np.asarray(embedding2, dtype=np.float32).flatten()

    # Ensure normalized for consistent comparison
    norm1 = np.linalg.norm(e1)
    norm2 = np.linalg.norm(e2)
    if norm1 > 0:
        e1 = e1 / norm1
    if norm2 > 0:
        e2 = e2 / norm2

    dist = np.linalg.norm(e1 - e2)
    return float(dist)


def compute_similarity_metrics(
    embedding1: np.ndarray, embedding2: np.ndarray
) -> Dict[str, float]:
    """
    Computes a comprehensive set of similarity and distance metrics.

    Returns:
        Dict with 'cosine_similarity', 'cosine_distance', 'euclidean_distance',
        and an intuitive 'match_percentage' (0 - 100%).
    """
    cos_sim = cosine_similarity(embedding1, embedding2)
    cos_dist = float(1.0 - cos_sim)
    euc_dist = euclidean_distance(embedding1, embedding2)

    # Convert cosine similarity to intuitive match percentage [0, 100]
    # Faces typically range between 0.2 (different) to 0.95 (same)
    # Scaled sigmoid/linear clamp for intuitive presentation
    match_pct = max(0.0, min(100.0, ((cos_sim + 1.0) / 2.0) * 100.0))

    return {
        "cosine_similarity": round(cos_sim, 4),
        "cosine_distance": round(cos_dist, 4),
        "euclidean_distance": round(euc_dist, 4),
        "match_percentage": round(match_pct, 2),
    }
