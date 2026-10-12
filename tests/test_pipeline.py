"""Unit and integration tests for Face Similarity pipeline."""
import sys
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.similarity import (
    cosine_similarity,
    euclidean_distance,
    compute_similarity_metrics,
)
from src.classifier import FaceSimilarityClassifier
from src.evaluator import ModelEvaluator


def test_similarity_metrics():
    # Identical vectors should have cosine_sim = 1.0, euclidean = 0.0
    v1 = np.array([0.5, 0.5, 0.5, 0.5])
    v2 = np.array([0.5, 0.5, 0.5, 0.5])
    metrics = compute_similarity_metrics(v1, v2)

    assert np.isclose(metrics["cosine_similarity"], 1.0, atol=1e-3)
    assert np.isclose(metrics["euclidean_distance"], 0.0, atol=1e-3)
    assert metrics["match_percentage"] == 100.0


def test_orthogonal_vectors():
    # Orthogonal vectors should have cosine_sim = 0.0
    v1 = np.array([1.0, 0.0])
    v2 = np.array([0.0, 1.0])
    sim = cosine_similarity(v1, v2)
    assert np.isclose(sim, 0.0, atol=1e-3)


def test_classifier_embeddings():
    classifier = FaceSimilarityClassifier(cosine_threshold=0.68)
    v1 = np.random.randn(512)
    v1 /= np.linalg.norm(v1)

    # Identical vector -> Same Person
    res_same = classifier.classify_embeddings(v1, v1)
    assert res_same["is_match"] is True
    assert res_same["prediction"] == "Same Person"

    # Opposite vector -> Different Person
    res_diff = classifier.classify_embeddings(v1, -v1)
    assert res_diff["is_match"] is False
    assert res_diff["prediction"] == "Different Person"


def test_evaluator_metrics():
    y_true = [1, 1, 0, 0]
    scores = [0.90, 0.85, 0.30, 0.20]
    eval_res = ModelEvaluator.evaluate(y_true, scores, threshold=0.68, metric="cosine")

    assert eval_res["accuracy"] == 1.0
    assert eval_res["precision"] == 1.0
    assert eval_res["recall"] == 1.0
    assert eval_res["f1_score"] == 1.0


if __name__ == "__main__":
    print("Running pipeline unit tests...")
    test_similarity_metrics()
    print("[OK] test_similarity_metrics passed")
    test_orthogonal_vectors()
    print("[OK] test_orthogonal_vectors passed")
    test_classifier_embeddings()
    print("[OK] test_classifier_embeddings passed")
    test_evaluator_metrics()
    print("[OK] test_evaluator_metrics passed")
    print("\nAll unit tests passed successfully!")
