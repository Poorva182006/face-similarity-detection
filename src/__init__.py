"""Face Similarity Detection and Classification Package."""
from src.detector import FaceDetector
from src.extractor import FaceFeatureExtractor
from src.similarity import cosine_similarity, euclidean_distance, compute_similarity_metrics
from src.classifier import FaceSimilarityClassifier

__all__ = [
    "FaceDetector",
    "FaceFeatureExtractor",
    "cosine_similarity",
    "euclidean_distance",
    "compute_similarity_metrics",
    "FaceSimilarityClassifier",
]
