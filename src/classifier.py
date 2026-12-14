
"""Face similarity classification and verification module."""
from typing import Dict, Any, Optional, Union
import numpy as np
from PIL import Image

from src.config import DEFAULT_COSINE_THRESHOLD, DEFAULT_EUCLIDEAN_THRESHOLD
from src.extractor import FaceFeatureExtractor
from src.similarity import compute_similarity_metrics, cosine_similarity


class FaceSimilarityClassifier:
    """Classifies facial pairs into 'Same Person' or 'Different Person'."""

    def __init__(
        self,
        cosine_threshold: float = DEFAULT_COSINE_THRESHOLD,
        euclidean_threshold: float = DEFAULT_EUCLIDEAN_THRESHOLD,
        extractor: Optional[FaceFeatureExtractor] = None,
    ):
        self.cosine_threshold = cosine_threshold
        self.euclidean_threshold = euclidean_threshold
        self._extractor = extractor

    @property
    def extractor(self) -> FaceFeatureExtractor:
        """Lazy load feature extractor to conserve resources until needed."""
        if self._extractor is None:
            self._extractor = FaceFeatureExtractor()
        return self._extractor

    def classify_embeddings(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray,
        threshold: Optional[float] = None,
        metric: str = "cosine",
    ) -> Dict[str, Any]:
        """
        Classifies two embeddings as Same Person or Different Person.

        Args:
            embedding1: 512-D numpy vector
            embedding2: 512-D numpy vector
            threshold: Custom threshold (default uses configured threshold)
            metric: 'cosine' (higher is more similar) or 'euclidean' (lower is closer)

        Returns:
            Dict containing classification label, is_match (bool), similarity score,
            threshold used, confidence, and metric summary.
        """
        metrics = compute_similarity_metrics(embedding1, embedding2)

        if metric == "cosine":
            thresh = threshold if threshold is not None else self.cosine_threshold
            score = metrics["cosine_similarity"]
            is_match = bool(score >= thresh)
            # Confidence based on distance from decision boundary
            margin = abs(score - thresh)
            confidence = min(1.0, margin / 0.35)
        elif metric == "euclidean":
            thresh = threshold if threshold is not None else self.euclidean_threshold
            score = metrics["euclidean_distance"]
            is_match = bool(score <= thresh)
            margin = abs(thresh - score)
            confidence = min(1.0, margin / 0.5)
        else:
            raise ValueError(f"Unknown metric '{metric}'. Expected 'cosine' or 'euclidean'.")

        label = "Same Person" if is_match else "Different Person"

        return {
            "prediction": label,
            "is_match": is_match,
            "score": score,
            "threshold": thresh,
            "metric": metric,
            "confidence": round(confidence * 100.0, 1),  # Percentage confidence
            "metrics": metrics,
        }

    def verify_image_pair(
        self,
        image1: Union[str, np.ndarray, Image.Image],
        image2: Union[str, np.ndarray, Image.Image],
        threshold: Optional[float] = None,
        metric: str = "cosine",
    ) -> Dict[str, Any]:
        """
        End-to-end verification of two facial images.

        Returns:
            Dict containing success flag, classification results, and detection metadata.
        """
        emb1, info1 = self.extractor.extract_embedding(image1)
        emb2, info2 = self.extractor.extract_embedding(image2)

        if emb1 is None or emb2 is None:
            failed_targets = []
            if emb1 is None:
                failed_targets.append("Image 1")
            if emb2 is None:
                failed_targets.append("Image 2")

            return {
                "success": False,
                "error": f"Face detection failed in: {', '.join(failed_targets)}. Ensure faces are clear and visible.",
                "image1_detected": emb1 is not None,
                "image2_detected": emb2 is not None,
                "detection_info": {"image1": info1, "image2": info2},
            }

        classification = self.classify_embeddings(
            emb1, emb2, threshold=threshold, metric=metric
        )

        return {
            "success": True,
            "error": None,
            "prediction": classification["prediction"],
            "is_match": classification["is_match"],
            "score": classification["score"],
            "threshold": classification["threshold"],
            "confidence": classification["confidence"],
            "metrics": classification["metrics"],
            "detection_info": {"image1": info1, "image2": info2},
        }

