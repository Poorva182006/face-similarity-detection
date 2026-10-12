"""Evaluation and benchmark module for face similarity verification."""
from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
    confusion_matrix,
)

from src.similarity import cosine_similarity, euclidean_distance


class ModelEvaluator:
    """Evaluates face verification performance across pairs of facial embeddings."""

    @staticmethod
    def compute_pair_similarities(
        embeddings1: List[np.ndarray],
        embeddings2: List[np.ndarray],
        metric: str = "cosine",
    ) -> np.ndarray:
        """Computes similarity/distance score for lists of paired embeddings."""
        scores = []
        for e1, e2 in zip(embeddings1, embeddings2):
            if metric == "cosine":
                s = cosine_similarity(e1, e2)
            elif metric == "euclidean":
                s = euclidean_distance(e1, e2)
            else:
                raise ValueError(f"Unknown metric '{metric}'")
            scores.append(s)
        return np.array(scores)

    @classmethod
    def find_optimal_threshold(
        cls,
        y_true: np.ndarray,
        scores: np.ndarray,
        metric: str = "cosine",
        num_thresholds: int = 200,
    ) -> Tuple[float, float]:
        """
        Finds the threshold that maximizes classification accuracy.

        Args:
            y_true: Binary array (1 for same person, 0 for different person)
            scores: Array of similarity or distance scores
            metric: 'cosine' or 'euclidean'

        Returns:
            best_threshold, best_accuracy
        """
        min_score, max_score = float(np.min(scores)), float(np.max(scores))
        threshold_candidates = np.linspace(min_score, max_score, num_thresholds)

        best_acc = 0.0
        best_thresh = threshold_candidates[0]

        for thresh in threshold_candidates:
            if metric == "cosine":
                y_pred = (scores >= thresh).astype(int)
            else:
                y_pred = (scores <= thresh).astype(int)

            acc = accuracy_score(y_true, y_pred)
            if acc > best_acc:
                best_acc = acc
                best_thresh = float(thresh)

        return best_thresh, best_acc

    @classmethod
    def evaluate(
        cls,
        y_true: List[int],
        scores: List[float],
        threshold: float,
        metric: str = "cosine",
    ) -> Dict[str, Any]:
        """
        Computes standard classification metrics and confusion matrix.

        Args:
            y_true: 1 for Same Person (positive), 0 for Different Person (negative)
            scores: Verification scores
            threshold: Decision boundary
            metric: 'cosine' or 'euclidean'

        Returns:
            Dictionary with accuracy, precision, recall, f1, auc, confusion matrix.
        """
        y_true_arr = np.array(y_true, dtype=int)
        scores_arr = np.array(scores, dtype=float)

        if metric == "cosine":
            y_pred = (scores_arr >= threshold).astype(int)
            roc_scores = scores_arr  # Higher score = more likely positive
        else:
            y_pred = (scores_arr <= threshold).astype(int)
            roc_scores = -scores_arr  # Invert distance for ROC-AUC

        acc = float(accuracy_score(y_true_arr, y_pred))
        prec = float(precision_score(y_true_arr, y_pred, zero_division=0))
        rec = float(recall_score(y_true_arr, y_pred, zero_division=0))
        f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))

        # ROC Curve & AUC
        try:
            auc = float(roc_auc_score(y_true_arr, roc_scores))
            fpr, tpr, roc_threshs = roc_curve(y_true_arr, roc_scores)
            roc_data = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
            }
        except Exception:
            auc = 0.0
            roc_data = {"fpr": [], "tpr": []}

        cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
        # [[TN, FP], [FN, TP]]
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

        return {
            "threshold": threshold,
            "metric": metric,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "auc": round(auc, 4),
            "confusion_matrix": {
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
            },
            "roc_curve": roc_data,
        }
