
"""Evaluate FaceNet face verification on the LFW dataset."""

from pathlib import Path
import json
import csv

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from src.extractor import FaceFeatureExtractor
from src.similarity import cosine_similarity


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

LFW_DIR = BASE_DIR / "data" / "evaluation" / "lfw" / "lfw" / "lfw"

TRAIN_FILE = BASE_DIR / "data" / "evaluation" / "lfw" / "pairsDevTrain.txt"
TEST_FILE = BASE_DIR / "data" / "evaluation" / "lfw" / "pairsDevTest.txt"

OUTPUT_DIR = BASE_DIR / "data" / "evaluation" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# READ LFW PAIR FILE
# --------------------------------------------------

def read_lfw_pairs(file_path):
    """Read official LFW positive and negative pair definitions."""

    with open(file_path, "r") as file:
        lines = [line.strip() for line in file if line.strip()]

    number = int(lines[0])
    pair_lines = lines[1:]

    if len(pair_lines) != 2 * number:
        raise ValueError(
            f"Expected {2 * number} pairs, found {len(pair_lines)}"
        )

    pairs = []

    # First half: same-person pairs
    for line in pair_lines[:number]:
        parts = line.split()

        if len(parts) != 3:
            raise ValueError(f"Invalid positive pair: {line}")

        name, image1, image2 = parts

        path1 = LFW_DIR / name / f"{name}_{int(image1):04d}.jpg"
        path2 = LFW_DIR / name / f"{name}_{int(image2):04d}.jpg"

        pairs.append((path1, path2, 1))

    # Second half: different-person pairs
    for line in pair_lines[number:]:
        parts = line.split()

        if len(parts) != 4:
            raise ValueError(f"Invalid negative pair: {line}")

        name1, image1, name2, image2 = parts

        path1 = LFW_DIR / name1 / f"{name1}_{int(image1):04d}.jpg"
        path2 = LFW_DIR / name2 / f"{name2}_{int(image2):04d}.jpg"

        pairs.append((path1, path2, 0))

    return pairs


# --------------------------------------------------
# EXTRACT AND CACHE EMBEDDINGS
# --------------------------------------------------

def evaluate_pairs(pairs, extractor):
    """Extract embeddings and calculate cosine similarity."""

    embedding_cache = {}

    y_true = []
    scores = []
    records = []

    failed_images = set()

    def get_embedding(image_path):
        key = str(image_path)

        if key in embedding_cache:
            return embedding_cache[key]

        if not image_path.exists():
            failed_images.add(key)
            embedding_cache[key] = None
            return None

        try:
            embedding, _ = extractor.extract_embedding(str(image_path))
            embedding_cache[key] = embedding

            if embedding is None:
                failed_images.add(key)

            return embedding

        except Exception as error:
            print(f"\nError processing {image_path.name}: {error}")
            failed_images.add(key)
            embedding_cache[key] = None
            return None

    total = len(pairs)

    for index, (path1, path2, label) in enumerate(pairs, start=1):

        emb1 = get_embedding(path1)
        emb2 = get_embedding(path2)

        if emb1 is None or emb2 is None:
            continue

        score = cosine_similarity(emb1, emb2)

        y_true.append(label)
        scores.append(score)

        records.append({
            "image1": path1.name,
            "image2": path2.name,
            "actual_label": label,
            "cosine_similarity": score,
        })

        if index % 50 == 0 or index == total:
            print(f"Processed {index}/{total} pairs")

    print(f"Unique failed images: {len(failed_images)}")

    return np.array(y_true), np.array(scores), records


# --------------------------------------------------
# FIND BEST THRESHOLD ON TRAINING DATA
# --------------------------------------------------

def find_best_threshold(y_true, scores):
    """Select threshold that maximizes training accuracy."""

    candidates = np.linspace(-1.0, 1.0, 2001)

    best_threshold = 0.65
    best_accuracy = -1.0

    for threshold in candidates:
        predictions = (scores >= threshold).astype(int)
        accuracy = accuracy_score(y_true, predictions)

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = float(threshold)

    return best_threshold, best_accuracy


# --------------------------------------------------
# FINAL TEST EVALUATION
# --------------------------------------------------

def calculate_metrics(y_true, scores, threshold):
    """Calculate verification metrics on held-out test pairs."""

    predictions = (scores >= threshold).astype(int)

    accuracy = accuracy_score(y_true, predictions)
    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    f1 = f1_score(y_true, predictions, zero_division=0)
    auc = roc_auc_score(y_true, scores)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    far = fp / (fp + tn) if (fp + tn) else 0.0
    frr = fn / (fn + tp) if (fn + tp) else 0.0

    return {
        "threshold": threshold,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(auc),
        "false_acceptance_rate": float(far),
        "false_rejection_rate": float(frr),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

def save_results(records, metrics):
    csv_path = OUTPUT_DIR / "lfw_test_predictions.csv"
    json_path = OUTPUT_DIR / "lfw_test_metrics.json"

    if records:
        with open(csv_path, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)

    with open(json_path, "w") as file:
        json.dump(metrics, file, indent=4)

    print(f"\nPredictions saved to: {csv_path}")
    print(f"Metrics saved to: {json_path}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("FACENET - LFW FACE VERIFICATION EVALUATION")
    print("=" * 55)

    print("\nLoading FaceNet model...")
    extractor = FaceFeatureExtractor()

    print("\nReading training pairs...")
    train_pairs = read_lfw_pairs(TRAIN_FILE)

    print(f"Training pairs: {len(train_pairs)}")

    print("\nEvaluating training pairs...")
    y_train, train_scores, _ = evaluate_pairs(train_pairs, extractor)

    if len(y_train) == 0 or len(np.unique(y_train)) < 2:
        raise RuntimeError("Insufficient valid training pairs.")

    threshold, train_accuracy = find_best_threshold(
        y_train, train_scores
    )

    print("\nTRAINING RESULTS")
    print(f"Valid training pairs: {len(y_train)}")
    print(f"Selected threshold: {threshold:.4f}")
    print(f"Training accuracy: {train_accuracy * 100:.2f}%")

    print("\nReading test pairs...")
    test_pairs = read_lfw_pairs(TEST_FILE)

    print(f"Test pairs: {len(test_pairs)}")

    print("\nEvaluating test pairs...")
    y_test, test_scores, records = evaluate_pairs(test_pairs, extractor)

    if len(y_test) == 0 or len(np.unique(y_test)) < 2:
        raise RuntimeError("Insufficient valid test pairs.")

    metrics = calculate_metrics(y_test, test_scores, threshold)

    metrics["training_accuracy"] = float(train_accuracy)
    metrics["valid_training_pairs"] = int(len(y_train))
    metrics["valid_test_pairs"] = int(len(y_test))
    metrics["test_pairs_skipped"] = int(len(test_pairs) - len(y_test))

    print("\n" + "=" * 55)
    print("FINAL LFW TEST RESULTS")
    print("=" * 55)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    save_results(records, metrics)

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
