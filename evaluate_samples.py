
from pathlib import Path
import pandas as pd

from src.config import SAMPLE_DIR, DEFAULT_COSINE_THRESHOLD
from src.extractor import FaceFeatureExtractor
from src.similarity import cosine_similarity
from src.evaluator import ModelEvaluator


def main():
    # 1. Load the labelled image pairs
    csv_path = SAMPLE_DIR / "evaluation_pairs.csv"

    if not csv_path.exists():
        print(f"Dataset file not found: {csv_path}")
        return

    pairs = pd.read_csv(csv_path)

    required_columns = {"image1", "image2", "label"}
    if not required_columns.issubset(pairs.columns):
        print("CSV must contain image1, image2 and label columns.")
        return

    if pairs.empty or not set(pairs["label"].unique()).issubset({0, 1}):
        print("CSV must contain image pairs with labels 0 or 1.")
        return

    print(f"Loaded {len(pairs)} image pairs.")

    # 2. Load the actual FaceNet feature extractor
    print("\nLoading FaceNet and MTCNN...")
    extractor = FaceFeatureExtractor()

    # 3. Extract each image embedding only once
    embedding_cache = {}

    def get_embedding(filename):
        if filename not in embedding_cache:
            image_path = SAMPLE_DIR / filename

            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")

            embedding, detection_info = extractor.extract_embedding(
                str(image_path)
            )

            if embedding is None:
                raise ValueError(
                    f"No face detected in {filename}. "
                    "Please check the image."
                )

            embedding_cache[filename] = embedding

        return embedding_cache[filename]

    # 4. Calculate actual cosine similarity for every pair
    y_true = []
    scores = []

    print("\nProcessing image pairs...\n")

    try:
        for index, row in pairs.iterrows():
            image1 = row["image1"]
            image2 = row["image2"]
            label = int(row["label"])

            embedding1 = get_embedding(image1)
            embedding2 = get_embedding(image2)

            score = cosine_similarity(embedding1, embedding2)
            prediction = int(score >= DEFAULT_COSINE_THRESHOLD)

            y_true.append(label)
            scores.append(score)

            print(f"Pair {index + 1}: {image1} vs {image2}")
            print(f"  Actual label: {label}")
            print(f"  Cosine similarity: {score:.4f}")
            print(f"  Predicted label: {prediction}")
            print()

    except (FileNotFoundError, ValueError) as error:
        print(f"\nEvaluation stopped: {error}")
        return

    # 5. Calculate evaluation metrics
    results = ModelEvaluator.evaluate(
        y_true=y_true,
        scores=scores,
        threshold=DEFAULT_COSINE_THRESHOLD,
        metric="cosine",
    )

    print("=" * 45)
    print("INITIAL FACE VERIFICATION EVALUATION")
    print("=" * 45)
    print(f"Threshold: {DEFAULT_COSINE_THRESHOLD}")
    print(f"Total pairs: {len(y_true)}")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"F1-score: {results['f1_score']:.4f}")
    print(f"ROC-AUC: {results['auc']:.4f}")
    print("\nConfusion Matrix:")
    print(results["confusion_matrix"])
    print("\nNote: These are preliminary results from only four pairs.")


if __name__ == "__main__":
    main()
