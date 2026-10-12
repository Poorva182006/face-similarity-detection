"""Quick CLI pair verification demo script."""
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.classifier import FaceSimilarityClassifier


def main():
    if len(sys.argv) < 3:
        print("Usage: python demo_verify.py <path_to_image1> <path_to_image2> [threshold]")
        print("Example: python demo_verify.py data/samples/person1_a.jpg data/samples/person1_b.jpg 0.68")
        sys.exit(1)

    img1_path = sys.argv[1]
    img2_path = sys.argv[2]
    threshold = float(sys.argv[3]) if len(sys.argv) > 3 else None

    print(f"Comparing images:\n  [1] {img1_path}\n  [2] {img2_path}")

    classifier = FaceSimilarityClassifier()
    result = classifier.verify_image_pair(img1_path, img2_path, threshold=threshold)

    if not result["success"]:
        print(f"[!] Error: {result['error']}")
        sys.exit(1)

    print("\n" + "=" * 50)
    print(f"  VERDICT:     {result['prediction'].upper()}")
    print(f"  CONFIDENCE:  {result['confidence']}%")
    print(f"  COSINE SIM:  {result['metrics']['cosine_similarity']}")
    print(f"  EUCLIDEAN:   {result['metrics']['euclidean_distance']}")
    print(f"  EST. MATCH:  {result['metrics']['match_percentage']}%")
    print("=" * 50)


if __name__ == "__main__":
    main()
