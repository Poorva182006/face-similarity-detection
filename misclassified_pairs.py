
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

# Paths
CSV_PATH = "data/evaluation/results/lfw_test_predictions.csv"
IMAGE_DIR = Path("data/evaluation/lfw/lfw/lfw")

THRESHOLD = 0.405

# Load predictions
df = pd.read_csv(CSV_PATH)

# Calculate predicted labels
df["predicted_label"] = (
    df["cosine_similarity"] >= THRESHOLD
).astype(int)

# Separate errors
false_negatives = df[
    (df["actual_label"] == 1) &
    (df["predicted_label"] == 0)
].head(5)

false_positives = df[
    (df["actual_label"] == 0) &
    (df["predicted_label"] == 1)
].head(5)

# Combine selected pairs
errors = pd.concat([false_negatives, false_positives])

# Display images
fig, axes = plt.subplots(10, 2, figsize=(10, 25))

for i, (_, row) in enumerate(errors.iterrows()):

    img1_path = IMAGE_DIR / row["image1"].rsplit("_", 1)[0] / row["image1"]
    img2_path = IMAGE_DIR / row["image2"].rsplit("_", 1)[0] / row["image2"]

    img1 = Image.open(img1_path).convert("RGB")
    img2 = Image.open(img2_path).convert("RGB")

    axes[i, 0].imshow(img1)
    axes[i, 0].set_title(row["image1"])
    axes[i, 0].axis("off")

    axes[i, 1].imshow(img2)
    axes[i, 1].set_title(row["image2"])
    axes[i, 1].axis("off")

    error_type = (
        "False Negative"
        if row["actual_label"] == 1
        else "False Positive"
    )

    fig.text(
        0.5, 0.985 - i * 0.095,
        f"{error_type} | Similarity: {row['cosine_similarity']:.3f}",
        ha="center",
        fontsize=10
    )

plt.tight_layout()
plt.show()
