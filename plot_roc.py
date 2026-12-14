
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

# Load test predictions
df = pd.read_csv(
    "data/evaluation/results/lfw_test_predictions.csv"
)

# Actual labels and similarity scores
y_true = df["actual_label"]
y_scores = df["cosine_similarity"]

# Calculate ROC values
fpr, tpr, thresholds = roc_curve(y_true, y_scores)

# Calculate AUC
auc = roc_auc_score(y_true, y_scores)

# Our selected threshold
selected_threshold = 0.405

# Find its operating point
idx = abs(thresholds - selected_threshold).argmin()

# Plot ROC curve
plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"FaceNet (AUC = {auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.scatter(
    fpr[idx],
    tpr[idx],
    color="red",
    label=f"Threshold = {selected_threshold}"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Face Similarity Detection")
plt.legend()
plt.grid(True)

plt.savefig(
    "data/evaluation/results/roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("ROC-AUC:", round(auc, 4))
print("ROC curve saved successfully!")
