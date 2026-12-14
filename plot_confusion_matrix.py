
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Load test predictions
df = pd.read_csv(
    "data/evaluation/results/lfw_test_predictions.csv"
)

# Actual and predicted labels
y_true = df["actual_label"]
threshold = 0.405

y_pred = (
    df["cosine_similarity"] >= threshold
).astype(int)

# Calculate confusion matrix
cm = confusion_matrix(y_true, y_pred)

print("Confusion Matrix:")
print(cm)

# Plot heatmap
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Different Person", "Same Person"]
)

fig, ax = plt.subplots(figsize=(8, 6))

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)

plt.title("Confusion Matrix - FaceNet")
plt.tight_layout()

# Save graph
plt.savefig(
    "data/evaluation/results/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Confusion matrix saved successfully!")
