
import pandas as pd
import tensorflow as tf
import numpy as np
import json
import os

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# SETTINGS
# =========================

VAL_DIR = "dataset/val"
MODEL_PATH = "model/plant_disease_model_mobilenet.keras"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# =========================
# LOAD MODEL
# =========================

print("Loading trained model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

# =========================
# LOAD CLASS NAMES
# =========================

with open("model/class_names_mobilenet.json", "r") as f:
    class_names = json.load(f)

print("\nNumber of classes:", len(class_names))

# =========================
# LOAD VALIDATION DATA
# =========================

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

if val_ds.class_names != class_names:
    raise ValueError(
        "Class names/order mismatch between model and validation dataset!"
    )

print("Validation dataset loaded successfully!")

# =========================
# PREDICTIONS
# =========================

print("\nGenerating predictions...")

y_true = []
y_pred = []
wrong_predictions = []

image_paths = val_ds.file_paths

for images, labels in val_ds:

    predictions = model.predict(images, verbose=0)

    predicted_classes = np.argmax(predictions, axis=1)
    confidence_scores = np.max(predictions, axis=1)

    actual_classes = labels.numpy()

    batch_start = len(y_true)

    y_true.extend(actual_classes)
    y_pred.extend(predicted_classes)

    for i, (actual, predicted) in enumerate(
        zip(actual_classes, predicted_classes)
    ):

        if actual != predicted:

            image_path = image_paths[batch_start + i]

            wrong_predictions.append({
                "filename": os.path.basename(image_path),
                "image_path": image_path,
                "actual_label": class_names[int(actual)],
                "predicted_label": class_names[int(predicted)],
                "confidence": round(
                    float(confidence_scores[i]), 4
                )
            })

# =========================
# CREATE RESULTS FOLDER
# =========================

os.makedirs("results", exist_ok=True)

# =========================
# SAVE WRONG PREDICTIONS
# =========================

wrong_df = pd.DataFrame(wrong_predictions)

wrong_df.to_csv(
    "results/wrong_predictions.csv",
    index=False
)

print("\nWrong predictions:", len(wrong_predictions))

# =========================
# MODEL PERFORMANCE METRICS
# =========================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\n================================")
print("MODEL PERFORMANCE")
print("================================")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")

# =========================
# CLASSIFICATION REPORT
# =========================

report = classification_report(
    y_true,
    y_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

with open("results/classification_report.txt", "w") as f:

    f.write("PLANTAI MODEL EVALUATION RESULTS\n\n")

    f.write(f"Validation Images: {len(y_true)}\n")
    f.write(f"Accuracy: {accuracy * 100:.2f}%\n")
    f.write(f"Precision: {precision * 100:.2f}%\n")
    f.write(f"Recall: {recall * 100:.2f}%\n")
    f.write(f"F1-Score: {f1 * 100:.2f}%\n\n")

    f.write(report)

# =========================
# CONFUSION MATRIX
# =========================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(len(class_names))
)

plt.figure(figsize=(18, 15))

sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    annot=False,
    fmt="d"
)

plt.title("PlantAI - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks(rotation=90, fontsize=7)
plt.yticks(rotation=0, fontsize=7)

plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =========================
# TOP 10 DISEASE CONFUSIONS
# =========================

errors = cm.copy()
np.fill_diagonal(errors, 0)

top_indices = np.argsort(errors.ravel())[::-1]

print("\n===== TOP 10 DISEASE CONFUSIONS =====")

shown = 0

for idx in top_indices:

    actual_idx, predicted_idx = np.unravel_index(
        idx, errors.shape
    )

    count = errors[actual_idx, predicted_idx]

    if count == 0:
        break

    total_actual = cm[actual_idx].sum()

    percentage = (
        count / total_actual * 100
        if total_actual else 0
    )

    print(
        f"Actual: {class_names[actual_idx]} | "
        f"Predicted: {class_names[predicted_idx]} | "
        f"Wrong predictions: {count} "
        f"({percentage:.2f}%)"
    )

    shown += 1

    if shown == 10:
        break

# =========================
# SAVE METRICS SUMMARY
# =========================

metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score"
    ],
    "Value (%)": [
        accuracy * 100,
        precision * 100,
        recall * 100,
        f1 * 100
    ]
})

metrics.to_csv(
    "results/model_metrics.csv",
    index=False
)

# =========================
# COMPLETED
# =========================

print("\n================================")
print("EVALUATION COMPLETED!")
print("================================")

print("\nFiles saved in results folder:")
print("1. classification_report.txt")
print("2. confusion_matrix.png")
print("3. wrong_predictions.csv")
print("4. model_metrics.csv")
