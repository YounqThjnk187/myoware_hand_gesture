"""Evaluate a trusted model on held-out inputs in training feature order."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    f1_score, classification_report, ConfusionMatrixDisplay)

import joblib

MODEL_PATH = "gesture_model_eval_only.joblib"
GESTURE_LABELS = [0, 1, 2, 3, 4]
GESTURE_NAMES = ["Fist", "Thumb", "Rest", "Finger", "Middle+ring"]

# Load only trusted Joblib files.
bundle = joblib.load(MODEL_PATH)
model = bundle["model"] if isinstance(bundle, dict) else bundle
if not callable(getattr(model, "predict", None)):
    raise TypeError("The loaded model must support predict().")

X_test = pd.read_csv("X_test.csv")
y_test = pd.read_csv("y_test.csv").iloc[:, 0]
if hasattr(model, "feature_names_in_"):
    X_test = X_test.loc[:, model.feature_names_in_]
else:
    X_test = X_test.to_numpy()  # must already be in training order
if len(X_test) != len(y_test):
    raise ValueError("X_test and y_test have different row counts.")
if hasattr(model, "n_features_in_") and X_test.shape[1] != model.n_features_in_:
    raise ValueError("Unexpected number of input features.")
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Balanced accuracy:", balanced_accuracy_score(y_test, y_pred))
print("Macro F1:", f1_score(y_test, y_pred, average="macro", zero_division=0))
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=GESTURE_LABELS,
    target_names=GESTURE_NAMES,
    zero_division=0,
))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, labels=GESTURE_LABELS, display_labels=GESTURE_NAMES, cmap="Blues"
)
plt.title("Gesture Recognition - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.close()

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=GESTURE_LABELS,
    display_labels=GESTURE_NAMES,
    cmap="Blues",
    normalize="true",
    values_format=".2f",
)
plt.title("Gesture Recognition - Normalized Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix_properties.png", dpi=300)
plt.close()
