"""Synthetic prediction smoke test, not a real gesture test."""
import numpy as np
import pandas as pd

import joblib

MODEL_PATH = "gesture_model.joblib"

# Load only trusted Joblib files.
bundle = joblib.load(MODEL_PATH)
model = bundle["model"] if isinstance(bundle, dict) else bundle
if not callable(getattr(model, "predict", None)):
    raise TypeError("The loaded model must support predict().")

n_features = model.n_features_in_
rng = np.random.default_rng(42)
X = rng.random((1, n_features))
if hasattr(model, "feature_names_in_"):
    X = pd.DataFrame(X, columns=model.feature_names_in_)

prediction = model.predict(X)
print("Input shape:", X.shape)
print("Predicted gesture:", prediction[0])
if callable(getattr(model, "predict_proba", None)):
    probabilities = model.predict_proba(X)[0]
    print("\nClass probabilities:")
    for label, prob in zip(model.classes_, probabilities):
        print(f"Class {label}: {prob:.2%}")
