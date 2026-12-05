"""Inspect a trusted model without assuming its storage format."""
import joblib
import sklearn
import os
import platform
import time

MODEL_PATH = "gesture_model.joblib"
print("===== SYSTEM INFORMATION =====")
print("Architecture:", platform.machine())
print("Python:", platform.python_version())
print("Scikit-learn:", sklearn.__version__)
start = time.perf_counter()
bundle = joblib.load(MODEL_PATH)
model = bundle["model"] if isinstance(bundle, dict) else bundle
load_time = (time.perf_counter() - start) * 1000
if not callable(getattr(model, "predict", None)):
    raise TypeError("The loaded model must support predict().")
print("\n===== MODEL INFORMATION =====")
print("Storage format:", "bundle" if isinstance(bundle, dict) else "estimator")
print("Model type:", type(model).__name__)
print("Model file size (MiB):", os.path.getsize(MODEL_PATH) / 1024**2)
print("Load time (ms):", load_time)
if isinstance(bundle, dict):
    print("Bundle keys:", list(bundle.keys()))
print("\n===== INPUT INFORMATION =====")
print("Number of features:", getattr(model, "n_features_in_", "Unknown"))
print("Feature names:", getattr(model, "feature_names_in_", "Unknown"))
print("\n===== OUTPUT INFORMATION =====")
print("Classes:", getattr(model, "classes_", "Unknown"))
print("Supports predict:", callable(getattr(model, "predict", None)))
print("Supports predict_proba:", callable(getattr(model, "predict_proba", None)))
if hasattr(model, "named_steps"):
    print("\n===== PIPELINE =====")
    for name, step in model.named_steps.items():
        print(name, ":", type(step).__name__)
print("\n===== MODEL DETAILS =====")
print(model)
