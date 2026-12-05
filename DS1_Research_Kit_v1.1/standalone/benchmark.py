"""Synthetic inference benchmark; not a classification accuracy test."""
import numpy as np
import pandas as pd
import time
import psutil
import os

N_RUNS = 1000
N_WARMUP = 50
process = psutil.Process(os.getpid())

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

for _ in range(N_WARMUP):
    model.predict(X)

latencies = []
cpu_start = process.cpu_times()
wall_start = time.perf_counter()
for _ in range(N_RUNS):
    start = time.perf_counter_ns()
    model.predict(X)
    latencies.append((time.perf_counter_ns() - start) / 1e6)
wall_time = time.perf_counter() - wall_start
cpu_end = process.cpu_times()
cpu_seconds = (cpu_end.user - cpu_start.user +
               cpu_end.system - cpu_start.system)
latencies = np.array(latencies)
ram_mb = process.memory_info().rss / 1024**2

print("===== BENCHMARK RESULTS =====")
print("Storage format:", "bundle" if isinstance(bundle, dict) else "estimator")
print("Model type:", type(model).__name__)
print("Number of tests:", N_RUNS)
print(f"Mean latency: {latencies.mean():.3f} ms")
print(f"Median latency: {np.median(latencies):.3f} ms")
print(f"Min latency: {latencies.min():.3f} ms")
print(f"Max latency: {latencies.max():.3f} ms")
print(f"Std latency: {latencies.std():.3f} ms")
print(f"P95 latency: {np.percentile(latencies, 95):.3f} ms")
print(f"P99 latency: {np.percentile(latencies, 99):.3f} ms")
print(f"Throughput: {N_RUNS / wall_time:.2f} predictions/s")
print(f"Process CPU: {100 * cpu_seconds / wall_time:.2f}%")
print(f"Process RSS RAM: {ram_mb:.2f} MiB")
pd.DataFrame({"run": np.arange(1, N_RUNS + 1),
              "latency_ms": latencies}).to_csv("benchmark_results.csv", index=False)
print("Results saved to benchmark_results.csv")
