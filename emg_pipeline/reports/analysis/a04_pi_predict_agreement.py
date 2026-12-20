"""Read-only check of the Pi vs PC gap: predict() vs argmax(predict_proba) and voting on the trial-split test.

Uses the evaluation-only SVM bundle (the one evaluated on the Pi) and the exported X_test.csv / y_test.csv
(399 held-out trials x 81 windows, in trial order, see DS1_Research_Kit_v1.1/standalone/csv_export.py).
Inference only, no fitting.

Run from the repo root:  python -m emg_pipeline.reports.analysis.a04_pi_predict_agreement
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from emg_pipeline import config
from emg_pipeline.recognizer import vote

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
KIT = config.ROOT / "DS1_Research_Kit_v1.1"
BUNDLE = config.OUT_DIR / "evaluation_only" / "gesture_model_eval_only.joblib"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(str(BUNDLE))
    model = bundle["model"]
    X = pd.read_csv(KIT / "X_test.csv").to_numpy()
    y = pd.read_csv(KIT / "y_test.csv").iloc[:, 0].to_numpy()
    t0 = time.perf_counter()
    proba = model.predict_proba(X)
    pred_proba = model.classes_[proba.argmax(axis=1)]
    pred = model.predict(X)
    elapsed = time.perf_counter() - t0

    wpt = 81
    n_trials = len(y) // wpt
    blocks = y.reshape(n_trials, wpt)
    consistent = bool(np.all(blocks == blocks[:, :1]))
    decisions = np.concatenate([[-1 if d is None else d for d in vote(proba[k * wpt:(k + 1) * wpt], model.classes_)]
                                for k in range(n_trials)])
    decided = decisions != -1
    report_svm = json.loads(config.REPORT_PATH.read_text(encoding="utf-8"))["evaluation"]["models"]["svm"]
    eval_report = config.OUT_DIR / "evaluation_only" / "train_report_eval_only.json"
    res = {
        "bundle": str(BUNDLE.relative_to(config.ROOT)),
        "model_name": bundle["model_name"], "training_scope": bundle.get("training_scope"),
        "n_windows": int(len(y)), "n_trials": int(n_trials), "labels_constant_within_81_window_blocks": consistent,
        "acc_predict": float(np.mean(pred == y)),
        "acc_argmax_proba": float(np.mean(pred_proba == y)),
        "disagree_rate_predict_vs_argmax": float(np.mean(pred != pred_proba)),
        "n_disagree": int(np.sum(pred != pred_proba)),
        "acc_voted_strict": float(np.mean(decisions == y)),
        "acc_voted_decided": float(np.mean(decisions[decided] == y[decided])),
        "coverage": float(decided.mean()),
        "train_report_svm_test_accuracy": report_svm["test_accuracy"],
        "train_report_svm_test_voted_accuracy": report_svm["test_voted_accuracy"],
        "pi_evaluate_model_accuracy_from_Pi_deployment_result_txt": 0.898387945171571,
        "eval_report_exists": eval_report.exists(),
        "inference_seconds_pc": elapsed,
    }
    (OUT / "a04_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
