"""Export emg_pipeline held-out window features for standalone evaluation.

Run from any directory:
    python DS1_Research_Kit_v1.1/standalone/csv_export.py

The default model is the train-partition evaluation bundle. The output files are
written to the DS1_Research_Kit_v1.1 directory, beside standalone/.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from emg_pipeline import config, train
from emg_pipeline.dataset import load_dataset
from emg_pipeline.processing import Calibration, filter_emg

DEFAULT_MODEL = ROOT / "artifacts" / "emg_pipeline" / "evaluation_only" / "gesture_model_eval_only.joblib"
DEFAULT_OUTPUT_DIR = ROOT / "DS1_Research_Kit_v1.1"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="evaluation-only emg_pipeline joblib bundle (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="directory for X_test.csv and y_test.csv (default: %(default)s)",
    )
    return parser.parse_args(argv)


def load_evaluation_bundle(path):
    if not path.is_file():
        raise FileNotFoundError("Evaluation-only model not found: {}".format(path))
    bundle = joblib.load(str(path))
    if not isinstance(bundle, dict):
        raise ValueError("Expected an emg_pipeline model bundle, not a bare estimator")
    if bundle.get("training_scope") != "train_partition":
        raise ValueError(
            "Refusing to export held-out data for a model whose training_scope is {!r}; "
            "use the evaluation-only model, not the production model".format(
                bundle.get("training_scope")
            )
        )
    if bundle.get("split") != "trial":
        raise ValueError("Expected a trial-split evaluation model, got {!r}".format(bundle.get("split")))
    if tuple(bundle.get("feature_names", ())) != tuple(config.FEATURE_NAMES):
        raise ValueError("Model feature names do not match the current emg_pipeline feature order")
    if getattr(bundle["model"], "n_features_in_", None) != len(config.FEATURE_NAMES):
        raise ValueError("Model input feature count is not {}".format(len(config.FEATURE_NAMES)))
    if "calibrations" not in bundle or "global_calibration" not in bundle:
        raise ValueError("Evaluation model bundle is missing calibration data")
    return bundle


def make_test_data(bundle):
    if not config.TRIAL_INDEX.is_file():
        raise FileNotFoundError(
            "Subject/trial mapping is required to reproduce evaluation calibration: {}".format(
                config.TRIAL_INDEX
            )
        )

    data = load_dataset()
    filtered = filter_emg(data["X"])
    train_idx, test_idx = train.split(data, "trial", config.RANDOM_STATE)

    evaluation = bundle.get("evaluation", {})
    if evaluation.get("split") != "trial":
        raise ValueError("Model bundle has no trial-split evaluation provenance")
    if evaluation.get("random_state") != config.RANDOM_STATE:
        raise ValueError(
            "Model split seed {} differs from current config seed {}".format(
                evaluation.get("random_state"), config.RANDOM_STATE
            )
        )

    expected_test_trials = {
        (int(mov), int(trial))
        for mov, trial in evaluation.get("test_trials", ())
    }
    actual_test_trials = set(train.trial_keys(test_idx, data))
    if not expected_test_trials:
        raise ValueError("Evaluation model bundle contains no held-out trial manifest")
    if actual_test_trials != expected_test_trials:
        raise ValueError(
            "Current dataset/split does not match the held-out trials used by this model; "
            "refusing to export mismatched CSVs"
        )

    if len(test_idx) != 399:
        raise ValueError("Expected 399 held-out trials, found {}".format(len(test_idx)))

    calibrations = {
        int(subject): Calibration(scale)
        for subject, scale in bundle["calibrations"].items()
    }
    global_calibration = Calibration(bundle["global_calibration"])
    features, trial_rows = train.features_for(
        test_idx,
        filtered,
        data["subject"],
        calibrations,
        global_calibration,
    )
    labels = data["y"][trial_rows].astype(np.int64)

    windows_per_trial = (
        (filtered.shape[-1] - config.WINDOW) // config.STEP
    ) + 1
    expected_rows = len(test_idx) * windows_per_trial
    if features.shape != (expected_rows, len(config.FEATURE_NAMES)):
        raise ValueError(
            "Unexpected feature matrix shape {}; expected ({}, {})".format(
                features.shape, expected_rows, len(config.FEATURE_NAMES)
            )
        )
    if labels.shape != (expected_rows,):
        raise ValueError(
            "Unexpected label vector shape {}; expected ({},)".format(labels.shape, expected_rows)
        )
    if not np.isfinite(features).all():
        raise ValueError("Extracted test features contain NaN or Inf")
    if not set(np.unique(labels)).issubset(set(range(len(config.GESTURES)))):
        raise ValueError("Test labels do not match configured class ids 0-4")

    return features, labels, len(test_idx), windows_per_trial


def write_csvs(output_dir, feature_names, features, labels):
    output_dir.mkdir(parents=True, exist_ok=True)
    x_path = output_dir / "X_test.csv"
    y_path = output_dir / "y_test.csv"
    x_tmp = output_dir / "X_test.csv.tmp"
    y_tmp = output_dir / "y_test.csv.tmp"
    try:
        pd.DataFrame(features, columns=feature_names).to_csv(x_tmp, index=False)
        pd.DataFrame({"label": labels}).to_csv(y_tmp, index=False)
        os.replace(str(x_tmp), str(x_path))
        os.replace(str(y_tmp), str(y_path))
    finally:
        for temporary in (x_tmp, y_tmp):
            if temporary.exists():
                temporary.unlink()
    return x_path, y_path


def main(argv=None):
    args = parse_args(argv)
    try:
        bundle = load_evaluation_bundle(args.model)
        features, labels, n_trials, windows_per_trial = make_test_data(bundle)
        x_path, y_path = write_csvs(
            args.output_dir,
            bundle["feature_names"],
            features,
            labels,
        )
    except (OSError, ValueError, KeyError) as error:
        print("Error: {}".format(error), file=sys.stderr)
        return 2

    print("Evaluation model: {}".format(args.model))
    print("Held-out trials: {}".format(n_trials))
    print("Windows per trial: {}".format(windows_per_trial))
    print("Feature shape: {}".format(features.shape))
    print("Labels: {}".format(sorted(np.unique(labels).tolist())))
    print("Saved X_test.csv -> {}".format(x_path))
    print("Saved y_test.csv -> {}".format(y_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
