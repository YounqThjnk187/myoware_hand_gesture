"""Step 6: train and compare classifiers, evaluate on held-out data, then refit the production model.

Evaluation (unchanged protocol):
  --split trial    : 20 % of the repetitions of every (subject, gesture) are held out (user-dependent)
  --split subject  : TEST_SUBJECTS people are held out entirely and use the global calibration (new user)
  Models are compared by CV on the train partition, fitted on the train partition and scored on the
  held-out test partition. These metrics are written to the report before anything else is fitted.

Production (default): the selected model type and hyperparameters are refitted on every valid trial
(conflicting duplicates excluded), with per-subject and global calibration recomputed on all of them.
The saved bundle is this production model; the held-out metrics are an estimate for it, not a
measurement of it. Use --no-production to save the evaluation model instead (previous behaviour).
"""

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import sklearn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from emg_pipeline import config  # noqa: E402
from emg_pipeline.dataset import conflicting_trials, load_dataset  # noqa: E402
from emg_pipeline.processing import (  # noqa: E402
    Calibration, extract_features, filter_emg, preprocessing_params, sliding_windows)
from emg_pipeline.recognizer import vote  # noqa: E402


def build_models():
    seed = config.RANDOM_STATE
    return {
        "lda": make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        "rf": RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=seed),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier((64, 32), max_iter=300, early_stopping=True, random_state=seed)),
        "svm": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=seed)),
    }


def split(data, mode, seed):
    idx = np.arange(len(data["y"]))
    if mode == "trial":
        strata = data["subject"] * 10 + data["y"]
        train, test = train_test_split(idx, test_size=config.TEST_FRACTION, stratify=strata, random_state=seed)
    else:
        subjects = np.unique(data["subject"])
        held = np.random.RandomState(seed).choice(subjects, config.TEST_SUBJECTS, replace=False)
        test_mask = np.isin(data["subject"], held)
        train, test = idx[~test_mask], idx[test_mask]
    return np.sort(train), np.sort(test)


def features_for(idx, filtered, subject, calibs, global_calib):
    feats = []
    for i in idx:
        calib = calibs.get(int(subject[i]), global_calib)
        feats.append(extract_features(sliding_windows(calib.apply(filtered[i]))))
    counts = [len(f) for f in feats]
    return np.concatenate(feats), np.repeat(idx, counts)


def subsample(n, n_max, rng):
    return np.arange(n) if n <= n_max else np.sort(rng.choice(n, n_max, replace=False))


def trial_keys(idx, data):
    return [(int(data["mov"][i]), int(data["trial"][i])) for i in idx]


def fit_calibrations(filtered, subject, idx):
    """Per-subject calibration from the trials idx, plus the global fallback (median over those subjects)."""
    calibs = {}
    for s in np.unique(subject[idx]):
        calibs[int(s)] = Calibration.fit(filtered[idx[subject[idx] == s]])
    global_calib = Calibration(np.median([c.scale for c in calibs.values()], axis=0))
    return calibs, global_calib


def save_atomic(path, write):
    """Write to a temporary file next to path; path is replaced only after the write succeeded."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink()


def save_json(path, obj):
    def write(tmp):
        with open(str(tmp), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)

    save_atomic(path, write)


def evaluate(data, filtered, split_mode, model_names):
    """Fit every model on the train partition only and score it on the held-out partition."""
    y, subject = data["y"], data["subject"]
    train_idx, test_idx = split(data, split_mode, config.RANDOM_STATE)
    calibs, global_calib = fit_calibrations(filtered, subject, train_idx)

    print("Extracting features...")
    F_tr, g_tr = features_for(train_idx, filtered, subject, calibs, global_calib)
    F_te, g_te = features_for(test_idx, filtered, subject, calibs, global_calib)
    y_tr, y_te = y[g_tr], y[g_te]
    print("Split by {}: train {} trials / {} windows, test {} trials / {} windows, {} features".format(
        split_mode, len(train_idx), len(F_tr), len(test_idx), len(F_te), F_tr.shape[1]))

    rng = np.random.RandomState(config.RANDOM_STATE)
    cv_idx = subsample(len(F_tr), config.MAX_CV_SAMPLES, rng)
    fit_idx = subsample(len(F_tr), config.MAX_FIT_SAMPLES, rng)
    cv_groups = subject[g_tr] if split_mode == "subject" else g_tr
    cv = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    models, metrics, fitted = build_models(), {}, {}
    print("\n{:5s}{:>14s}{:>10s}{:>10s}{:>12s}{:>12s}".format("model", "CV F1", "test acc", "test F1", "voted acc", "ms/window"))
    for name in model_names:
        model = models[name]
        cv_f1 = cross_val_score(model, F_tr[cv_idx], y_tr[cv_idx], groups=cv_groups[cv_idx], cv=cv,
                                scoring="f1_macro", n_jobs=-1)
        sel = np.arange(len(F_tr)) if name in ("lda", "rf") else fit_idx
        model.fit(F_tr[sel], y_tr[sel])
        if name == "rf":
            # Thread start-up dominates single-window prediction; real-time inference is one window at a time.
            model.set_params(n_jobs=1)

        proba = model.predict_proba(F_te)
        pred = model.classes_[np.argmax(proba, axis=1)]
        voted = []
        for i in test_idx:
            voted += [-1 if d is None else d for d in vote(proba[g_te == i], model.classes_)]
        t0 = time.perf_counter()
        n_timed = min(200, len(F_te))
        for k in range(n_timed):
            model.predict_proba(F_te[k : k + 1])
        ms = (time.perf_counter() - t0) / n_timed * 1000

        cm = confusion_matrix(y_te, pred, labels=range(len(config.GESTURES)))
        metrics[name] = {
            "cv_f1_mean": float(cv_f1.mean()),
            "cv_f1_std": float(cv_f1.std()),
            "test_accuracy": float(accuracy_score(y_te, pred)),
            "test_f1_macro": float(f1_score(y_te, pred, average="macro")),
            "test_voted_accuracy": float(np.mean(np.array(voted) == y_te)),
            "ms_per_window": ms,
            "n_fit_windows": int(len(sel)),
            "confusion_matrix": cm.tolist(),
        }
        r = metrics[name]
        print("{:5s}{:>8.3f}±{:.3f}{:10.3f}{:10.3f}{:12.3f}{:12.3f}".format(
            name, r["cv_f1_mean"], r["cv_f1_std"], r["test_accuracy"], r["test_f1_macro"], r["test_voted_accuracy"], ms))
        fitted[name] = model

    return {
        "train_idx": train_idx,
        "test_idx": test_idx,
        "calibs": calibs,
        "global_calib": global_calib,
        "n_train_windows": int(len(F_tr)),
        "n_test_windows": int(len(F_te)),
        "metrics": metrics,
        "fitted": fitted,
    }


def fit_production(name, data, filtered, max_windows=None):
    """Refit model `name` (same preprocessing, features and hyperparameters) on every valid trial.

    Calibration always uses every valid trial; max_windows (explicit opt-in) only subsamples the
    windows given to the classifier.
    """
    subject = data["subject"]
    idx = np.arange(len(data["y"]))
    calibs, global_calib = fit_calibrations(filtered, subject, idx)
    F, g = features_for(idx, filtered, subject, calibs, global_calib)
    sel = np.arange(len(F))
    if max_windows is not None and len(F) > max_windows:
        sel = subsample(len(F), max_windows, np.random.RandomState(config.RANDOM_STATE))
    model = build_models()[name]
    model.fit(F[sel], data["y"][g[sel]])
    if name == "rf":
        model.set_params(n_jobs=1)

    used = np.unique(g[sel])
    training = {
        "scope": "all_valid_trials" if len(sel) == len(F) else "subsample_of_valid_trials",
        "n_trials": int(len(used)),
        "n_windows": int(len(sel)),
        "n_trials_available": int(len(idx)),
        "n_windows_available": int(len(F)),
        "max_windows": max_windows,
        "n_subjects": int(len(np.unique(subject[used]))),
    }
    calibration = {
        "source": "per subject: every valid trial of that subject",
        "trials_per_subject": {int(s): int(np.sum(subject == s)) for s in calibs},
        "global": "median of the {} per-subject scales".format(len(calibs)),
        "percentile": config.CALIB_PERCENTILE,
    }
    return model, calibs, global_calib, trial_keys(used, data), training, calibration


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("trial", "subject"), default="trial")
    parser.add_argument("--models", nargs="+", default=["lda", "knn", "rf", "mlp"], choices=list(build_models()),
                        help="svm is available but slow (probability calibration)")
    parser.add_argument("--deploy", default="best", help="model type to deploy; 'best' = highest CV F1 on the train partition")
    parser.add_argument("--rebuild", action="store_true", help="reload the .mat files instead of the cache")
    parser.add_argument("--no-production", action="store_true",
                        help="skip the full-data refit and save the evaluation model (fit on the train partition)")
    parser.add_argument("--production-max-windows", type=int,
                        help="explicitly subsample the production fit to N windows (default: every window)")
    parser.add_argument("--model-out", default=str(config.MODEL_PATH), help="bundle used by predict")
    parser.add_argument("--report-out", default=str(config.REPORT_PATH))
    parser.add_argument("--figure-out", default=str(config.CONFUSION_FIG))
    parser.add_argument("--eval-model-out", help="also save the evaluation model (fit on the train partition)")
    args = parser.parse_args(argv)
    if args.deploy != "best" and args.deploy not in args.models:
        parser.error("--deploy must be 'best' or one of --models")
    if args.production_max_windows is not None and (args.no_production or args.production_max_windows < 1):
        parser.error("--production-max-windows needs a positive value and cannot be used with --no-production")

    data = load_dataset(rebuild=args.rebuild)
    excluded = sorted(conflicting_trials())
    y, subject = data["y"], data["subject"]
    print("Dataset: {} valid trials x {} channels x {} samples at {} Hz, {} subjects".format(
        *data["X"].shape, config.FS, len(np.unique(subject))))

    print("Filtering (notch {:g} Hz + bandpass {}-{} Hz)...".format(config.NOTCH_HZ, *config.BANDPASS_HZ))
    filtered = filter_emg(data["X"])

    # ---- Evaluation: train partition only, scored on the held-out partition ----
    ev = evaluate(data, filtered, args.split, args.models)
    metrics, train_idx, test_idx = ev["metrics"], ev["train_idx"], ev["test_idx"]
    if args.deploy == "best":
        selected, criterion = max(args.models, key=lambda m: metrics[m]["cv_f1_mean"]), "highest cv_f1_mean on the train partition"
    else:
        selected, criterion = args.deploy, "--deploy {}".format(args.deploy)
    selected_cm = np.array(metrics[selected]["confusion_matrix"])
    print("\nSelected model: {} ({})".format(selected.upper(), criterion))
    print("\nHeld-out confusion matrix of the evaluation model ({}, rows = true, cols = predicted):".format(selected.upper()))
    for label, row in zip(config.GESTURES, selected_cm):
        print("  {:20s}".format(label) + "".join("{:7d}".format(v) for v in row))

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    ConfusionMatrixDisplay(selected_cm / selected_cm.sum(axis=1, keepdims=True),
                           display_labels=[g.split()[0] for g in config.GESTURES]).plot(
        ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title("{} evaluation model (train partition) on held-out test - split by {}".format(selected.upper(), args.split))
    save_atomic(args.figure_out, lambda tmp: fig.savefig(str(tmp), dpi=120, format="png"))
    plt.close(fig)

    test_trials = trial_keys(test_idx, data)
    report = {
        "schema_version": 2,
        "dataset": {
            "n_trials_raw": int(len(y) + len(excluded)),
            "n_trials_excluded_conflicting": len(excluded),
            "excluded_conflicting_trials": [list(t) for t in excluded],
            "n_trials_valid": int(len(y)),
            "n_subjects": int(len(np.unique(subject))),
            "note": "valid = raw trials minus recordings that appear in two MovK files with different labels",
        },
        "evaluation": {
            "description": "Every model here was fitted on the train partition only and scored on the held-out "
                           "test partition. Model selection used CV on the train partition, never the test partition.",
            "split": args.split,
            "random_state": config.RANDOM_STATE,
            "n_train_trials": int(len(train_idx)),
            "n_train_windows": ev["n_train_windows"],
            "n_test_trials": int(len(test_idx)),
            "n_test_windows": ev["n_test_windows"],
            "n_train_subjects": int(len(np.unique(subject[train_idx]))),
            "n_test_subjects": int(len(np.unique(subject[test_idx]))),
            "calibration": "per subject from train-partition trials only; global = median over train subjects "
                           "(used for subjects absent from the train partition)",
            "selected_model": selected,
            "selection_criterion": criterion,
            "models": metrics,
            "test_trials": [list(t) for t in test_trials],
        },
        "production": {"status": "skipped (--no-production)" if args.no_production else "pending"},
    }
    # Evaluation metrics are final and saved before any production refit.
    save_json(args.report_out, report)
    print("\nSaved evaluation report -> {}".format(args.report_out))

    base = {
        "format_version": 2,
        "model_name": selected,
        "split": args.split,
        "gestures": config.GESTURES,
        "feature_names": config.FEATURE_NAMES,
        "preprocessing": preprocessing_params(),
        "sklearn_version": sklearn.__version__,
        "excluded_trials": excluded,
    }
    held_out = {k: metrics[selected][k] for k in ("cv_f1_mean", "test_accuracy", "test_f1_macro", "test_voted_accuracy")}

    def evaluation_provenance(note):
        return {
            "split": args.split,
            "random_state": config.RANDOM_STATE,
            "n_train_trials": int(len(train_idx)),
            "n_test_trials": int(len(test_idx)),
            "test_trials": test_trials,
            "selection_criterion": criterion,
            "report": Path(args.report_out).name,
            "held_out_metrics_of_evaluation_model": held_out,
            "note": note,
        }

    eval_bundle = dict(
        base,
        model=ev["fitted"][selected],
        training_scope="train_partition",
        training={"scope": "train_partition", "n_trials": int(len(train_idx)),
                  "n_windows": metrics[selected]["n_fit_windows"], "n_trials_valid": int(len(y))},
        trained_trials=trial_keys(train_idx, data),
        test_trials=test_trials,
        calibrations={s: c.to_list() for s, c in ev["calibs"].items()},
        global_calibration=ev["global_calib"].to_list(),
        calibration={"source": "per subject: train-partition trials of that subject",
                     "global": "median of the {} train-subject scales".format(len(ev["calibs"])),
                     "percentile": config.CALIB_PERCENTILE},
        evaluation=evaluation_provenance("held-out metrics were measured on this model"),
    )
    if args.eval_model_out:
        save_atomic(args.eval_model_out, lambda tmp: joblib.dump(eval_bundle, str(tmp)))
        print("Saved evaluation model -> {}".format(args.eval_model_out))
    if args.no_production:
        save_atomic(args.model_out, lambda tmp: joblib.dump(eval_bundle, str(tmp)))
        print("Saved evaluation model (fit on the train partition) -> {}".format(args.model_out))
        return
    del eval_bundle, ev

    # ---- Production: same model type/hyperparameters, refitted on every valid trial ----
    print("\nRefitting {} on all {} valid trials for deployment...".format(selected.upper(), len(y)))
    model, calibs, global_calib, trained, training, calibration = fit_production(
        selected, data, filtered, args.production_max_windows)
    training["n_trials_valid"] = int(len(y))
    training["n_trials_excluded_conflicting"] = len(excluded)
    valid = set(trial_keys(np.arange(len(y)), data))
    bundle = dict(
        base,
        model=model,
        training_scope=training["scope"],
        training=training,
        trained_trials=trained,
        # Trials NOT used to fit this model; kept so older predict.py versions warn correctly.
        test_trials=sorted((valid - set(trained)) | set(excluded)),
        calibrations={s: c.to_list() for s, c in calibs.items()},
        global_calibration=global_calib.to_list(),
        calibration=calibration,
        evaluation=evaluation_provenance(
            "held-out metrics of the evaluation model (fit on the train partition); an independent estimate "
            "for this production model, not a measurement of it"),
    )
    save_atomic(args.model_out, lambda tmp: joblib.dump(bundle, str(tmp)))

    report["production"] = {
        "status": "trained",
        "description": "Selected model type and hyperparameters refitted after evaluation on the valid trials "
                       "listed in 'training'. No metric is measured on this model because the evaluation test "
                       "trials are part of its training data; 'evaluation' holds the independent estimate.",
        "model_name": selected,
        "model_path": str(args.model_out),
        "estimator": repr(model),
        "training": training,
        "calibration": dict(calibration, trials_per_subject={str(s): n for s, n in calibration["trials_per_subject"].items()}),
    }
    save_json(args.report_out, report)
    print("Production model: {} fit on {} trials / {} windows (scope: {}) -> {}".format(
        selected.upper(), training["n_trials"], training["n_windows"], training["scope"], args.model_out))
    print("Report (evaluation metrics + production metadata) -> {}\nFigure (held-out, evaluation model) -> {}".format(
        args.report_out, args.figure_out))


if __name__ == "__main__":
    main()
