"""Leave-One-Subject-Out (LOSO) evaluation of the existing gesture pipeline (measurement only).

Every fold holds out exactly one subject; the other subjects form the train partition. Everything that is
fitted lives inside the fold and only sees the train subjects:
  * per-subject calibration of the train subjects and the global calibration (median of their scales),
    computed with train.fit_calibrations exactly as in `train.py --split subject`;
  * the classifier pipeline (StandardScaler included);
  * the n_fit_windows subsample used by kNN / MLP / SVM (LDA and RF use every train window).
The held-out subject is featurised with the fold's global calibration ("new user" scenario).
No hyperparameter is tuned and no internal CV is run; models come from train.build_models() unchanged.
Predicted label = classes_[argmax(predict_proba)] for every model.

Train-subject features only depend on that subject's own calibration (all of its trials), so they are
computed once and reused by every fold; this is re-checked in each fold. Only the held-out subject is
re-featurised per fold.

Outputs (in --out-dir): loso_per_subject.csv, loso_summary.csv, loso_confusion_<model>.csv,
loso_paired_tests.csv, loso_report.json, loso_per_subject.png, loso_run.log
(+ proba_<model>.npz with --save-proba).

Diagnostic options (defaults reproduce the behaviour above exactly):
  --calibration oracle   the held-out subject uses its own P95-RMS scale from all of its own trials
                         (upper bound of amplitude-scale calibration); train subjects are unchanged.
  --save-proba           store the test-window probabilities of every model with trial id and subject.
  --exclude-subjects     drop these subjects from training, calibration and testing (e.g. a lockbox).

Run from the repo root:  python -m emg_pipeline.evaluate_loso --n-jobs 10
"""

import argparse
import hashlib
import itertools
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score  # noqa: E402

from emg_pipeline import config, train  # noqa: E402
from emg_pipeline.dataset import load_dataset  # noqa: E402
from emg_pipeline.processing import Calibration, filter_emg, preprocessing_params  # noqa: E402
from emg_pipeline.recognizer import vote  # noqa: E402

ALL_MODELS = ("lda", "knn", "rf", "mlp", "svm")
FULL_FIT_MODELS = ("lda", "rf")  # same rule as train.evaluate: these use every train window
DEFAULT_OUT = config.OUT_DIR / "loso"
TIME_COLUMNS = ("fit_seconds", "predict_seconds")
SHORT = [g.split()[0].lower().replace("+", "_") for g in config.GESTURES]
RECALL_COLUMNS = ["recall_" + s for s in SHORT]
CALIBRATIONS = ("global", "oracle")


# ----------------------------------------------------------------------------- data and cache

def prepare(data: Dict[str, np.ndarray], filtered: np.ndarray) -> Dict[str, object]:
    """Fold-independent cache: each subject's own calibration (all its trials) and the features it gives."""
    subject = data["subject"]
    idx = np.arange(len(data["y"]))
    calibs, _ = train.fit_calibrations(filtered, subject, idx)
    F, g = train.features_for(idx, filtered, subject, calibs, None)
    return {"own_scales": {s: c.scale for s, c in calibs.items()}, "F": F, "g": g}


def smoke_subset(data: Dict[str, np.ndarray], per_cell: int = 5) -> Dict[str, np.ndarray]:
    """First `per_cell` trials of every (subject, gesture), for a quick end-to-end run."""
    keep = np.zeros(len(data["y"]), dtype=bool)
    for s in np.unique(data["subject"]):
        for c in np.unique(data["y"]):
            keep[np.flatnonzero((data["subject"] == s) & (data["y"] == c))[:per_cell]] = True
    return {k: v[keep] for k, v in data.items()}


# ----------------------------------------------------------------------------- subsampling

def stratified_subsample(strata: np.ndarray, n_max: int, rng: np.random.RandomState) -> np.ndarray:
    """Sorted indices of at most n_max rows, allocated proportionally to each stratum (largest remainder)."""
    n = len(strata)
    if n <= n_max:
        return np.arange(n)
    keys, inv, counts = np.unique(strata, return_inverse=True, return_counts=True)
    quota = counts * n_max / n
    take = np.floor(quota).astype(int)
    take[np.argsort(-(quota - take), kind="stable")[: n_max - take.sum()]] += 1
    parts = [rng.choice(np.flatnonzero(inv == k), take[k], replace=False) for k in range(len(keys))]
    return np.sort(np.concatenate(parts))


def fit_subsample(subject_w: np.ndarray, y_w: np.ndarray, n_max: int, mode: str, seed: int) -> np.ndarray:
    """Train-window indices given to kNN / MLP / SVM.

    stratified: proportional per (subject, class).
    uniform: the exact draw of train.evaluate (same RandomState, after its MAX_CV_SAMPLES draw).
    """
    rng = np.random.RandomState(seed)
    if mode == "stratified":
        return stratified_subsample(subject_w.astype(np.int64) * 10 + y_w, n_max, rng)
    train.subsample(len(y_w), config.MAX_CV_SAMPLES, rng)
    return train.subsample(len(y_w), n_max, rng)


# ----------------------------------------------------------------------------- one fold, one model

def fold_inputs(test_subject: int, data: Dict[str, np.ndarray], filtered: np.ndarray, cache: Dict[str, object],
                calibration: str = "global"):
    """Calibrations, cached train features and freshly computed test features for one fold, with checks.

    calibration="global": the held-out subject uses the fold's global calibration (new-user scenario).
    calibration="oracle": the held-out subject uses its own P95-RMS scale computed from all of its own trials
    (upper bound of any amplitude-scale calibration). Train subjects, the global calibration and every
    leakage check on them are identical in both modes; only the test subject's scale changes.
    """
    if calibration not in CALIBRATIONS:
        raise ValueError("calibration must be one of {}".format(CALIBRATIONS))
    subject = data["subject"]
    train_idx = np.flatnonzero(subject != test_subject)
    test_idx = np.flatnonzero(subject == test_subject)
    calibs, global_calib = train.fit_calibrations(filtered, subject, train_idx)

    train_subjects = sorted(int(s) for s in np.unique(subject[train_idx]))
    own = cache["own_scales"]
    assert test_subject not in calibs and sorted(calibs) == train_subjects, "calibration fitted on the test subject"
    for s in train_subjects:
        assert np.array_equal(calibs[s].scale, own[s]), "train-subject calibration differs from the cache"
    expected_global = np.median([own[s] for s in train_subjects], axis=0)
    assert np.allclose(global_calib.scale, expected_global, rtol=0, atol=0), "global != median of train subjects"

    F, g = cache["F"], cache["g"]
    tr = subject[g] != test_subject
    if calibration == "oracle":
        # The only relaxation: the test subject's scale comes from its own trials (all of them, by design).
        test_calib = Calibration.fit(filtered[test_idx])
        assert np.array_equal(test_calib.scale, own[test_subject]), "oracle scale differs from the cached own scale"
        F_te, g_te = train.features_for(test_idx, filtered, subject, {int(test_subject): test_calib}, None)
    else:
        test_calib = global_calib
        F_te, g_te = train.features_for(test_idx, filtered, subject, calibs, global_calib)
    return {
        "F_tr": F[tr], "g_tr": g[tr], "F_te": F_te, "g_te": g_te, "test_idx": test_idx,
        "global_scale": global_calib.scale, "test_scale": test_calib.scale, "train_subjects": train_subjects,
    }


def run_task(test_subject: int, name: str, data: Dict[str, np.ndarray], filtered: np.ndarray,
             cache: Dict[str, object], n_fit_windows: int, sampling: str, seed: int,
             rf_single_thread: bool, diag_predict: bool, calibration: str = "global",
             return_proba: bool = False) -> Dict[str, object]:
    """Fit model `name` on the train subjects of this fold and score it on the held-out subject."""
    y, subject = data["y"], data["subject"]
    f = fold_inputs(test_subject, data, filtered, cache, calibration)
    F_tr, g_tr, F_te, g_te = f["F_tr"], f["g_tr"], f["F_te"], f["g_te"]
    y_tr, y_te = y[g_tr], y[g_te]

    if name in FULL_FIT_MODELS:
        sel = np.arange(len(F_tr))
    else:
        sel = fit_subsample(subject[g_tr], y_tr, n_fit_windows, sampling, seed)
    assert not np.any(subject[g_tr[sel]] == test_subject), "test subject in the fit subsample"

    model = train.build_models()[name]
    if name == "rf" and rf_single_thread:
        model.set_params(n_jobs=1)
    t0 = time.perf_counter()
    model.fit(F_tr[sel], y_tr[sel])
    fit_s = time.perf_counter() - t0
    scaler = getattr(model, "named_steps", {}).get("standardscaler")
    if scaler is not None:
        assert np.allclose(scaler.mean_, F_tr[sel].mean(axis=0)), "scaler was not fitted on the train subsample"

    t0 = time.perf_counter()
    proba = model.predict_proba(F_te)
    predict_s = time.perf_counter() - t0
    classes = model.classes_
    pred = classes[np.argmax(proba, axis=1)]

    decisions = np.empty(len(y_te), dtype=np.int64)
    for i in f["test_idx"]:
        m = g_te == i
        decisions[m] = [-1 if d is None else d for d in vote(proba[m], classes)]
    decided = decisions != -1

    labels = np.arange(len(config.GESTURES))
    cm = confusion_matrix(y_te, pred, labels=labels)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.diag(cm) / cm.sum(axis=1)
    row = {
        "model": name,
        "subject": int(test_subject),
        "n_trials": int(len(f["test_idx"])),
        "n_windows": int(len(y_te)),
        "n_fit_windows": int(len(sel)),
        "acc": accuracy_score(y_te, pred),
        "macro_f1": f1_score(y_te, pred, labels=labels, average="macro", zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_te, pred),
        "acc_voted_strict": float(np.mean(decisions == y_te)),
        "acc_voted_decided": float(np.mean(decisions[decided] == y_te[decided])) if decided.any() else float("nan"),
        "coverage": float(decided.mean()),
        "predict_vs_proba_disagree": float(np.mean(model.predict(F_te) != pred)) if diag_predict else float("nan"),
        "fit_seconds": fit_s,
        "predict_seconds": predict_s,
    }
    row.update(dict(zip(RECALL_COLUMNS, recall.tolist())))
    out = {
        "row": row,
        "confusion": cm,
        "global_scale": f["global_scale"].tolist(),
        "test_scale": f["test_scale"].tolist(),
        "train_subjects": f["train_subjects"],
        "fit_subjects": sorted(int(s) for s in np.unique(subject[g_tr[sel]])),
    }
    if return_proba:
        assert np.array_equal(classes, labels), "classes_ must be 0..n_classes-1 to store probabilities"
        out["proba"] = proba
        out["g_te"] = g_te
    return out


def proba_arrays(results: Sequence[Dict[str, object]], data: Dict[str, np.ndarray], model: str,
                 calibration: str) -> Dict[str, np.ndarray]:
    """Test-window probabilities of one model over every fold, with the trial id and subject of each window.

    A trial is identified by (mov, trial) as in the .mat files; `window` is the window position in its trial.
    """
    rs = sorted((r for r in results if r["row"]["model"] == model), key=lambda r: r["row"]["subject"])
    g = np.concatenate([r["g_te"] for r in rs])
    window = np.concatenate([np.concatenate([np.arange(c) for c in np.unique(r["g_te"], return_counts=True)[1]])
                             for r in rs])
    test_subject = np.concatenate([np.full(len(r["g_te"]), r["row"]["subject"]) for r in rs])
    assert np.array_equal(data["subject"][g], test_subject), "window/subject mapping broken"
    return {
        "proba": np.concatenate([r["proba"] for r in rs]),
        "classes": np.arange(len(config.GESTURES)),
        "gestures": np.array(config.GESTURES),
        "y_true": data["y"][g],
        "subject": data["subject"][g],
        "mov": data["mov"][g],
        "trial": data["trial"][g],
        "window": window,
        "model": np.array(model),
        "calibration": np.array(calibration),
    }


def exclude_subjects(data: Dict[str, np.ndarray], subjects: Sequence[int]) -> Dict[str, np.ndarray]:
    """Drop every trial of `subjects`; they then take no part in training, calibration or testing."""
    if not subjects:
        return data
    unknown = sorted(set(int(s) for s in subjects) - set(int(s) for s in np.unique(data["subject"])))
    if unknown:
        raise ValueError("unknown subjects in --exclude-subjects: {}".format(unknown))
    keep = ~np.isin(data["subject"], list(subjects))
    return {k: v[keep] for k, v in data.items()}


# ----------------------------------------------------------------------------- aggregation

def summarize(per_subject: pd.DataFrame) -> pd.DataFrame:
    """Across-subject statistics per model (std with ddof=1)."""
    rows = []
    for name, d in per_subject.groupby("model", sort=False):
        r = {"model": name, "n_subjects": len(d)}
        for col in ("acc", "macro_f1"):
            v = d[col].to_numpy()
            r.update({col + "_mean": v.mean(), col + "_std": v.std(ddof=1) if len(v) > 1 else float("nan"),
                      col + "_min": v.min(), col + "_max": v.max(), col + "_median": np.median(v)})
        r["n_subjects_acc_below_0.5"] = int((d["acc"] < 0.5).sum())
        for col in ("balanced_acc", "acc_voted_strict", "acc_voted_decided", "coverage"):
            r[col + "_mean"] = d[col].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def paired_tests(per_subject: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Wilcoxon signed-rank on per-subject scores for every model pair (descriptive, no multiplicity correction)."""
    rows = []
    for a, b in itertools.combinations(models, 2):
        for metric in ("acc", "macro_f1"):
            pa = per_subject[per_subject.model == a].set_index("subject")[metric]
            pb = per_subject[per_subject.model == b].set_index("subject")[metric]
            common = pa.index.intersection(pb.index)
            diff = (pa[common] - pb[common]).to_numpy()
            if len(diff) == 0 or np.all(diff == 0):
                stat, p = float("nan"), 1.0
            else:
                res = wilcoxon(diff)
                stat, p = float(res.statistic), float(res.pvalue)
            rows.append({
                "model_a": a, "model_b": b, "metric": metric, "n_subjects": len(diff),
                "mean_diff_a_minus_b": float(diff.mean()) if len(diff) else float("nan"),
                "median_diff_a_minus_b": float(np.median(diff)) if len(diff) else float("nan"),
                "n_a_better": int((diff > 0).sum()), "n_b_better": int((diff < 0).sum()),
                "wilcoxon_statistic": stat, "p_value": p,
                "note": "descriptive; two-sided; no multiple-comparison correction",
            })
    return pd.DataFrame(rows)


def plot_per_subject(per_subject: pd.DataFrame, models: Sequence[str], path: Path) -> None:
    """Box + strip plot of per-subject accuracy; the lowest subject of each model is labelled."""
    fig, ax = plt.subplots(figsize=(1.6 * len(models) + 3, 5), constrained_layout=True)
    values = [per_subject[per_subject.model == m]["acc"].to_numpy() for m in models]
    ax.boxplot(values, showfliers=False, widths=0.5)
    jitter = np.random.RandomState(0)
    for k, m in enumerate(models, start=1):
        d = per_subject[per_subject.model == m]
        ax.scatter(k + jitter.uniform(-0.12, 0.12, len(d)), d["acc"], s=18, alpha=0.75, zorder=3)
        worst = d.loc[d["acc"].idxmin()]
        ax.annotate("S{}: {:.2f}".format(int(worst.subject), worst.acc), (k, worst.acc), xytext=(8, -4),
                    textcoords="offset points", fontsize=8)
    ax.axhline(0.5, color="grey", ls=":", lw=1)
    ax.set_xticks(range(1, len(models) + 1))
    ax.set_xticklabels([m.upper() for m in models])
    ax.set_ylabel("window accuracy (held-out subject)")
    ax.set_title("LOSO: per-subject accuracy ({} subjects, one dot per subject)".format(
        per_subject.subject.nunique()))
    fig.savefig(str(path), dpi=120)
    plt.close(fig)


def sha256(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable_params(model) -> Dict[str, object]:
    out = {}
    for k, v in model.get_params(deep=True).items():
        if v is None or isinstance(v, (bool, int, float, str)):
            out[k] = v
        elif isinstance(v, (tuple, list)) and all(isinstance(x, (int, float, str)) for x in v):
            out[k] = list(v)
    return out


def reference_subject_split(per_subject: pd.DataFrame, models: Sequence[str]) -> Dict[str, object]:
    """Compare with the old single subject split (subjects held out by train.split, seed RANDOM_STATE)."""
    path = config.OUT_DIR / "train_report_subject_split.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    held = [1, 2, 16, 18]
    out = {"old_report": path.name, "old_held_out_subjects": held, "models": {}}
    for m in models:
        d = per_subject[per_subject.model == m]
        h = d[d.subject.isin(held)]
        old_acc = old.get(m, {}).get("test_accuracy")
        out["models"][m] = {
            "old_subject_split_test_acc": old_acc,
            "loso_mean_acc_all_subjects": float(d.acc.mean()),
            "loso_window_pooled_acc_on_old_held_out": float(np.average(h.acc, weights=h.n_windows)) if len(h) else None,
            "loso_mean_acc_on_old_held_out": float(h.acc.mean()) if len(h) else None,
            "loso_minus_old": float(d.acc.mean() - old_acc) if old_acc is not None else None,
        }
    return out


# ----------------------------------------------------------------------------- CLI

class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", choices=ALL_MODELS, help="default: all five (smoke: lda)")
    p.add_argument("--n-jobs", type=int, default=1, help="parallel (fold, model) tasks")
    p.add_argument("--seed", type=int, default=config.RANDOM_STATE,
                   help="seed of the fit subsample; model random_state stays as in train.build_models")
    p.add_argument("--n-fit-windows", type=int, default=config.MAX_FIT_SAMPLES, help="subsample size for knn/mlp/svm")
    p.add_argument("--sampling", choices=("stratified", "uniform"), default="stratified",
                   help="stratified per (subject, class) or the uniform draw of train.evaluate")
    p.add_argument("--diag-predict-agreement", action="store_true",
                   help="also record the share of test windows where predict() != argmax(predict_proba)")
    p.add_argument("--smoke", action="store_true", help="2 folds, 1 model, 5 trials per (subject, gesture)")
    p.add_argument("--out-dir", help="default: {} (smoke: <default>/smoke)".format(DEFAULT_OUT))
    p.add_argument("--rebuild", action="store_true", help="reload the .mat files instead of the cache")
    p.add_argument("--calibration", choices=CALIBRATIONS, default="global",
                   help="scale of the held-out subject: fold global calibration (default) or its own scale from "
                        "all of its own trials (oracle upper bound)")
    p.add_argument("--save-proba", action="store_true",
                   help="write proba_<model>.npz (test windows x classes, with mov/trial/subject/window)")
    p.add_argument("--exclude-subjects", nargs="+", type=int, default=[],
                   help="subjects removed from training and testing (e.g. the lockbox)")
    args = p.parse_args(argv)
    if args.n_fit_windows < 1:
        p.error("--n-fit-windows must be positive")
    if args.models is None:
        args.models = ["lda"] if args.smoke else list(ALL_MODELS)
    args.models = [m for m in ALL_MODELS if m in args.models]
    args.exclude_subjects = sorted(set(args.exclude_subjects))
    args.out_dir = Path(args.out_dir) if args.out_dir else (DEFAULT_OUT / "smoke" if args.smoke else DEFAULT_OUT)
    return args


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, pd.DataFrame]:
    """Run the LOSO evaluation and write every output file; returns the per-subject and summary tables."""
    args = parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    log = open(str(out / "loso_run.log"), "w", encoding="utf-8")
    stdout = sys.stdout
    sys.stdout = Tee(stdout, log)
    try:
        return _run(args, out)
    finally:
        sys.stdout = stdout
        log.close()


def _run(args: argparse.Namespace, out: Path) -> Dict[str, pd.DataFrame]:
    t_start = time.time()
    print("LOSO evaluation  {}".format(time.strftime("%Y-%m-%d %H:%M:%S")))
    print("args: {}".format({k: str(v) for k, v in vars(args).items()}))
    data = load_dataset(rebuild=args.rebuild)
    if args.exclude_subjects:
        n_before = len(data["y"])
        data = exclude_subjects(data, args.exclude_subjects)
        print("Excluded subjects {}: {} trials removed".format(args.exclude_subjects, n_before - len(data["y"])))
    if args.smoke:
        data = smoke_subset(data)
    subjects = sorted(int(s) for s in np.unique(data["subject"]))
    folds = subjects[:2] if args.smoke else subjects
    print("Dataset: {} trials, {} subjects; folds: {}; models: {}".format(len(data["y"]), len(subjects), folds, args.models))

    filtered = filter_emg(data["X"])
    del data["X"]
    t0 = time.time()
    cache = prepare(data, filtered)
    print("Cached own-calibration features: {} windows x {} features ({:.1f} s)".format(
        *cache["F"].shape, time.time() - t0))

    tasks = [(s, m) for m in args.models for s in folds]
    kw = dict(data=data, filtered=filtered, cache=cache, n_fit_windows=args.n_fit_windows, sampling=args.sampling,
              seed=args.seed, rf_single_thread=args.n_jobs != 1, diag_predict=args.diag_predict_agreement,
              calibration=args.calibration, return_proba=args.save_proba)
    results = []
    gen = joblib.Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
        joblib.delayed(run_task)(s, m, **kw) for s, m in tasks)
    for k, r in enumerate(gen, start=1):
        row = r["row"]
        print("[{:3d}/{}] {:4s} S{:<2d} acc {:.3f} F1 {:.3f} voted {:.3f} cov {:.3f}  fit {:.1f}s".format(
            k, len(tasks), row["model"], row["subject"], row["acc"], row["macro_f1"], row["acc_voted_strict"],
            row["coverage"], row["fit_seconds"]))
        results.append(r)

    order = {m: i for i, m in enumerate(args.models)}
    results.sort(key=lambda r: (order[r["row"]["model"]], r["row"]["subject"]))
    for r in results:
        s = r["row"]["subject"]
        assert s not in r["train_subjects"] and s not in r["fit_subjects"] and len(r["train_subjects"]) == len(subjects) - 1
        assert not set(args.exclude_subjects) & set(r["train_subjects"] + r["fit_subjects"] + [s]), "excluded subject used"
        if args.calibration == "global":
            assert r["test_scale"] == r["global_scale"], "test subject did not use the global calibration"
        else:
            assert r["test_scale"] == cache["own_scales"][s].tolist(), "oracle test scale is not the subject's own"

    cols = (["model", "subject", "n_trials", "n_windows", "n_fit_windows", "acc", "macro_f1", "balanced_acc",
             "acc_voted_strict", "acc_voted_decided", "coverage"] + RECALL_COLUMNS
            + ["predict_vs_proba_disagree"] + list(TIME_COLUMNS))
    per_subject = pd.DataFrame([r["row"] for r in results])[cols]
    per_subject.to_csv(out / "loso_per_subject.csv", index=False, float_format="%.6f")
    summary = summarize(per_subject)
    summary.to_csv(out / "loso_summary.csv", index=False, float_format="%.6f")
    for m in args.models:
        cm = sum(r["confusion"] for r in results if r["row"]["model"] == m)
        pd.DataFrame(cm, index=["true_" + s for s in SHORT], columns=["pred_" + s for s in SHORT]).to_csv(
            out / "loso_confusion_{}.csv".format(m))
    paired_tests(per_subject, args.models).to_csv(out / "loso_paired_tests.csv", index=False, float_format="%.6g")
    plot_per_subject(per_subject, args.models, out / "loso_per_subject.png")
    if args.save_proba:
        for m in args.models:
            np.savez(out / "proba_{}.npz".format(m), **proba_arrays(results, data, m, args.calibration))

    global_scales = {}
    for r in results:
        global_scales.setdefault(str(r["row"]["subject"]), r["global_scale"])
    models = train.build_models()
    reference = reference_subject_split(per_subject, args.models)
    report = {
        "schema_version": 1,
        "protocol": {
            "type": "leave-one-subject-out",
            "folds": folds,
            "n_subjects": len(subjects),
            "smoke": args.smoke,
            "fit_inside_fold": ["per-subject calibration of train subjects", "global calibration = median of the "
                                "train-subject scales", "StandardScaler (inside the model pipeline)",
                                "n_fit_windows subsample (knn/mlp/svm)"],
            "test_subject_calibration": ("fold global calibration (new-user scenario)" if args.calibration == "global"
                                         else "ORACLE: own P95-RMS scale from all of the test subject's own trials"),
            "train_subject_calibration": "own scale from all of that subject's trials (fold-independent, cached)",
            "label_rule": "classes_[argmax(predict_proba)] for every model",
            "inner_cv": "none (no model or hyperparameter selection inside folds)",
            "voting": {"function": "recognizer.vote", "n": config.VOTE_N, "min_proba": config.MIN_PROBA,
                       "scope": "per trial",
                       "acc_voted_strict": "undecided windows (None) count as errors, as in train.evaluate",
                       "acc_voted_decided": "accuracy over decided windows only", "coverage": "share of decided windows"},
            "summary_std": "sample std (ddof=1) across subjects",
        },
        "seed": args.seed,
        "calibration": args.calibration,
        "excluded_subjects": args.exclude_subjects,
        "save_proba": args.save_proba,
        "model_random_state": config.RANDOM_STATE,
        "sampling": args.sampling,
        "n_fit_windows": args.n_fit_windows,
        "full_fit_models": list(FULL_FIT_MODELS),
        "rf_n_jobs_forced_to_1": args.n_jobs != 1,
        "n_jobs": args.n_jobs,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "joblib": joblib.__version__},
        "models": {m: {"repr": repr(models[m]), "params": jsonable_params(models[m])} for m in args.models},
        "preprocessing": preprocessing_params(),
        "global_calibration_per_fold": global_scales,
        "test_calibration_per_fold": {str(r["row"]["subject"]): r["test_scale"] for r in results},
        "own_calibration_per_subject": {str(s): v.tolist() for s, v in cache["own_scales"].items()},
        "trial_index_sha256": sha256(config.TRIAL_INDEX),
        "dataset": {"n_trials": int(len(data["y"])), "n_windows": int(len(cache["F"])),
                    "trials_per_subject": {str(s): int(np.sum(data["subject"] == s)) for s in subjects}},
        "reference_old_subject_split": reference,
        "known_limitations": [
            "MLP early_stopping holds out 10% of the fit windows at random (overlapping windows of the same "
            "trials), so its stopping point is optimistic; this never touches the held-out subject.",
            "Paired Wilcoxon tests are descriptive; no multiple-comparison correction.",
        ],
        "runtime_seconds": time.time() - t_start,
    }
    with open(str(out / "loso_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nModel | acc mean ± std | min | F1 mean ± std | voted strict | coverage")
    for _, r in summary.iterrows():
        print("{:5s} | {:.3f} ± {:.3f} | {:.3f} | {:.3f} ± {:.3f} | {:.3f} | {:.3f}".format(
            r.model.upper(), r.acc_mean, r.acc_std, r.acc_min, r.macro_f1_mean, r.macro_f1_std,
            r.acc_voted_strict_mean, r.coverage_mean))
    print("\nReference: old single subject split (held out S1, S2, S16, S18)")
    for m, v in reference["models"].items():
        if v["old_subject_split_test_acc"] is not None:
            print("  {:4s} old {:.3f} | LOSO all {:.3f} | LOSO on S1/2/16/18 (pooled) {:.3f}".format(
                m, v["old_subject_split_test_acc"], v["loso_mean_acc_all_subjects"],
                v["loso_window_pooled_acc_on_old_held_out"] or float("nan")))
            if not args.smoke and abs(v["loso_minus_old"]) > 0.10:
                print("  WARNING: {} LOSO mean differs from the old subject split by more than 10 points".format(m))
    print("\nOutputs -> {}  (total {:.1f} s)".format(out, report["runtime_seconds"]))
    return {"per_subject": per_subject, "summary": summary}


if __name__ == "__main__":
    main()
