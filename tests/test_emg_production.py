"""Evaluation vs. production (full-data) model in emg_pipeline.train / predict.

Run from the repo root:  python -m unittest discover -s tests -v
Uses a small synthetic dataset written to a temporary cache, so no .mat files are needed.
"""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from emg_pipeline import config, predict, train
from emg_pipeline.dataset import load_dataset
from emg_pipeline.processing import Calibration, filter_emg, preprocessing_params

N_SUBJECTS, REPS, T = 4, 5, 4500
WINDOWS_PER_TRIAL = (T - config.TRANSIENT - config.WINDOW) // config.STEP + 1
CONFLICTS = [(1, 21), (2, 21)]  # the same recording labelled as Mov1 and Mov2


def make_raw():
    """{mov: (n, 3, T)} with gesture-specific channel amplitudes; Mov1/Mov2 get one extra conflicting trial."""
    rng = np.random.RandomState(0)
    amp = 0.2 + rng.uniform(size=(5, 3))
    gain = 0.5 + rng.uniform(size=N_SUBJECTS)
    raw = {}
    for mov in range(1, 6):
        trials = [rng.normal(size=(3, T)) * amp[mov - 1][:, None] * gain[s] for s in range(N_SUBJECTS) for _ in range(REPS)]
        raw[mov] = np.array(trials, dtype=np.float32)
    dup = (rng.normal(size=(3, T)) * 0.5).astype(np.float32)
    for mov, _ in CONFLICTS:
        raw[mov] = np.concatenate([raw[mov], dup[None]])
    return raw


def run_quiet(fn, argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fn(argv)
    return out.getvalue()


class EmgProductionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.raw = make_raw()
        X, mov, trial, subject, rows = [], [], [], [], []
        for m, arr in cls.raw.items():
            for t in range(1, len(arr) + 1):
                s = 1 if (m, t) in CONFLICTS else (t - 1) // REPS + 1
                group = "dup" if (m, t) in CONFLICTS else "G{}_{}".format(m, t)
                X.append(arr[t - 1])
                mov.append(m)
                trial.append(t)
                subject.append(s)
                rows.append((m, t, s, group, 3499, T))
        mov = np.array(mov)
        np.savez(cls.tmp / "cache.npz", X=np.array(X), y=mov - 1, mov=mov, trial=np.array(trial), subject=np.array(subject))
        pd.DataFrame(rows, columns=["mov", "trial", "subject", "group", "start", "length"]).to_csv(
            cls.tmp / "trial_index.csv", index=False)
        cls.patches = [mock.patch.object(config, "DATASET_CACHE", cls.tmp / "cache.npz"),
                       mock.patch.object(config, "TRIAL_INDEX", cls.tmp / "trial_index.csv")]
        for p in cls.patches:
            p.start()

        with contextlib.redirect_stdout(io.StringIO()):
            cls.data = load_dataset()
        cls.paths = {k: str(cls.tmp / v) for k, v in
                     (("model", "model.joblib"), ("report", "report.json"), ("fig", "cm.png"), ("eval", "eval.joblib"))}
        run_quiet(train.main, ["--models", "lda", "--model-out", cls.paths["model"], "--report-out", cls.paths["report"],
                               "--figure-out", cls.paths["fig"], "--eval-model-out", cls.paths["eval"]])
        with open(cls.paths["report"], encoding="utf-8") as f:
            cls.report = json.load(f)
        cls.prod = joblib.load(cls.paths["model"])
        cls.evalm = joblib.load(cls.paths["eval"])
        cls.valid = set(train.trial_keys(np.arange(len(cls.data["y"])), cls.data))

    @classmethod
    def tearDownClass(cls):
        for p in cls.patches:
            p.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_conflicting_trials_are_not_valid(self):
        self.assertEqual(len(self.valid), 5 * N_SUBJECTS * REPS)
        self.assertFalse(self.valid & set(CONFLICTS))
        self.assertEqual(self.report["dataset"]["n_trials_valid"], 100)
        self.assertEqual(self.report["dataset"]["n_trials_excluded_conflicting"], 2)

    def test_report_metrics_come_from_held_out_evaluation(self):
        ev = self.report["evaluation"]
        train_idx, test_idx = train.split(self.data, "trial", config.RANDOM_STATE)
        train_keys, test_keys = set(train.trial_keys(train_idx, self.data)), set(train.trial_keys(test_idx, self.data))
        self.assertFalse(train_keys & test_keys)
        self.assertEqual(train_keys | test_keys, self.valid)
        self.assertEqual(set(map(tuple, ev["test_trials"])), test_keys)
        self.assertEqual((ev["n_train_trials"], ev["n_test_trials"]), (80, 20))

        # The evaluation model saw only train-partition windows ...
        self.assertEqual(self.evalm["training_scope"], "train_partition")
        self.assertEqual(set(map(tuple, self.evalm["trained_trials"])), train_keys)
        self.assertEqual(self.evalm["model"][0].n_samples_seen_, 80 * WINDOWS_PER_TRIAL)
        # ... and the reported metrics are its predictions on the held-out windows.
        calibs = {s: Calibration(c) for s, c in self.evalm["calibrations"].items()}
        filtered = filter_emg(self.data["X"])
        F, g = train.features_for(test_idx, filtered, self.data["subject"], calibs,
                                  Calibration(self.evalm["global_calibration"]))
        pred = self.evalm["model"].predict(F)
        m = ev["models"]["lda"]
        self.assertAlmostEqual(m["test_accuracy"], accuracy_score(self.data["y"][g], pred))
        self.assertAlmostEqual(m["test_f1_macro"], f1_score(self.data["y"][g], pred, average="macro"))

        prod = self.report["production"]
        self.assertEqual(prod["status"], "trained")
        self.assertFalse([k for k in prod if "test" in k or "accuracy" in k or "f1" in k])

    def test_production_model_fit_on_all_valid_trials(self):
        b = self.prod
        self.assertEqual(b["format_version"], 2)
        self.assertEqual(b["model_name"], "lda")
        self.assertEqual(b["training_scope"], "all_valid_trials")
        self.assertEqual(set(map(tuple, b["trained_trials"])), self.valid)
        self.assertEqual(b["model"][0].n_samples_seen_, 100 * WINDOWS_PER_TRIAL)
        t = b["training"]
        self.assertEqual((t["n_trials"], t["n_windows"]), (100, 100 * WINDOWS_PER_TRIAL))
        self.assertEqual((t["n_trials_available"], t["n_windows_available"]), (100, 100 * WINDOWS_PER_TRIAL))
        self.assertEqual((t["n_trials_valid"], t["n_trials_excluded_conflicting"]), (100, 2))
        self.assertEqual(set(map(tuple, b["test_trials"])), set(CONFLICTS))
        self.assertEqual(b["preprocessing"], preprocessing_params())
        self.assertEqual(tuple(b["feature_names"]), config.FEATURE_NAMES)
        ev = b["evaluation"]
        self.assertEqual((ev["split"], ev["n_train_trials"], ev["n_test_trials"]), ("trial", 80, 20))
        self.assertEqual(ev["report"], "report.json")
        self.assertEqual(ev["held_out_metrics_of_evaluation_model"]["test_accuracy"],
                         self.report["evaluation"]["models"]["lda"]["test_accuracy"])
        self.assertEqual(self.report["production"]["training"], t)

    def test_production_calibration_uses_all_trials(self):
        filtered = filter_emg(self.data["X"])
        subject = self.data["subject"]
        expected = {int(s): Calibration.fit(filtered[subject == s]).scale for s in np.unique(subject)}
        self.assertEqual(sorted(self.prod["calibrations"]), sorted(expected))
        for s, scale in expected.items():
            np.testing.assert_allclose(self.prod["calibrations"][s], scale)
        np.testing.assert_allclose(self.prod["global_calibration"], np.median(list(expected.values()), axis=0))
        self.assertEqual(self.prod["calibration"]["trials_per_subject"], {s: 5 * REPS for s in expected})
        self.assertFalse(all(np.allclose(self.prod["calibrations"][s], self.evalm["calibrations"][s]) for s in expected))

    def test_explicit_subsample_is_recorded(self):
        path = str(self.tmp / "sub.joblib")
        run_quiet(train.main, ["--models", "lda", "--production-max-windows", "1000", "--model-out", path,
                               "--report-out", str(self.tmp / "sub.json"), "--figure-out", str(self.tmp / "sub.png")])
        b = joblib.load(path)
        self.assertEqual(b["training_scope"], "subsample_of_valid_trials")
        self.assertEqual((b["training"]["n_windows"], b["training"]["max_windows"]), (1000, 1000))
        self.assertEqual(b["training"]["n_windows_available"], 100 * WINDOWS_PER_TRIAL)
        self.assertEqual(b["model"][0].n_samples_seen_, 1000)
        self.assertEqual(b["training"]["n_trials"], len(b["trained_trials"]))

    def test_metrics_saved_before_refit_and_model_untouched_on_failure(self):
        model_path, report_path = self.tmp / "keep.joblib", self.tmp / "keep.json"
        model_path.write_bytes(b"old model")
        with mock.patch.object(train, "fit_production", side_effect=RuntimeError("refit failed")):
            with self.assertRaises(RuntimeError):
                run_quiet(train.main, ["--models", "lda", "--model-out", str(model_path), "--report-out", str(report_path),
                                       "--figure-out", str(self.tmp / "keep.png")])
        self.assertEqual(model_path.read_bytes(), b"old model")
        with open(str(report_path), encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(report["production"]["status"], "pending")
        self.assertEqual(report["evaluation"]["models"]["lda"]["test_accuracy"],
                         self.report["evaluation"]["models"]["lda"]["test_accuracy"])
        self.assertFalse(list(self.tmp.glob("*.tmp")))

    def predict(self, model_path, mov, trial):
        with mock.patch.object(predict, "load_mov", lambda m: self.raw[m]):
            return run_quiet(predict.main, ["--mov", str(mov), "--trial", str(trial), "--model", str(model_path)])

    def test_predict_with_full_data_bundle(self):
        held_out = sorted(map(tuple, self.report["evaluation"]["test_trials"]))[0]
        out = self.predict(self.paths["model"], *held_out)
        self.assertIn("was used for training: this production model was fit on every valid trial", out)
        self.assertNotIn("held-out examples", out)
        self.assertNotIn("Warning", out)
        self.assertIn("production, all_valid_trials: 100 trials", out)
        self.assertIn("excluded from training", self.predict(self.paths["model"], *CONFLICTS[0]))

    def test_predict_with_evaluation_bundle(self):
        held_out = sorted(map(tuple, self.report["evaluation"]["test_trials"]))[0]
        self.assertNotIn("Note:", self.predict(self.paths["eval"], *held_out))
        trained = sorted(map(tuple, self.evalm["trained_trials"]))[0]
        self.assertIn("was used for training; held-out trials are listed in report.json",
                      self.predict(self.paths["eval"], *trained))

    def test_old_bundle_still_loads(self):
        old_keys = ("model", "model_name", "split", "gestures", "feature_names", "calibrations",
                    "global_calibration", "test_trials")
        path = self.tmp / "old.joblib"
        joblib.dump({k: self.evalm[k] for k in old_keys}, path)
        held_out = sorted(map(tuple, self.evalm["test_trials"]))[0]
        trained = sorted(map(tuple, self.evalm["trained_trials"]))[0]
        out = self.predict(path, *held_out)
        self.assertIn("Model: LDA (split by trial)", out)
        self.assertNotIn("Note:", out)
        self.assertIn("was used for training; held-out examples are listed in", self.predict(path, *trained))


if __name__ == "__main__":
    unittest.main()
