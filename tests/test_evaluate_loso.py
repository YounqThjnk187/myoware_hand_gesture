"""Leakage and cache checks of emg_pipeline.evaluate_loso on a small synthetic dataset.

Run from the repo root:  python -m unittest discover -s tests -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from emg_pipeline import config, evaluate_loso, train
from emg_pipeline.processing import filter_emg

N_SUBJECTS, REPS, T = 4, 3, 4500


def make_data():
    rng = np.random.RandomState(1)
    amp = 0.2 + rng.uniform(size=(5, 3))
    gain = 0.5 + rng.uniform(size=(N_SUBJECTS, 3))
    X, y, subject = [], [], []
    for s in range(N_SUBJECTS):
        for c in range(5):
            for _ in range(REPS):
                X.append(rng.normal(size=(3, T)) * (amp[c] * gain[s])[:, None])
                y.append(c)
                subject.append(s + 1)
    n = len(y)
    return {"X": np.array(X, dtype=np.float32), "y": np.array(y), "subject": np.array(subject),
            "mov": np.array(y) + 1, "trial": np.arange(1, n + 1)}


class LosoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_data()
        cls.filtered = filter_emg(cls.data["X"])
        cls.cache = evaluate_loso.prepare(cls.data, cls.filtered)
        cls.test_subject = int(np.random.RandomState(0).randint(1, N_SUBJECTS + 1))

    def test_global_calibration_is_median_of_train_subjects_only(self):
        f = evaluate_loso.fold_inputs(self.test_subject, self.data, self.filtered, self.cache)
        train_subjects = [s for s in range(1, N_SUBJECTS + 1) if s != self.test_subject]
        self.assertEqual(f["train_subjects"], train_subjects)
        own = self.cache["own_scales"]
        np.testing.assert_array_equal(f["global_scale"], np.median([own[s] for s in train_subjects], axis=0))
        # Must differ from the median including the test subject, otherwise the check proves nothing.
        self.assertFalse(np.allclose(f["global_scale"], np.median(list(own.values()), axis=0)))

    def test_cached_train_features_match_recomputation(self):
        f = evaluate_loso.fold_inputs(self.test_subject, self.data, self.filtered, self.cache)
        subject = self.data["subject"]
        train_idx = np.flatnonzero(subject != self.test_subject)
        calibs, global_calib = train.fit_calibrations(self.filtered, subject, train_idx)
        F, g = train.features_for(train_idx, self.filtered, subject, calibs, global_calib)
        np.testing.assert_array_equal(f["g_tr"], g)
        self.assertTrue(np.allclose(f["F_tr"], F))
        self.assertFalse(np.any(subject[f["g_tr"]] == self.test_subject))
        self.assertTrue(np.all(subject[f["g_te"]] == self.test_subject))

    def test_fit_sets_exclude_test_subject(self):
        for name in ("lda", "knn"):
            r = evaluate_loso.run_task(self.test_subject, name, self.data, self.filtered, self.cache,
                                       n_fit_windows=300, sampling="stratified", seed=0,
                                       rf_single_thread=True, diag_predict=True)
            self.assertNotIn(self.test_subject, r["fit_subjects"])
            self.assertEqual(r["row"]["n_windows"], 5 * REPS * len(self.cache["F"]) // len(self.data["y"]))
        self.assertEqual(r["row"]["n_fit_windows"], 300)

    def test_stratified_subsample_is_proportional(self):
        strata = np.repeat([0, 1, 2], [600, 300, 100])
        sel = evaluate_loso.stratified_subsample(strata, 100, np.random.RandomState(0))
        self.assertEqual(len(sel), 100)
        np.testing.assert_array_equal(np.bincount(strata[sel]), [60, 30, 10])

    def test_uniform_subsample_reproduces_train_evaluate(self):
        n = config.MAX_CV_SAMPLES * 2
        rng = np.random.RandomState(42)
        train.subsample(n, config.MAX_CV_SAMPLES, rng)
        expected = train.subsample(n, 500, rng)
        got = evaluate_loso.fit_subsample(np.zeros(n, int), np.zeros(n, int), 500, "uniform", 42)
        np.testing.assert_array_equal(got, expected)


    # ---------------------------------------------------------------- --calibration oracle
    def test_default_calibration_is_global(self):
        self.assertEqual(evaluate_loso.parse_args([]).calibration, "global")
        a = evaluate_loso.fold_inputs(self.test_subject, self.data, self.filtered, self.cache)
        b = evaluate_loso.fold_inputs(self.test_subject, self.data, self.filtered, self.cache, "global")
        np.testing.assert_array_equal(a["F_te"], b["F_te"])
        np.testing.assert_array_equal(a["test_scale"], a["global_scale"])

    def test_oracle_changes_only_the_test_subject_scale(self):
        glob = evaluate_loso.fold_inputs(self.test_subject, self.data, self.filtered, self.cache, "global")
        orac = evaluate_loso.fold_inputs(self.test_subject, self.data, self.filtered, self.cache, "oracle")
        # Train side identical: same features, same global calibration, same train subjects.
        np.testing.assert_array_equal(orac["F_tr"], glob["F_tr"])
        np.testing.assert_array_equal(orac["g_tr"], glob["g_tr"])
        np.testing.assert_array_equal(orac["global_scale"], glob["global_scale"])
        self.assertEqual(orac["train_subjects"], glob["train_subjects"])
        # Test side: own scale from all of the subject's own trials, i.e. exactly its cached features.
        own = self.cache["own_scales"][self.test_subject]
        np.testing.assert_array_equal(orac["test_scale"], own)
        self.assertFalse(np.allclose(own, glob["global_scale"]))
        mask = self.data["subject"][self.cache["g"]] == self.test_subject
        np.testing.assert_array_equal(orac["g_te"], self.cache["g"][mask])
        self.assertTrue(np.allclose(orac["F_te"], self.cache["F"][mask]))
        self.assertFalse(np.allclose(orac["F_te"], glob["F_te"]))
        with self.assertRaises(ValueError):
            evaluate_loso.fold_inputs(self.test_subject, self.data, self.filtered, self.cache, "bogus")

    # ---------------------------------------------------------------- --save-proba
    def test_run_task_returns_proba_only_on_request(self):
        kw = dict(n_fit_windows=300, sampling="stratified", seed=0, rf_single_thread=True, diag_predict=True)
        r0 = evaluate_loso.run_task(self.test_subject, "lda", self.data, self.filtered, self.cache, **kw)
        self.assertNotIn("proba", r0)
        r = evaluate_loso.run_task(self.test_subject, "lda", self.data, self.filtered, self.cache,
                                   return_proba=True, **kw)
        self.assertEqual(r["row"], dict(r0["row"], fit_seconds=r["row"]["fit_seconds"],
                                        predict_seconds=r["row"]["predict_seconds"]))
        self.assertEqual(r["proba"].shape, (r["row"]["n_windows"], 5))
        np.testing.assert_allclose(r["proba"].sum(axis=1), 1.0)
        y_te = self.data["y"][r["g_te"]]
        self.assertAlmostEqual(np.mean(np.argmax(r["proba"], axis=1) == y_te), r["row"]["acc"])

    # ---------------------------------------------------------------- --exclude-subjects
    def test_exclude_subjects_removes_every_trial(self):
        d = evaluate_loso.exclude_subjects(self.data, [2])
        self.assertNotIn(2, d["subject"])
        self.assertEqual(len(d["y"]), len(self.data["y"]) - 5 * REPS)
        self.assertEqual(set(d), set(self.data))
        self.assertIs(evaluate_loso.exclude_subjects(self.data, []), self.data)
        with self.assertRaises(ValueError):
            evaluate_loso.exclude_subjects(self.data, [99])
        filtered = filter_emg(d["X"])
        cache = evaluate_loso.prepare(d, filtered)
        self.assertNotIn(2, cache["own_scales"])
        f = evaluate_loso.fold_inputs(1, d, filtered, cache)
        self.assertEqual(f["train_subjects"], [3, 4])
        np.testing.assert_array_equal(
            f["global_scale"], np.median([self.cache["own_scales"][s] for s in (3, 4)], axis=0))

    # ---------------------------------------------------------------- end to end, all three flags
    def test_main_with_new_flags(self):
        data = {k: v.copy() for k, v in self.data.items()}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(evaluate_loso, "load_dataset", return_value=data):
            out = Path(tmp)
            res = evaluate_loso.main(["--models", "lda", "--n-fit-windows", "300", "--calibration", "oracle",
                                      "--save-proba", "--exclude-subjects", "2", "--out-dir", str(out)])
            ps = res["per_subject"]
            self.assertEqual(sorted(ps.subject), [1, 3, 4])
            rep = json.loads((out / "loso_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["calibration"], "oracle")
            self.assertEqual(rep["excluded_subjects"], [2])
            self.assertEqual(rep["protocol"]["folds"], [1, 3, 4])
            for s in ("1", "3", "4"):
                self.assertEqual(rep["test_calibration_per_fold"][s], rep["own_calibration_per_subject"][s])
            with np.load(out / "proba_lda.npz") as z:
                self.assertEqual(z["proba"].shape, (int(ps.n_windows.sum()), 5))
                self.assertEqual(sorted(np.unique(z["subject"])), [1, 3, 4])
                self.assertEqual(int(z["window"].max()) + 1, int(ps.n_windows.iloc[0] // ps.n_trials.iloc[0]))
                for s in (1, 3, 4):
                    m = z["subject"] == s
                    acc = np.mean(np.argmax(z["proba"][m], axis=1) == z["y_true"][m])
                    self.assertAlmostEqual(acc, float(ps[ps.subject == s].acc.iloc[0]))
                # (mov, trial) of every window maps back to the same subject and label in the dataset.
                key = {(int(m), int(t)): (int(s), int(y)) for m, t, s, y in
                       zip(data["mov"], data["trial"], data["subject"], data["y"])}
                for m, t, s, y in zip(z["mov"], z["trial"], z["subject"], z["y_true"]):
                    self.assertEqual(key[(int(m), int(t))], (int(s), int(y)))
            pd.read_csv(out / "loso_per_subject.csv")

    def test_main_default_report_marks_global(self):
        data = {k: v.copy() for k, v in self.data.items()}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(evaluate_loso, "load_dataset", return_value=data):
            out = Path(tmp)
            evaluate_loso.main(["--models", "lda", "--out-dir", str(out)])
            rep = json.loads((out / "loso_report.json").read_text(encoding="utf-8"))
            self.assertEqual((rep["calibration"], rep["excluded_subjects"], rep["save_proba"]), ("global", [], False))
            self.assertEqual(rep["test_calibration_per_fold"], rep["global_calibration_per_fold"])
            self.assertFalse(list(out.glob("proba_*.npz")))


if __name__ == "__main__":
    unittest.main()
