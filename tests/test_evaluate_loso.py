"""Leakage and cache checks of emg_pipeline.evaluate_loso on a small synthetic dataset.

Run from the repo root:  python -m unittest discover -s tests -v
"""

import unittest

import numpy as np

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


if __name__ == "__main__":
    unittest.main()
