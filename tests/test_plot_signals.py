"""Tests for the six-image Mov1 sEMG visualization."""

import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.io  # noqa: E402
from scipy import signal  # noqa: E402

from emg_pipeline import config, plot_signals, processing  # noqa: E402


class FixedProbabilityModel:
    classes_ = np.arange(len(config.GESTURES))

    def predict_proba(self, features):
        return np.tile([0.05, 0.05, 0.8, 0.05, 0.05], (len(features), 1))


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            plot_signals.main(argv)
        except SystemExit as error:
            code = error.code
    plt.close("all")
    return code, out.getvalue(), err.getvalue()


class PlotSignalsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(3)
        time = np.arange(4500) / config.FS
        self.raw = (
            rng.normal(size=(3, 4500)) * 0.1
            + 0.3 * np.sin(2 * np.pi * 50 * time)
            + np.array([[0.5], [-1.0], [2.0]])
        )

    def test_filter_stages_match_production_filter(self):
        stages = plot_signals.processing_stages(self.raw)
        expected = processing.filter_emg(self.raw)
        np.testing.assert_allclose(stages["filtered"], expected, rtol=0, atol=1e-12)
        notch, bandpass = plot_signals.split_filter()
        np.testing.assert_array_equal(np.vstack([notch, bandpass]), processing.SOS)
        dc = self.raw - self.raw[:, :config.TRANSIENT].mean(axis=1, keepdims=True)
        np.testing.assert_allclose(stages["notch"], signal.sosfilt(notch, dc, axis=-1))

    def test_analysis_uses_configured_windows_features_and_vote(self):
        stages = plot_signals.processing_stages(self.raw)
        calibrated = stages["filtered"] / np.array([0.5, 1.0, 2.0])[:, None]
        result = plot_signals.analyze(FixedProbabilityModel(), calibrated)
        self.assertEqual(result["windows"].shape, (81, 3, config.WINDOW))
        self.assertEqual(result["features"].shape, (81, len(config.FEATURE_NAMES)))
        self.assertEqual(result["probabilities"].shape, (81, len(config.GESTURES)))
        np.testing.assert_array_equal(result["stable"], np.r_[-1, np.full(80, 2)])
        self.assertEqual(result["final"], 2)

    def test_make_figures_returns_six_descriptive_images(self):
        stages = plot_signals.processing_stages(self.raw)
        calibration = plot_signals.Calibration([0.5, 1.0, 2.0])
        bundle = {
            "model": FixedProbabilityModel(),
            "model_name": "demo",
            "gestures": config.GESTURES,
            "training": {"scope": "all_valid_trials", "n_trials": 1994, "n_windows": 161514},
        }
        figures = plot_signals.make_figures(1, self.raw, calibration, "global", bundle)
        self.assertEqual(len(figures), 6)
        titles = [figure._suptitle.get_text() for figure in figures]
        self.assertIn("01 / 06 — Raw sEMG input", titles[0])
        self.assertIn("02 / 06 — DC offset removal", titles[1])
        self.assertIn("03 / 06 — 50 Hz notch filter", titles[2])
        self.assertIn("04 / 06 — Bandpass filtering", titles[3])
        self.assertIn("05 / 06 — Amplitude calibration", titles[4])
        self.assertIn("06 / 06 — Features", titles[5])
        for figure in figures:
            plt.close(figure)

    def test_cli_writes_exactly_six_mov1_images(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            data_dir = tmp / "dataset"
            out_dir = tmp / "plots"
            data_dir.mkdir()
            rng = np.random.RandomState(4)
            samples = rng.normal(size=(400, 3, 1200)).astype(np.float32)
            scipy.io.savemat(str(data_dir / "Mov1.mat"), {"Mov1": samples})
            index_path = tmp / "trial_index.csv"
            pd.DataFrame(
                [(1, 1, 1)],
                columns=["mov", "trial", "subject"],
            ).to_csv(index_path, index=False)
            model_path = tmp / "model.joblib"
            joblib.dump({
                "model": FixedProbabilityModel(),
                "model_name": "test",
                "gestures": config.GESTURES,
                "global_calibration": [1.0, 1.0, 1.0],
                "calibrations": {1: [1.0, 1.0, 1.0]},
                "training": {"scope": "all_valid_trials", "n_trials": 1, "n_windows": 21},
            }, model_path)

            patches = [
                mock.patch.object(config, "DATA_DIR", data_dir),
                mock.patch.object(config, "TRIAL_INDEX", index_path),
            ]
            for patcher in patches:
                patcher.start()
            try:
                code, stdout, stderr = run([
                    "--trial", "1", "--model", str(model_path), "--output-dir", str(out_dir),
                ])
            finally:
                for patcher in reversed(patches):
                    patcher.stop()

            self.assertEqual(code, 0, stderr)
            self.assertEqual(len(list(out_dir.glob("*.png"))), 6)
            self.assertEqual(len(stdout.splitlines()), 6)
            self.assertFalse((data_dir / "Mov2.mat").exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
