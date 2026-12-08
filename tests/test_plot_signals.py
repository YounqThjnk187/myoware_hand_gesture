"""Tests for the Mov1 sEMG processing-stage visualizations."""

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

from emg_pipeline import config, plot_signals, processing  # noqa: E402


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

    def test_make_figures_returns_four_signal_stages_and_feature_heatmap(self):
        calibration = plot_signals.Calibration([0.5, 1.0, 2.0])
        figures = plot_signals.make_figures(1, self.raw, calibration, "global")
        self.assertEqual(len(figures), 5)
        titles = [figure._suptitle.get_text() for figure in figures]
        self.assertIn("01 / 05 — Raw EMG", titles[0])
        self.assertIn("02 / 05 — Filtered EMG", titles[1])
        self.assertIn("03 / 05 — Amplitude-calibrated EMG", titles[2])
        self.assertIn("04 / 05 — Sliding windows", titles[3])
        self.assertIn("05 / 05 — Extracted features", titles[4])
        heatmap = figures[4].axes[0].images[0].get_array()
        self.assertEqual(heatmap.shape, (len(config.FEATURE_NAMES), 81))
        for figure in figures:
            plt.close(figure)

    def test_cli_writes_four_signal_images_and_feature_heatmap(self):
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
                "global_calibration": [1.0, 1.0, 1.0],
                "calibrations": {1: [1.0, 1.0, 1.0]},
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
            self.assertEqual(len(list(out_dir.glob("*.png"))), 5)
            self.assertEqual(len(stdout.splitlines()), 5)
            self.assertTrue(any(path.name.endswith("_05_features.png") for path in out_dir.glob("*.png")))
            self.assertFalse((data_dir / "Mov2.mat").exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
