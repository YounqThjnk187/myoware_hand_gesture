"""Tests for the DS1 sEMG processing-stage visualizations."""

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

    def test_make_figures_returns_six_compact_figures_and_ordered_heatmap(self):
        calibration = plot_signals.Calibration([0.5, 1.0, 2.0])
        figures = plot_signals.make_figures(1, 289, self.raw, calibration, "global")
        self.assertEqual(len(figures), 6)
        titles = [figure._suptitle.get_text() for figure in figures]
        self.assertIn("Raw EMG | Mov1: Fist | trial 289", titles[0])
        self.assertIn("Filtering | Mov1: Fist", titles[1])
        self.assertIn("Calibrated EMG", titles[2])
        self.assertIn("Window segmentation", titles[3])
        self.assertIn("Feature trajectories", titles[4])
        self.assertIn("Raw vs filtered", titles[5])
        self.assertEqual(len(figures[0].axes[0].lines), 2)
        self.assertEqual(len(figures[1].axes), 6)
        self.assertEqual(len(figures[1].axes[0].lines), 1)
        self.assertEqual(len(figures[5].axes), 6)
        self.assertEqual([len(ax.lines) for ax in figures[5].axes], [1] * 6)
        self.assertEqual(figures[5].axes[0].get_title(), "Raw input")
        self.assertEqual(figures[5].axes[1].get_title(), "Filtered signal")
        heatmap = figures[4].axes[1].images[0].get_array()
        self.assertEqual(heatmap.shape, (len(config.FEATURE_NAMES), 81))
        labels = [label.get_text() for label in figures[4].axes[3].get_yticklabels()]
        self.assertEqual(labels, list(config.FEATURES) * config.N_CHANNELS)
        self.assertEqual(len(figures[4].axes[2].texts), config.N_CHANNELS)
        self.assertTrue(all(not label.get_text() for label in figures[4].axes[1].get_yticklabels()))
        for figure in figures:
            self.assertLessEqual(figure.get_size_inches()[0], 7.5)
            self.assertLessEqual(figure.get_size_inches()[1], 8.0)
        for figure in figures:
            plt.close(figure)

    def test_cli_writes_six_mov3_pngs_and_prints_captions(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            data_dir = tmp / "dataset"
            out_dir = tmp / "plots"
            data_dir.mkdir()
            rng = np.random.RandomState(4)
            samples = rng.normal(size=(400, 3, 1200)).astype(np.float32)
            scipy.io.savemat(str(data_dir / "Mov3.mat"), {"Mov3": samples})
            index_path = tmp / "trial_index.csv"
            pd.DataFrame(
                [(3, 1, 17)],
                columns=["mov", "trial", "subject"],
            ).to_csv(index_path, index=False)
            model_path = tmp / "model.joblib"
            joblib.dump({
                "global_calibration": [1.0, 1.0, 1.0],
                "calibrations": {17: [1.0, 1.0, 1.0]},
            }, model_path)

            patches = [
                mock.patch.object(config, "DATA_DIR", data_dir),
                mock.patch.object(config, "TRIAL_INDEX", index_path),
            ]
            for patcher in patches:
                patcher.start()
            try:
                code, stdout, stderr = run([
                    "--mov", "3", "--trial", "1", "--model", str(model_path),
                    "--output-dir", str(out_dir), "--zoom-start", "0.1", "--zoom-length", "0.2",
                ])
            finally:
                for patcher in reversed(patches):
                    patcher.stop()

            self.assertEqual(code, 0, stderr)
            self.assertEqual(len(list(out_dir.glob("*.png"))), 6)
            self.assertEqual(stdout.count("Caption: "), 6)
            self.assertTrue(any(path.name == "mov3_trial001_05_features.png" for path in out_dir.glob("*.png")))
            self.assertTrue(any(path.name == "mov3_trial001_06_raw_filtered_waveforms.png" for path in out_dir.glob("*.png")))
            self.assertIn("Rest (Mov3)", stdout)
            self.assertIn("15 windows per trial", stdout)
            self.assertIn("Caption: Raw and filtered waveforms for Rest (Mov3)", stdout.splitlines()[-1])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_cli_rejects_bad_trial_and_zoom(self):
        code, stdout, stderr = run(["--trial", "401"])
        self.assertEqual(code, 2)
        self.assertIn("--trial must be between 1 and 400", stderr)

        code, stdout, stderr = run(["--trial", "1", "--zoom-start", "-0.1"])
        self.assertEqual(code, 2)
        self.assertIn("--zoom-start", stderr)

        code, stdout, stderr = run(["--mov", "6", "--trial", "1"])
        self.assertEqual(code, 2)
        self.assertIn("invalid choice", stderr)

    def test_make_figures_rejects_zoom_outside_trial(self):
        calibration = plot_signals.Calibration([1.0, 1.0, 1.0])
        with self.assertRaisesRegex(plot_signals.PlotError, "beyond trial duration"):
            plot_signals.make_figures(1, 1, self.raw, calibration, "global", 4.4, 0.2)

    def test_zoom_arguments_set_the_zoom_panel_limits(self):
        figure = plot_signals.image_raw(1, 1, self.raw, "global", 0.35, 0.25)
        self.assertAlmostEqual(figure.axes[1].get_xlim()[0], 0.35)
        self.assertAlmostEqual(figure.axes[1].get_xlim()[1], 0.60)
        plt.close(figure)


if __name__ == "__main__":
    unittest.main()
