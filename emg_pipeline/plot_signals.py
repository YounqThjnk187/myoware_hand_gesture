"""Plot one Mov1 trial at the main signal-processing stages.

Run from the repository root:
    python -m emg_pipeline.plot_signals --trial 97

The command writes five PNGs: raw EMG, filtered EMG, calibrated EMG,
window segmentation, and the extracted features.
"""

import argparse
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import scipy.io
from scipy import signal

from emg_pipeline import config, processing
from emg_pipeline.dataset import subject_lookup
from emg_pipeline.processing import Calibration

TRIALS_PER_MOV = 400
MOV = 1
CHANNEL_COLORS = ("tab:blue", "tab:orange", "tab:green")
CHANNEL_NAMES = ("Channel 1", "Channel 2", "Channel 3")


class PlotError(Exception):
    """Invalid input or model data reported to the user without a traceback."""


def load_trial(trial):
    """Load one trial from Mov1.mat and validate its channel/sample values."""
    path = config.DATA_DIR / "Mov1.mat"
    if not path.exists():
        raise PlotError("dataset file not found: {}".format(path))
    name = "Mov1"
    info = dict((item[0], item[1]) for item in scipy.io.whosmat(str(path)))
    if name not in info:
        raise PlotError("{} has no variable '{}'".format(path, name))
    shape = info[name]
    if len(shape) != 3 or shape[0] != TRIALS_PER_MOV or shape[1] != config.N_CHANNELS:
        raise PlotError("expected Mov1 shape (400, {}, n_samples), got {}".format(config.N_CHANNELS, shape))
    if shape[2] <= config.TRANSIENT + config.WINDOW:
        raise PlotError("Mov1 trial is too short for configured transient and window sizes")

    data = scipy.io.loadmat(str(path), variable_names=[name])[name]
    raw = np.asarray(data[trial - 1], dtype=np.float64)
    bad = ~np.isfinite(raw)
    if bad.any():
        channel, sample = np.argwhere(bad)[0]
        raise PlotError("Mov1 trial {} contains NaN/Inf at channel {}, sample {}".format(
            trial, channel + 1, sample))
    return raw


def split_filter():
    """Return notch and bandpass SOS sections from the configured cascade."""
    b, a = signal.iirnotch(config.NOTCH_HZ, config.NOTCH_Q, fs=config.FS)
    notch = signal.tf2sos(b, a)
    bandpass = processing.SOS[len(notch):]
    if not np.allclose(processing.SOS[:len(notch)], notch):
        raise PlotError("configured SOS does not start with the expected notch filter")
    return notch, bandpass


def processing_stages(raw):
    """Compute filter stages and verify the final output matches production preprocessing."""
    raw = np.asarray(raw, dtype=np.float64)
    dc_offset = raw[:, :config.TRANSIENT].mean(axis=-1)
    dc = raw - dc_offset[:, None]
    notch_sos, bandpass_sos = split_filter()
    notched = signal.sosfilt(notch_sos, dc, axis=-1)
    bandpass = signal.sosfilt(bandpass_sos, notched, axis=-1)
    filtered = bandpass[:, config.TRANSIENT:]
    expected = processing.filter_emg(raw)
    np.testing.assert_allclose(filtered, expected, rtol=0, atol=1e-12)
    return {"raw": raw, "bandpass": bandpass, "filtered": filtered}


def load_bundle(model_path):
    """Load the model bundle that supplies the pipeline's calibration scales."""
    path = Path(model_path)
    if not path.exists():
        raise PlotError("model bundle not found: {}".format(path))
    bundle = joblib.load(str(path))
    required = ("global_calibration", "calibrations")
    missing = [key for key in required if key not in bundle]
    if missing:
        raise PlotError("model bundle is missing required fields: {}".format(", ".join(missing)))
    return bundle


def resolve_calibration(bundle, trial, use_global):
    """Use the trial's subject scale, or the explicitly selected global scale."""
    if use_global:
        return Calibration(bundle["global_calibration"]), "global"
    lookup = subject_lookup()
    if lookup is None:
        raise PlotError("{} is missing; run tdms_extract or pass --global-calibration".format(config.TRIAL_INDEX))
    subject = lookup.get((MOV, trial))
    if subject is None:
        raise PlotError("Mov1 trial {} has no subject mapping in {}; pass --global-calibration".format(
            trial, config.TRIAL_INDEX))
    scales = bundle["calibrations"]
    scale = scales.get(subject, scales.get(str(subject)))
    if scale is None:
        raise PlotError("model has no calibration for subject {}; pass --global-calibration".format(subject))
    return Calibration(scale), "subject {}".format(subject)


def _time(n, offset=0):
    return (offset + np.arange(n)) / config.FS


def _header(fig, title, description):
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.985)
    fig.text(0.06, 0.018, description, ha="left", va="bottom", fontsize=9,
             wrap=True, bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "0.8"})


def _channel_legend(fig):
    handles = [
        matplotlib.lines.Line2D([0], [0], color=CHANNEL_COLORS[i], lw=1.5,
                                label="{} — {}".format(CHANNEL_NAMES[i], config.CHANNEL_NAMES[i]))
        for i in range(config.N_CHANNELS)
    ]
    fig.legend(handles=handles, loc="upper right", ncol=1, fontsize=8)


def _signal_axes(title, description, figsize=(13, 9)):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(config.N_CHANNELS, 1, figsize=figsize, sharex=True, squeeze=False)
    axes = axes[:, 0]
    _header(fig, title, description)
    _channel_legend(fig)
    for channel, ax in enumerate(axes):
        ax.set_ylabel("{}\n{}".format(CHANNEL_NAMES[channel], config.CHANNEL_NAMES[channel]), fontsize=8)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Time from recording start (seconds)")
    fig.subplots_adjust(left=0.12, right=0.97, top=0.86, bottom=0.14, hspace=0.25)
    return fig, axes


def image_raw(trial, raw):
    fig, axes = _signal_axes(
        "01 / 05 — Raw EMG | Mov1, trial {}".format(trial),
        "Unprocessed input: {} channels × {} samples at {} Hz ({:.3f} s). "
        "This trial's dataset label is Fist.".format(
            raw.shape[0], raw.shape[1], config.FS, raw.shape[1] / config.FS))
    t = _time(raw.shape[-1])
    for ch, ax in enumerate(axes):
        ax.plot(t, raw[ch], color=CHANNEL_COLORS[ch], lw=0.55)
    return fig


def image_filtered(trial, stages):
    import matplotlib.pyplot as plt

    raw, filtered = stages["raw"], stages["filtered"]
    fig, axes = _signal_axes(
        "02 / 05 — Filtered EMG | Mov1, trial {}".format(trial),
        "Production filter chain: remove the mean of the first {} samples, apply a {} Hz notch "
        "and a {}–{} Hz Butterworth bandpass (order {}), then discard the first {} samples "
        "({:.3f} s) of filter transient. Gray = raw input; colored = retained filtered signal.".format(
            config.TRANSIENT, config.NOTCH_HZ, config.BANDPASS_HZ[0], config.BANDPASS_HZ[1],
            config.BUTTER_ORDER, config.TRANSIENT, config.TRANSIENT / config.FS))
    raw_time = _time(raw.shape[-1])
    filtered_time = _time(filtered.shape[-1], config.TRANSIENT)
    for ch, ax in enumerate(axes):
        ax.plot(raw_time, raw[ch], color="0.7", lw=0.5, label="raw")
        ax.plot(filtered_time, filtered[ch], color=CHANNEL_COLORS[ch], lw=0.7, label="filtered")
        ax.axvspan(0, config.TRANSIENT / config.FS, color="red", alpha=0.08)
        ax.legend(loc="upper right", fontsize=7)
    return fig


def image_calibrated(trial, filtered, calibrated, calibration, calibration_source):
    fig, axes = _signal_axes(
        "03 / 05 — Amplitude-calibrated EMG | Mov1, trial {}".format(trial),
        "Per-channel calibration: x_cal[c,n] = x_filtered[c,n] / scale[c]. "
        "Scale source: {}; scale (Ch1, Ch2, Ch3) = {}. Dashed gray = filtered input; "
        "colored = calibrated signal.".format(
            calibration_source, np.array2string(calibration.scale, precision=5)))
    t = _time(filtered.shape[-1], config.TRANSIENT)
    for ch, ax in enumerate(axes):
        ax.plot(t, filtered[ch], color="0.6", ls="--", lw=0.55, label="filtered")
        ax.plot(t, calibrated[ch], color=CHANNEL_COLORS[ch], lw=0.65, label="calibrated")
        ax.legend(loc="upper right", fontsize=7)
    return fig


def image_windowed(trial, calibrated, windows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(config.N_CHANNELS + 1, 1, figsize=(13, 10), sharex=True, squeeze=False)
    axes = axes[:, 0]
    _header(
        fig,
        "04 / 05 — Sliding windows | Mov1, trial {}".format(trial),
        "Calibrated signal divided into {} ms windows with a {} ms step ({}% overlap); "
        "{} windows total. The first five windows are shaded on the signal plots; "
        "the bottom timeline shows every window.".format(
            config.WINDOW * 1000 // config.FS,
            config.STEP * 1000 // config.FS,
            int(100 * (config.WINDOW - config.STEP) / config.WINDOW),
            len(windows)))
    t = _time(calibrated.shape[-1], config.TRANSIENT)
    starts = (config.TRANSIENT + np.arange(len(windows)) * config.STEP) / config.FS
    ends = starts + config.WINDOW / config.FS
    for ch in range(config.N_CHANNELS):
        axes[ch].plot(t, calibrated[ch], color=CHANNEL_COLORS[ch], lw=0.65)
        for start, end in zip(starts[:5], ends[:5]):
            axes[ch].axvspan(start, end, color="tab:purple", alpha=0.08)
        axes[ch].set_ylabel(CHANNEL_NAMES[ch], fontsize=8)
        axes[ch].grid(alpha=0.25)

    axes[-1].hlines(np.arange(len(windows)), starts, ends, color="tab:purple", lw=0.7)
    axes[-1].set_ylim(len(windows), -1)
    axes[-1].set_ylabel("Window index")
    axes[-1].set_yticks([0, len(windows) - 1])
    axes[-1].grid(alpha=0.2)
    axes[-1].set_xlabel("Time from start of original recording (seconds)")
    fig.subplots_adjust(left=0.12, right=0.97, top=0.86, bottom=0.13, hspace=0.24)
    return fig


def image_features(trial, features, n_windows):
    import matplotlib.pyplot as plt

    if features.shape[1] != len(config.FEATURE_NAMES):
        raise PlotError("expected {} features, got {}".format(len(config.FEATURE_NAMES), features.shape[1]))
    if not np.isfinite(features).all():
        raise PlotError("extracted features contain NaN or Inf")

    mean = features.mean(axis=0)
    deviation = features.std(axis=0)
    display = (features - mean) / np.where(deviation > 0, deviation, 1.0)
    fig, ax = plt.subplots(figsize=(15, 10))
    _header(
        fig,
        "05 / 05 — Extracted features | Mov1, trial {}".format(trial),
        "Heatmap of {} features over {} windows. Each feature is z-scored across this trial for display "
        "only because feature units and ranges differ; the classifier still receives the original feature "
        "values. Color scale is limited to ±3 standard deviations.".format(features.shape[1], n_windows))
    image = ax.imshow(
        display.T,
        aspect="auto",
        interpolation="nearest",
        origin="lower",
        extent=(-0.5, n_windows - 0.5, -0.5, len(config.FEATURE_NAMES) - 0.5),
        cmap="coolwarm",
        vmin=-3,
        vmax=3,
    )
    ax.set_yticks(np.arange(len(config.FEATURE_NAMES)))
    ax.set_yticklabels(config.FEATURE_NAMES, fontsize=7)
    for boundary in (len(config.FEATURES), 2 * len(config.FEATURES)):
        ax.axhline(boundary - 0.5, color="black", lw=0.8)
    ax.set_xlabel("Window index")
    ax.set_ylabel("Feature (grouped by channel)")
    ax.set_title("33 features × {} windows (z-score for display only)".format(n_windows))
    fig.colorbar(image, ax=ax, label="Within-trial feature z-score")
    fig.subplots_adjust(left=0.18, right=0.9, top=0.88, bottom=0.12)
    return fig


def make_figures(trial, raw, calibration, calibration_source):
    """Create four signal-stage figures and one feature-summary figure."""
    stages = processing_stages(raw)
    calibrated = calibration.apply(stages["filtered"])
    windows = processing.sliding_windows(calibrated)
    features = processing.extract_features(windows)
    return [
        image_raw(trial, raw),
        image_filtered(trial, stages),
        image_calibrated(trial, stages["filtered"], calibrated, calibration, calibration_source),
        image_windowed(trial, calibrated, windows),
        image_features(trial, features, len(windows)),
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", type=int, required=True, help="1-based trial number from Mov1.mat (1-400)")
    parser.add_argument("--model", default=str(config.MODEL_PATH), help="trained bundle for calibration")
    parser.add_argument("--global-calibration", action="store_true",
                        help="use model's global scale instead of subject calibration")
    parser.add_argument("--output-dir", help="directory for five PNGs (default: artifacts/emg_pipeline/plots)")
    parser.add_argument("--dpi", type=int, default=140)
    parser.add_argument("--show", action="store_true", help="also open the figures in a desktop window")
    args = parser.parse_args(argv)
    if not 1 <= args.trial <= TRIALS_PER_MOV:
        parser.error("--trial must be between 1 and {}".format(TRIALS_PER_MOV))
    if args.dpi < 50:
        parser.error("--dpi must be at least 50")
    if not args.show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    try:
        bundle = load_bundle(args.model)
        calibration, source = resolve_calibration(bundle, args.trial, args.global_calibration)
        raw = load_trial(args.trial)
        figures = make_figures(args.trial, raw, calibration, source)
        output_dir = Path(args.output_dir or config.OUT_DIR / "plots")
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = "mov1_trial{:03d}".format(args.trial)
        names = (
            "01_raw_emg",
            "02_filtered",
            "03_amplitude_calibrated",
            "04_windowed",
            "05_features",
        )
        for name, figure in zip(names, figures):
            path = output_dir / "{}_{}.png".format(stem, name)
            figure.savefig(str(path), dpi=args.dpi, bbox_inches="tight")
            print("Saved {}".format(path))
            if not args.show:
                plt.close(figure)
        if args.show:
            plt.show()
            plt.close("all")
    except PlotError as error:
        parser.exit(2, "error: {}\n".format(error))


if __name__ == "__main__":
    main()
