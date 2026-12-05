"""Plot one Mov1 trial through six stages of the sEMG pipeline.

Run from the repository root:
    python -m emg_pipeline.plot_signals --trial 97

The command writes six detailed PNGs: raw input, DC removal, notch filtering,
bandpass/transient removal, calibration/windowing, and features/prediction.
"""

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import scipy.io
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy import signal

from emg_pipeline import config, processing
from emg_pipeline.dataset import subject_lookup
from emg_pipeline.processing import Calibration
from emg_pipeline.recognizer import vote

TRIALS_PER_MOV = 400
MOV = 1
CHANNEL_COLORS = ("tab:blue", "tab:orange", "tab:green")
CHANNEL_NAMES = ("Channel 1", "Channel 2", "Channel 3")
UNCERTAIN_COLOR = "0.75"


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
    """Compute each causal filter stage without changing the production preprocessing."""
    raw = np.asarray(raw, dtype=np.float64)
    dc_offset = raw[:, :config.TRANSIENT].mean(axis=-1)
    dc = raw - dc_offset[:, None]
    notch_sos, bandpass_sos = split_filter()
    notched = signal.sosfilt(notch_sos, dc, axis=-1)
    bandpass = signal.sosfilt(bandpass_sos, notched, axis=-1)
    filtered = bandpass[:, config.TRANSIENT:]
    expected = processing.filter_emg(raw)
    np.testing.assert_allclose(filtered, expected, rtol=0, atol=1e-12)
    return {
        "raw": raw,
        "dc_offset": dc_offset,
        "dc": dc,
        "notch": notched,
        "bandpass": bandpass,
        "filtered": filtered,
    }


def load_bundle(model_path):
    """Load and minimally validate the classifier/calibration bundle."""
    path = Path(model_path)
    if not path.exists():
        raise PlotError("model bundle not found: {}".format(path))
    bundle = joblib.load(str(path))
    required = ("model", "model_name", "gestures", "global_calibration", "calibrations")
    missing = [key for key in required if key not in bundle]
    if missing:
        raise PlotError("model bundle is missing required fields: {}".format(", ".join(missing)))
    if tuple(bundle["gestures"]) != tuple(config.GESTURES):
        raise PlotError("model gesture labels do not match emg_pipeline.config")
    return bundle


def resolve_calibration(bundle, trial, use_global):
    """Use the exact subject scale from the trial index, or the explicitly selected global scale."""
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


def analyze(model, calibrated):
    """Run the same windows, features, probability threshold and voting used by recognition."""
    windows = processing.sliding_windows(calibrated)
    features = processing.extract_features(windows)
    probabilities = np.asarray(model.predict_proba(features))
    classes = np.asarray(model.classes_)
    if probabilities.shape != (len(features), len(classes)):
        raise PlotError("model returned unexpected probability shape {}".format(probabilities.shape))
    if not np.isfinite(probabilities).all():
        raise PlotError("model returned non-finite probabilities")
    if not np.all(np.isin(classes, np.arange(len(config.GESTURES)))):
        raise PlotError("model class ids do not match configured gesture labels")

    per_window = []
    for probability in probabilities:
        index = int(np.argmax(probability))
        per_window.append(int(classes[index]) if probability[index] >= config.MIN_PROBA else None)
    stable = vote(probabilities, classes)
    valid = [int(label) for label in stable if label is not None]
    final = None
    share = 0.0
    if valid:
        labels, counts = np.unique(valid, return_counts=True)
        final = int(labels[np.argmax(counts)])
        share = float(np.max(counts) / len(stable))
    return {
        "windows": windows,
        "features": features,
        "probabilities": probabilities,
        "classes": classes,
        "per_window": np.asarray([-1 if label is None else label for label in per_window]),
        "stable": np.asarray([-1 if label is None else label for label in stable]),
        "final": final,
        "share": share,
    }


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


def _signal_axes(title, description, rows=3, figsize=(13, 9)):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(rows, 1, figsize=figsize, sharex=True, squeeze=False)
    axes = axes[:, 0]
    _header(fig, title, description)
    _channel_legend(fig)
    for channel, ax in enumerate(axes):
        ax.set_ylabel("{}\n{}".format(CHANNEL_NAMES[channel], config.CHANNEL_NAMES[channel]), fontsize=8)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Time from recording start (seconds)")
    fig.subplots_adjust(left=0.12, right=0.97, top=0.86, bottom=0.14, hspace=0.25)
    return fig, axes


def image_raw(trial, stages):
    raw = stages["raw"]
    fig, axes = _signal_axes(
        "01 / 06 — Raw sEMG input | Mov1, trial {}".format(trial),
        "Input before pipeline processing. Shape: {} channels × {} samples; sampling rate: {} Hz; duration: "
        "{:.3f} s. Blue = channel 1, orange = channel 2, green = channel 3. "
        "This trial's dataset label is Fist.".format(
            raw.shape[0], raw.shape[1], config.FS, raw.shape[1] / config.FS))
    t = _time(raw.shape[-1])
    for ch, ax in enumerate(axes):
        ax.plot(t, raw[ch], color=CHANNEL_COLORS[ch], lw=0.55)
        ax.set_ylabel("{}\n{}".format(CHANNEL_NAMES[ch], config.CHANNEL_NAMES[ch]), fontsize=8)
    return fig


def image_dc(trial, stages):
    raw, dc = stages["raw"], stages["dc"]
    fig, axes = _signal_axes(
        "02 / 06 — DC offset removal | Mov1, trial {}".format(trial),
        "For each channel, offset[c] = mean(raw[c, 0:{}]) over the first {} samples; "
        "x_dc[c,n] = raw[c,n] − offset[c]. Offsets (Ch1, Ch2, Ch3): {}. "
        "Dashed gray = input; solid channel color = after DC removal.".format(
            config.TRANSIENT, config.TRANSIENT, np.array2string(stages["dc_offset"], precision=5)))
    t = _time(raw.shape[-1])
    for ch, ax in enumerate(axes):
        ax.plot(t, raw[ch], color="0.55", ls="--", lw=0.6, label="before DC removal")
        ax.plot(t, dc[ch], color=CHANNEL_COLORS[ch], lw=0.65, label="after DC removal")
        ax.legend(loc="upper right", fontsize=7)
    return fig


def image_notch(trial, stages):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(config.N_CHANNELS, 2, figsize=(14, 9), squeeze=False)
    _header(fig, "03 / 06 — 50 Hz notch filter | Mov1, trial {}".format(trial),
            "Causal IIR notch: center = {:.1f} Hz, Q = {:.1f}; SOS filtering via sosfilt. "
            "Left: time-domain input after DC removal (dashed) and notch output (solid). "
            "Right: Welch PSD after the initial {} transient samples; the 50 Hz component should be attenuated. "
            "PSD unit: dataset-units²/Hz.".format(config.NOTCH_HZ, config.NOTCH_Q, config.TRANSIENT))
    t = _time(stages["dc"].shape[-1])
    for ch in range(config.N_CHANNELS):
        before = stages["dc"][ch]
        after = stages["notch"][ch]
        axes[ch, 0].plot(t, before, color="0.55", ls="--", lw=0.55, label="DC removed")
        axes[ch, 0].plot(t, after, color=CHANNEL_COLORS[ch], lw=0.65, label="after notch")
        axes[ch, 0].set_ylabel(CHANNEL_NAMES[ch])
        axes[ch, 0].grid(alpha=0.25)
        f, p_before = signal.welch(before[config.TRANSIENT:], fs=config.FS,
                                   nperseg=min(config.FS, len(before) - config.TRANSIENT))
        _, p_after = signal.welch(after[config.TRANSIENT:], fs=config.FS,
                                  nperseg=min(config.FS, len(after) - config.TRANSIENT))
        axes[ch, 1].semilogy(f, p_before, color="0.55", ls="--", lw=0.8, label="DC removed")
        axes[ch, 1].semilogy(f, p_after, color=CHANNEL_COLORS[ch], lw=0.9, label="after notch")
        axes[ch, 1].axvline(config.NOTCH_HZ, color="red", ls=":", lw=0.9)
        axes[ch, 1].set_xlim(0, config.FS / 2)
        axes[ch, 1].set_ylabel("PSD (units²/Hz)")
        axes[ch, 1].grid(alpha=0.25, which="both")
    axes[-1, 0].set_xlabel("Time (seconds)")
    axes[-1, 1].set_xlabel("Frequency (Hz)")
    axes[0, 0].legend(loc="upper right", fontsize=7)
    axes[0, 1].legend(loc="upper right", fontsize=7)
    fig.text(0.5, 0.88, "Waveform before / after notch", ha="center", fontsize=9)
    fig.text(0.75, 0.88, "Power spectral density", ha="center", fontsize=9)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.83, bottom=0.12, hspace=0.3, wspace=0.18)
    return fig


def image_bandpass(trial, stages):
    import matplotlib.pyplot as plt

    fig, axes = _signal_axes(
        "04 / 06 — Bandpass filtering and transient removal | Mov1, trial {}".format(trial),
        "After notch, apply causal Butterworth bandpass: order {}, passband {}–{} Hz. "
        "The first {} samples ({:.3f} s) are discarded as filter transient. "
        "Dashed gray = full bandpass output; colored line = retained output, aligned to original time. "
        "The retained signal is exactly processing.filter_emg(raw).".format(
            config.BUTTER_ORDER, config.BANDPASS_HZ[0], config.BANDPASS_HZ[1],
            config.TRANSIENT, config.TRANSIENT / config.FS))
    t = _time(stages["bandpass"].shape[-1])
    cut = config.TRANSIENT / config.FS
    for ch, ax in enumerate(axes):
        ax.plot(t, stages["bandpass"][ch], color="0.65", ls="--", lw=0.55, label="before transient crop")
        ax.plot(_time(stages["filtered"].shape[-1], config.TRANSIENT), stages["filtered"][ch],
                color=CHANNEL_COLORS[ch], lw=0.7, label="retained output")
        ax.axvspan(0, cut, color="red", alpha=0.1, label="discarded transient" if ch == 0 else None)
        ax.set_xlim(0, t[-1])
        ax.legend(loc="upper right", fontsize=7)
    return fig


def image_calibration_windows(trial, stages, calibration, calibration_source):
    import matplotlib.pyplot as plt

    calibrated = calibration.apply(stages["filtered"])
    windows = processing.sliding_windows(calibrated)
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True, squeeze=False)
    axes = axes[:, 0]
    _header(fig, "05 / 06 — Amplitude calibration and sliding windows | Mov1, trial {}".format(trial),
            "Calibration: x_cal[c,n] = x_filtered[c,n] / scale[c]. Source: {}; scale (Ch1, Ch2, Ch3) = {}. "
            "Window = {} samples ({} ms), step = {} samples ({} ms), overlap = {}%; "
            "this trial produces {} windows. Top panels: filtered input (dashed) versus calibrated signal (solid). "
            "Bottom: every window's span; neighboring windows overlap.".format(
                calibration_source, np.array2string(calibration.scale, precision=5),
                config.WINDOW, config.WINDOW * 1000 // config.FS,
                config.STEP, config.STEP * 1000 // config.FS,
                int(100 * (config.WINDOW - config.STEP) / config.WINDOW), len(windows)))
    t = _time(stages["filtered"].shape[-1], config.TRANSIENT)
    for ch in range(config.N_CHANNELS):
        axes[ch].plot(t, stages["filtered"][ch], color="0.6", ls="--", lw=0.55, label="before calibration")
        axes[ch].plot(t, calibrated[ch], color=CHANNEL_COLORS[ch], lw=0.65, label="after calibration")
        axes[ch].set_ylabel(CHANNEL_NAMES[ch])
        axes[ch].grid(alpha=0.25)
        axes[ch].legend(loc="upper right", fontsize=7)

    starts = (config.TRANSIENT + np.arange(len(windows)) * config.STEP) / config.FS
    ends = starts + config.WINDOW / config.FS
    axes[3].hlines(np.arange(len(windows)), starts, ends, color="tab:blue", lw=0.7)
    axes[3].set_ylim(len(windows), -1)
    axes[3].set_ylabel("Window index")
    axes[3].set_yticks([0, len(windows) - 1])
    axes[3].grid(alpha=0.2)
    axes[-1].set_xlabel("Time from start of original recording (seconds)")
    fig.subplots_adjust(left=0.12, right=0.97, top=0.86, bottom=0.13, hspace=0.24)
    return fig, calibrated, windows


def image_features_prediction(trial, bundle, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(14, 12), squeeze=False)
    axes = axes[:, 0]
    classes = output["classes"]
    times = (config.TRANSIENT + np.arange(len(output["windows"])) * config.STEP + config.WINDOW) / config.FS
    features = output["features"]
    deviation = features.std(axis=0)
    display = (features - features.mean(axis=0)) / np.where(deviation > 0, deviation, 1.0)
    image = axes[0].imshow(display.T, aspect="auto", interpolation="nearest", origin="lower",
                           extent=(times[0], times[-1], -0.5, len(config.FEATURE_NAMES) - 0.5),
                           cmap="coolwarm")
    axes[0].set_yticks(np.arange(len(config.FEATURE_NAMES)))
    axes[0].set_yticklabels(config.FEATURE_NAMES, fontsize=6)
    axes[0].set_ylabel("Feature")
    axes[0].set_title("33 features × {} windows (z-score is for display only)".format(len(features)))
    fig.colorbar(image, ax=axes[0], label="within-trial feature z-score")

    colors = plt.get_cmap("tab10").colors[:len(config.GESTURES)]
    for col, class_id in enumerate(classes):
        axes[1].plot(times, output["probabilities"][:, col], color=colors[int(class_id)],
                     label=config.GESTURES[int(class_id)], lw=1.0)
    axes[1].axhline(config.MIN_PROBA, color="black", ls=":", lw=0.9,
                    label="confidence threshold = {:.2f}".format(config.MIN_PROBA))
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Probability")
    axes[1].set_title("Classifier probabilities for each 200 ms window")
    axes[1].legend(loc="upper right", ncol=3, fontsize=8)
    axes[1].grid(alpha=0.25)

    labels = config.GESTURES
    palette = [UNCERTAIN_COLOR] + list(colors)
    cmap = ListedColormap(palette)
    norm = BoundaryNorm(np.arange(-1.5, len(labels) + 0.5, 1), cmap.N)
    left = times[0] - config.STEP / (2 * config.FS)
    right = times[-1] + config.STEP / (2 * config.FS)
    axes[2].imshow(np.vstack([output["per_window"], output["stable"]]), aspect="auto",
                   interpolation="nearest", origin="upper", extent=(left, right, 2, 0), cmap=cmap, norm=norm)
    axes[2].set_yticks([0.5, 1.5])
    axes[2].set_yticklabels(["per-window", "after voting"])
    axes[2].set_xlabel("Time from start of original recording (seconds)")
    axes[2].set_title("Gray = uncertain; color = predicted gesture after confidence threshold / vote")
    final = output["final"]
    name = "none (no confident decisions)" if final is None else labels[final]
    training = bundle.get("training", {})
    train_desc = "{}; {} trials / {} windows".format(
        training.get("scope", bundle.get("training_scope", "training scope unknown")),
        training.get("n_trials", "n/a"), training.get("n_windows", "n/a"))
    _header(
        fig,
        "06 / 06 — Features → classifier → confidence → voting | Mov1, trial {}".format(trial),
        "Model: {} ({}) | final prediction: {} ({:.0%} of all windows) | true dataset label: Fist. "
        "Post-processing: argmax probability must be ≥ {:.2f}; majority vote over {} windows; "
        "final label is the most frequent stable decision. Model training: {}. "
        "This dataset trial may have been used for model fitting; this plot illustrates inference, "
        "not an independent accuracy measurement.".format(
            bundle["model_name"].upper(), type(bundle["model"]).__name__, name, output["share"],
            config.MIN_PROBA, config.VOTE_N, train_desc))
    fig.subplots_adjust(left=0.14, right=0.92, top=0.88, bottom=0.12, hspace=0.45)
    return fig


def make_figures(trial, raw, calibration, calibration_source, bundle):
    """Create exactly six figures, one for each high-level pipeline phase."""
    stages = processing_stages(raw)
    calibrated = calibration.apply(stages["filtered"])
    output = analyze(bundle["model"], calibrated)
    figures = [
        image_raw(trial, stages),
        image_dc(trial, stages),
        image_notch(trial, stages),
        image_bandpass(trial, stages),
    ]
    calibration_figure, _, _ = image_calibration_windows(
        trial, stages, calibration, calibration_source)
    figures.append(calibration_figure)
    figures.append(image_features_prediction(trial, bundle, output))
    return figures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", type=int, required=True, help="1-based trial number from Mov1.mat (1-400)")
    parser.add_argument("--model", default=str(config.MODEL_PATH), help="trained bundle for calibration and prediction")
    parser.add_argument("--global-calibration", action="store_true",
                        help="use model's global scale instead of subject calibration")
    parser.add_argument("--output-dir", help="directory for six PNGs (default: artifacts/emg_pipeline/plots)")
    parser.add_argument("--dpi", type=int, default=140)
    parser.add_argument("--show", action="store_true", help="also open the six figures in a desktop window")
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
        figures = make_figures(args.trial, raw, calibration, source, bundle)
        output_dir = Path(args.output_dir or config.OUT_DIR / "plots")
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = "mov1_trial{:03d}".format(args.trial)
        names = (
            "01_raw_input",
            "02_dc_removal",
            "03_notch_filter",
            "04_bandpass_transient",
            "05_calibration_windowing",
            "06_features_prediction",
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
