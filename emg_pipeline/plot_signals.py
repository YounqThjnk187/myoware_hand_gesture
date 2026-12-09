"""Plot one DS1 EMG trial at the main signal-processing stages.

Run from the repository root, for example:
    python -m emg_pipeline.plot_signals --trial 289
    python -m emg_pipeline.plot_signals --mov 3 --trial 100 --format pdf

Six figures are saved; report-ready captions are printed to stdout.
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
CHANNEL_COLORS = ("tab:blue", "tab:orange", "tab:green")
WINDOW_COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple")
DEFAULT_ZOOM_START = 1.0
DEFAULT_ZOOM_LENGTH = 0.5


class PlotError(Exception):
    """Invalid input or model data reported to the user without a traceback."""


def load_trial(mov, trial):
    """Load one trial from MovN.mat and validate its channel/sample values."""
    if not 1 <= mov <= len(config.GESTURES):
        raise PlotError("--mov must be between 1 and {}".format(len(config.GESTURES)))
    path = config.DATA_DIR / "Mov{}.mat".format(mov)
    if not path.exists():
        raise PlotError("dataset file not found: {}".format(path))
    name = "Mov{}".format(mov)
    info = dict((item[0], item[1]) for item in scipy.io.whosmat(str(path)))
    if name not in info:
        raise PlotError("{} has no variable '{}'".format(path, name))
    shape = info[name]
    if len(shape) != 3 or shape[0] != TRIALS_PER_MOV or shape[1] != config.N_CHANNELS:
        raise PlotError("expected {} shape (400, {}, n_samples), got {}".format(
            name, config.N_CHANNELS, shape))
    if shape[2] <= config.TRANSIENT + config.WINDOW:
        raise PlotError("{} trial is too short for configured transient and window sizes".format(name))

    data = scipy.io.loadmat(str(path), variable_names=[name])[name]
    raw = np.asarray(data[trial - 1], dtype=np.float64)
    bad = ~np.isfinite(raw)
    if bad.any():
        channel, sample = np.argwhere(bad)[0]
        raise PlotError("Mov{} trial {} contains NaN/Inf at channel {}, sample {}".format(
            mov, trial, channel + 1, sample))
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
    return {"raw": raw, "dc": dc, "notched": notched, "bandpass": bandpass, "filtered": filtered}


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


def resolve_calibration(bundle, mov, trial, use_global):
    """Use the trial's subject scale, or the explicitly selected global scale."""
    if use_global:
        return Calibration(bundle["global_calibration"]), "global"
    lookup = subject_lookup()
    if lookup is None:
        raise PlotError("{} is missing; run tdms_extract or pass --global-calibration".format(config.TRIAL_INDEX))
    subject = lookup.get((mov, trial))
    if subject is None:
        raise PlotError("Mov{} trial {} has no subject mapping in {}; pass --global-calibration".format(
            mov, trial, config.TRIAL_INDEX))
    scales = bundle["calibrations"]
    scale = scales.get(subject, scales.get(str(subject)))
    if scale is None:
        raise PlotError("model has no calibration for subject {}; pass --global-calibration".format(subject))
    return Calibration(scale), "subject {}".format(subject)


def _time(n, offset=0):
    return (offset + np.arange(n)) / config.FS


def _window_centers(n_windows, offset=config.TRANSIENT):
    return (offset + config.WINDOW / 2.0 + np.arange(n_windows) * config.STEP) / config.FS


def _validate_zoom(raw, zoom_start, zoom_length):
    if not np.isfinite(zoom_start) or zoom_start < 0:
        raise PlotError("--zoom-start must be a finite nonnegative number")
    if not np.isfinite(zoom_length) or zoom_length <= 0:
        raise PlotError("--zoom-length must be a finite positive number")
    duration = raw.shape[-1] / float(config.FS)
    if zoom_start + zoom_length > duration:
        raise PlotError("zoom interval ends at {:.3f} s, beyond trial duration {:.3f} s".format(
            zoom_start + zoom_length, duration))


def _title(stage, mov, trial, calibration_source):
    title = "{} | Mov{}: {} | trial {}".format(stage, mov, config.GESTURES[mov - 1], trial)
    if calibration_source.startswith("subject "):
        title += " | {}".format(calibration_source)
    return title


def _channel_label(channel):
    prefix = "Ch{} ".format(channel + 1)
    name = config.CHANNEL_NAMES[channel]
    if name.startswith(prefix):
        name = name[len(prefix):]
    return "Ch{}\n{}".format(channel + 1, name)


def _style_axis(ax):
    ax.grid(True, alpha=0.22, linewidth=0.5)
    ax.tick_params(axis="both", labelsize=8, length=3)


def image_raw(mov, trial, raw, calibration_source, zoom_start=DEFAULT_ZOOM_START,
              zoom_length=DEFAULT_ZOOM_LENGTH):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(7.4, 6.4), sharex="col", squeeze=False,
                             constrained_layout=True)
    fig.suptitle(_title("Raw EMG", mov, trial, calibration_source), fontsize=10, fontweight="bold")
    time = _time(raw.shape[-1])
    rms = processing.window_rms(raw)
    centers = _window_centers(len(rms), offset=0)
    for channel in range(config.N_CHANNELS):
        full, zoom = axes[channel]
        color = CHANNEL_COLORS[channel]
        full.plot(time, raw[channel], color=color, alpha=0.55, linewidth=0.45)
        full.plot(centers, rms[:, channel], color=color, alpha=0.78, linewidth=1.25,
                  label="200 ms moving RMS" if channel == 0 else None)
        full.axvspan(zoom_start, zoom_start + zoom_length, color="0.4", alpha=0.12,
                     label="Zoomed interval" if channel == 0 else None)
        zoom.plot(time, raw[channel], color=color, linewidth=0.65)
        zoom.plot(centers, rms[:, channel], color=color, alpha=0.75, linewidth=1.2)
        full.set_xlim(0, time[-1] + 1.0 / config.FS)
        zoom.set_xlim(zoom_start, zoom_start + zoom_length)
        full.set_ylabel("{}\nAmplitude (V)".format(_channel_label(channel)), fontsize=8)
        zoom.set_ylabel("Amplitude (V)", fontsize=8)
        _style_axis(full)
        _style_axis(zoom)
    axes[0, 0].set_title("Full trial", fontsize=8)
    axes[0, 1].set_title("Zoom: {:.2f} to {:.2f} s".format(zoom_start, zoom_start + zoom_length), fontsize=8)
    axes[0, 0].legend(loc="upper right", fontsize=8, frameon=True)
    axes[-1, 0].set_xlabel("Time (s)", fontsize=8)
    axes[-1, 1].set_xlabel("Time (s)", fontsize=8)
    return fig


def image_filtered(mov, trial, stages, calibration_source, zoom_start=DEFAULT_ZOOM_START,
                   zoom_length=DEFAULT_ZOOM_LENGTH):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(3, 2, figsize=(7.4, 6.4), sharex="col", squeeze=False,
                             constrained_layout=True)
    fig.suptitle(_title("Filtering", mov, trial, calibration_source), fontsize=10, fontweight="bold")
    retained_raw = stages["dc"][:, config.TRANSIENT:]
    retained_filtered = stages["filtered"]
    filtered_time = _time(retained_filtered.shape[-1], config.TRANSIENT)
    nperseg = min(1024, retained_raw.shape[-1])
    transient_patch = Patch(facecolor="tab:red", alpha=0.16,
                            label="Discarded transient: 0-{:.3f} s".format(config.TRANSIENT / config.FS))
    for channel in range(config.N_CHANNELS):
        time_ax, psd_ax = axes[channel]
        color = CHANNEL_COLORS[channel]
        time_ax.plot(filtered_time, retained_filtered[channel], color=color, linewidth=0.75,
                 label="Filtered signal" if channel == 0 else None)
        time_ax.axvspan(0, config.TRANSIENT / config.FS, color="tab:red", alpha=0.12)
        time_ax.set_xlim(zoom_start, zoom_start + zoom_length)
        time_ax.set_ylabel("{}\nAmplitude (V)".format(_channel_label(channel)), fontsize=8)
        _style_axis(time_ax)

        frequencies, raw_psd = signal.welch(retained_raw[channel], fs=config.FS, nperseg=nperseg)
        _, filtered_psd = signal.welch(retained_filtered[channel], fs=config.FS, nperseg=nperseg)
        floor = np.finfo(np.float64).tiny
        psd_ax.semilogy(frequencies, np.maximum(raw_psd, floor), color="0.6", linewidth=0.8,
                        label="Input" if channel == 0 else None)
        psd_ax.semilogy(frequencies, np.maximum(filtered_psd, floor), color=color, linewidth=0.9,
                        label="Filtered" if channel == 0 else None)
        for frequency, label in ((config.NOTCH_HZ, "Notch"),
                                 (config.BANDPASS_HZ[0], "Bandpass edges"),
                                 (config.BANDPASS_HZ[1], None)):
            psd_ax.axvline(frequency, color="0.25", linestyle="--", linewidth=0.75,
                           label=label if channel == 0 else None)
        psd_ax.set_xlim(0, config.FS / 2.0)
        psd_ax.set_ylabel("PSD (V$^2$/Hz)", fontsize=8)
        _style_axis(psd_ax)
    axes[0, 0].set_title("Time domain", fontsize=8)
    axes[0, 1].set_title("Welch power spectral density", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[0, 0].legend(handles + [transient_patch], labels + [transient_patch.get_label()],
                      loc="upper right", fontsize=8, frameon=True)
    axes[0, 1].legend(loc="upper right", fontsize=8, frameon=True)
    axes[-1, 0].set_xlabel("Time (s)", fontsize=8)
    axes[-1, 1].set_xlabel("Frequency (Hz)", fontsize=8)
    return fig


def image_raw_filtered(mov, trial, raw, filtered, calibration_source, zoom_start=DEFAULT_ZOOM_START,
                       zoom_length=DEFAULT_ZOOM_LENGTH):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(config.N_CHANNELS, 2, figsize=(7.4, 6.4), sharex="col", squeeze=False,
                             constrained_layout=True)
    fig.suptitle(_title("Raw vs filtered", mov, trial, calibration_source), fontsize=10, fontweight="bold")
    raw_time = _time(raw.shape[-1])
    filtered_time = _time(filtered.shape[-1], config.TRANSIENT)
    for channel in range(config.N_CHANNELS):
        raw_ax, filtered_ax = axes[channel]
        color = CHANNEL_COLORS[channel]
        raw_ax.plot(raw_time, raw[channel], color=color, linewidth=0.65)
        filtered_ax.plot(filtered_time, filtered[channel], color=color, linewidth=0.75)
        raw_ax.set_xlim(zoom_start, zoom_start + zoom_length)
        filtered_ax.set_xlim(zoom_start, zoom_start + zoom_length)
        raw_ax.set_ylabel("{}\nRaw amplitude (V)".format(_channel_label(channel)), fontsize=8)
        filtered_ax.set_ylabel("Filtered amplitude (V)", fontsize=8)
        _style_axis(raw_ax)
        _style_axis(filtered_ax)
    axes[0, 0].set_title("Raw input", fontsize=8)
    axes[0, 1].set_title("Filtered signal", fontsize=8)
    axes[-1, 0].set_xlabel("Time from original recording start (s)", fontsize=8)
    axes[-1, 1].set_xlabel("Time from original recording start (s)", fontsize=8)
    return fig


def image_calibrated(mov, trial, calibrated, calibration, calibration_source):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(config.N_CHANNELS, 1, figsize=(7.4, 6.1), sharex=True, squeeze=False,
                             constrained_layout=True)
    axes = axes[:, 0]
    fig.suptitle(_title("Calibrated EMG", mov, trial, calibration_source), fontsize=10, fontweight="bold")
    time = _time(calibrated.shape[-1], config.TRANSIENT)
    rms = processing.window_rms(calibrated)
    centers = _window_centers(len(rms))
    for channel, ax in enumerate(axes):
        color = CHANNEL_COLORS[channel]
        ax.plot(time, calibrated[channel], color=color, alpha=0.32, linewidth=0.45,
                label="Calibrated signal" if channel == 0 else None)
        ax.plot(centers, rms[:, channel], color=color, linewidth=1.4,
                label="200 ms moving RMS" if channel == 0 else None)
        ax.axhline(1.0, color="0.2", linestyle="--", linewidth=0.9,
                   label="Reference RMS = 1.0" if channel == 0 else None)
        ax.set_ylabel("{}\nAmplitude (calibrated, a.u.)".format(_channel_label(channel)), fontsize=8)
        _style_axis(ax)
    axes[-1].set_xlabel("Time from original recording start (s)", fontsize=8)
    axes[0].legend(loc="upper right", fontsize=8, frameon=True)
    return fig


def image_windowed(mov, trial, calibrated, windows, calibration_source):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.4), sharex=False,
                             gridspec_kw={"height_ratios": [2.4, 1.6]}, constrained_layout=True)
    fig.suptitle(_title("Window segmentation", mov, trial, calibration_source), fontsize=10,
                 fontweight="bold")
    signal_ax, window_ax = axes
    time = _time(calibrated.shape[-1], config.TRANSIENT)
    signal_ax.plot(time, calibrated[0], color=CHANNEL_COLORS[0], alpha=0.55, linewidth=0.55)
    signal_ax.set_xlim(0, min(1.0, (calibrated.shape[-1] + config.TRANSIENT) / float(config.FS)))
    signal_ax.set_ylabel("{}\nAmplitude (calibrated, a.u.)".format(_channel_label(0)), fontsize=8)
    signal_ax.set_title("First second after recording start", fontsize=8)
    _style_axis(signal_ax)

    count = min(5, len(windows))
    starts = (config.TRANSIENT + np.arange(count) * config.STEP) / float(config.FS)
    duration = config.WINDOW / float(config.FS)
    for index, (start, color) in enumerate(zip(starts, WINDOW_COLORS)):
        window_ax.barh(index, duration, left=start, height=0.55, color=color,
                       edgecolor="black", linewidth=0.45)
    window_ax.set_yticks(np.arange(count))
    window_ax.set_yticklabels(["w{}".format(index) for index in range(count)], fontsize=8)
    window_ax.set_ylim(count - 0.5, -1.65)
    window_ax.set_xlim(0, 1.0)
    window_ax.set_ylabel("Window", fontsize=8)
    window_ax.set_xlabel("Time from original recording start (s)", fontsize=8)
    _style_axis(window_ax)
    arrow_y = -1.1
    window_ax.annotate("", xy=(starts[0] + duration, arrow_y), xytext=(starts[0], arrow_y),
                       arrowprops={"arrowstyle": "<->", "color": "0.15", "linewidth": 0.8})
    window_ax.text(starts[0] + duration / 2.0, arrow_y - 0.15,
                   "window = {} ms".format(config.WINDOW * 1000 // config.FS),
                   ha="center", va="bottom", fontsize=8)
    step = config.STEP / float(config.FS)
    step_y = -0.65
    window_ax.annotate("", xy=(starts[0] + step, step_y), xytext=(starts[0], step_y),
                       arrowprops={"arrowstyle": "<->", "color": "0.15", "linewidth": 0.8})
    overlap = int(100 * (config.WINDOW - config.STEP) / config.WINDOW)
    window_ax.text(starts[0] + step + 0.04, step_y,
                   "step = {} ms ({}% overlap)".format(config.STEP * 1000 // config.FS, overlap),
                   ha="left", va="center", fontsize=8)
    return fig


def image_features(mov, trial, features, calibrated, calibration_source):
    import matplotlib.pyplot as plt

    from matplotlib.gridspec import GridSpec

    if features.shape[1] != len(config.FEATURE_NAMES):
        raise PlotError("expected {} features, got {}".format(len(config.FEATURE_NAMES), features.shape[1]))
    if not np.isfinite(features).all():
        raise PlotError("extracted features contain NaN or Inf")

    mean = features.mean(axis=0)
    deviation = features.std(axis=0)
    display = (features - mean) / np.where(deviation > 0, deviation, 1.0)
    n_features = len(config.FEATURE_NAMES)
    n_windows = features.shape[0]
    times = _window_centers(n_windows)
    half_step = config.STEP / (2.0 * config.FS)
    fig = plt.figure(figsize=(7.4, 7.2), constrained_layout=True)
    grid = GridSpec(2, 4, figure=fig, width_ratios=(0.38, 0.78, 5.45, 0.18),
                    height_ratios=(0.8, 4.2), hspace=0.04, wspace=0.02)
    fig.suptitle(_title("Feature trajectories", mov, trial, calibration_source), fontsize=10,
                 fontweight="bold")
    rms_ax = fig.add_subplot(grid[0, 2])
    heatmap_ax = fig.add_subplot(grid[1, 2], sharex=rms_ax)
    group_ax = fig.add_subplot(grid[1, 0])
    feature_ax = fig.add_subplot(grid[1, 1])
    colorbar_ax = fig.add_subplot(grid[1, 3])

    rms = processing.window_rms(calibrated)
    for channel in range(config.N_CHANNELS):
        rms_ax.plot(times, rms[:, channel], color=CHANNEL_COLORS[channel], linewidth=1.0)
    rms_ax.set_ylabel("RMS\n(a.u.)", fontsize=8)
    rms_ax.tick_params(axis="x", labelbottom=False)
    _style_axis(rms_ax)

    image = heatmap_ax.imshow(
        display.T,
        aspect="auto",
        interpolation="nearest",
        origin="upper",
        extent=(times[0] - half_step, times[-1] + half_step, n_features - 0.5, -0.5),
        cmap="coolwarm",
        vmin=-3,
        vmax=3,
    )
    heatmap_ax.set_ylim(n_features - 0.5, -0.5)
    heatmap_ax.set_xlabel("Time from original recording start (s)", fontsize=8)
    heatmap_ax.set_yticks([])
    _style_axis(heatmap_ax)
    for boundary in (len(config.FEATURES), 2 * len(config.FEATURES)):
        heatmap_ax.axhline(boundary - 0.5, color="black", linewidth=0.8)

    group_ax.set_xlim(0, 1)
    group_ax.set_ylim(n_features - 0.5, -0.5)
    group_ax.set_xticks([])
    group_ax.set_yticks([])
    group_ax.set_frame_on(False)
    for channel in range(config.N_CHANNELS):
        center = channel * len(config.FEATURES) + (len(config.FEATURES) - 1) / 2.0
        group_ax.text(0.5, center, config.CHANNEL_NAMES[channel], rotation=90,
                      ha="center", va="center", fontsize=8)
    feature_ax.set_xlim(0, 1)
    feature_ax.set_ylim(n_features - 0.5, -0.5)
    feature_ax.set_xticks([])
    feature_ax.set_yticks(np.arange(n_features))
    feature_ax.set_yticklabels(list(config.FEATURES) * config.N_CHANNELS, fontsize=8)
    feature_ax.tick_params(axis="y", length=0, pad=2)
    feature_ax.set_frame_on(False)
    for boundary in (len(config.FEATURES), 2 * len(config.FEATURES)):
        group_ax.axhline(boundary - 0.5, color="black", linewidth=0.8)
        feature_ax.axhline(boundary - 0.5, color="black", linewidth=0.8)

    colorbar = fig.colorbar(image, cax=colorbar_ax)
    colorbar.set_label("z-score", fontsize=8)
    colorbar.ax.tick_params(labelsize=8)
    return fig


def make_figures(mov, trial, raw, calibration, calibration_source,
                 zoom_start=DEFAULT_ZOOM_START, zoom_length=DEFAULT_ZOOM_LENGTH):
    """Create four signal-stage figures and one feature-summary figure."""
    _validate_zoom(raw, zoom_start, zoom_length)
    stages = processing_stages(raw)
    calibrated = calibration.apply(stages["filtered"])
    windows = processing.sliding_windows(calibrated)
    features = processing.extract_features(windows)
    return [
        image_raw(mov, trial, raw, calibration_source, zoom_start, zoom_length),
        image_filtered(mov, trial, stages, calibration_source, zoom_start, zoom_length),
        image_calibrated(mov, trial, calibrated, calibration, calibration_source),
        image_windowed(mov, trial, calibrated, windows, calibration_source),
        image_features(mov, trial, features, calibrated, calibration_source),
        image_raw_filtered(mov, trial, raw, stages["filtered"], calibration_source, zoom_start, zoom_length),
    ]


def _captions(mov, trial, raw, calibration, calibration_source, n_windows, zoom_start, zoom_length):
    gesture = config.GESTURES[mov - 1]
    source_text = "Calibration source: {}.".format(calibration_source)
    scale_text = np.array2string(calibration.scale, precision=5, separator=", ")
    window_ms = config.WINDOW * 1000.0 / config.FS
    step_ms = config.STEP * 1000.0 / config.FS
    overlap = int(100 * (config.WINDOW - config.STEP) / config.WINDOW)
    welch_nperseg = min(1024, raw.shape[-1] - config.TRANSIENT)
    return [
        ("Raw surface EMG for {} (Mov{}), trial {}, with {} channels sampled at {} Hz over {:.3f} s. "
         "The full-trial panels show the raw voltage and a {:.0f} ms moving-RMS envelope at {:.0f} ms steps; the right panels "
         "enlarge {:.2f}-{:.2f} s.").format(
            gesture, mov, trial, config.N_CHANNELS, config.FS, raw.shape[-1] / float(config.FS),
            window_ms, step_ms, zoom_start, zoom_start + zoom_length),
        ("Filtering of {} (Mov{}), trial {}. The mean of the first {} samples is removed, followed by a "
         "{} Hz notch (Q = {}) and an order-{} Butterworth bandpass from {} to {} Hz; the first {} samples "
         "({:.3f} s) are discarded as filter transient. Welch PSDs compare the DC-removed input and retained "
            "production-filter output over the same samples (nperseg = {}).").format(
            gesture, mov, trial, config.TRANSIENT, config.NOTCH_HZ, config.NOTCH_Q, config.BUTTER_ORDER,
                config.BANDPASS_HZ[0], config.BANDPASS_HZ[1], config.TRANSIENT, config.TRANSIENT / config.FS,
                welch_nperseg),
        ("Per-channel calibrated EMG for {} (Mov{}), trial {}. Each filtered channel is divided by its "
         "calibration scale (Ch1-Ch3: {}). The overlaid envelope is the {:.0f} ms moving RMS; the dashed "
            "line marks RMS = 1.0 calibrated unit, using {} ms windows at {} ms steps. {}").format(
                gesture, mov, trial, scale_text, window_ms, window_ms, step_ms, source_text),
        ("Sliding-window segmentation of calibrated EMG for {} (Mov{}), trial {}. Windows are {} ms long, "
         "advance by {} ms ({}% overlap), and produce {} windows per trial. This trial contains {} samples; "
         "the first {} samples are removed as filter transient before windowing.").format(
            gesture, mov, trial, window_ms, step_ms, overlap, n_windows, raw.shape[-1], config.TRANSIENT),
        ("Feature trajectories for {} (Mov{}), trial {}: {} features across {} windows, ordered from Ch1 to "
         "Ch{} and from {} to {} within each channel. Features are z-scored across this trial for display only; "
         "the classifier receives the original unscaled feature values. Window centers are shown in seconds.").format(
            gesture, mov, trial, len(config.FEATURE_NAMES), n_windows, config.N_CHANNELS,
            config.FEATURES[0], config.FEATURES[-1]),
                ("Raw and filtered waveforms for {} (Mov{}), trial {}. Each row shows one channel over {:.2f}-{:.2f} s; "
                 "the left column is the raw input and the right column is the production-filter output. The first {} "
                 "samples ({:.3f} s) are discarded from the filtered signal as filter transient.").format(
                        gesture, mov, trial, zoom_start, zoom_start + zoom_length, config.TRANSIENT,
                        config.TRANSIENT / config.FS),
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", type=int, required=True, help="1-based trial number from the selected Mov file (1-400)")
    parser.add_argument("--mov", type=int, default=1, choices=range(1, len(config.GESTURES) + 1),
                        help="gesture file Mov1-Mov5 (default: 1)")
    parser.add_argument("--model", default=str(config.MODEL_PATH), help="trained bundle for calibration")
    parser.add_argument("--global-calibration", action="store_true",
                        help="use model's global scale instead of subject calibration")
    parser.add_argument("--output-dir", help="directory for six figures (default: artifacts/emg_pipeline/plots)")
    parser.add_argument("--dpi", type=int, default=250)
    parser.add_argument("--format", choices=("png", "pdf", "svg"), default="png",
                        help="output format (default: png)")
    parser.add_argument("--zoom-start", type=float, default=DEFAULT_ZOOM_START,
                        help="start time of the signal zoom in seconds (default: 1.0)")
    parser.add_argument("--zoom-length", type=float, default=DEFAULT_ZOOM_LENGTH,
                        help="duration of the signal zoom in seconds (default: 0.5)")
    parser.add_argument("--show", action="store_true", help="also open the figures in a desktop window")
    args = parser.parse_args(argv)
    if not 1 <= args.trial <= TRIALS_PER_MOV:
        parser.error("--trial must be between 1 and {}".format(TRIALS_PER_MOV))
    if args.dpi < 50:
        parser.error("--dpi must be at least 50")
    if not np.isfinite(args.zoom_start) or args.zoom_start < 0:
        parser.error("--zoom-start must be a finite nonnegative number")
    if not np.isfinite(args.zoom_length) or args.zoom_length <= 0:
        parser.error("--zoom-length must be a finite positive number")
    if not args.show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    try:
        bundle = load_bundle(args.model)
        calibration, source = resolve_calibration(bundle, args.mov, args.trial, args.global_calibration)
        raw = load_trial(args.mov, args.trial)
        figures = make_figures(args.mov, args.trial, raw, calibration, source,
                               args.zoom_start, args.zoom_length)
        n_windows = (raw.shape[-1] - config.TRANSIENT - config.WINDOW) // config.STEP + 1
        captions = _captions(args.mov, args.trial, raw, calibration, source, n_windows,
                     args.zoom_start, args.zoom_length)
        output_dir = Path(args.output_dir or config.OUT_DIR / "plots")
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = "mov{}_trial{:03d}".format(args.mov, args.trial)
        names = (
            "01_raw_emg",
            "02_filtered",
            "03_amplitude_calibrated",
            "04_windowed",
            "05_features",
            "06_raw_filtered_waveforms",
        )
        for name, figure, caption in zip(names, figures, captions):
            path = output_dir / "{}_{}.{}".format(stem, name, args.format)
            figure.savefig(str(path), dpi=args.dpi)
            print("Saved {}".format(path))
            print("Caption: {}".format(caption))
            if not args.show:
                plt.close(figure)
        if args.show:
            plt.show()
            plt.close("all")
    except PlotError as error:
        parser.exit(2, "error: {}\n".format(error))


if __name__ == "__main__":
    main()
