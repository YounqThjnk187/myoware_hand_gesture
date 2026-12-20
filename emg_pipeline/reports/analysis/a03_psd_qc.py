"""Read-only spectral and artefact QC of DS1 (dataset_raw.npz via dataset.load_dataset).

1. Welch PSD (1 Hz bins) per channel of the raw trials, after the current pipeline filter
   (processing.filter_emg: notch 50 Hz + band 20-450 Hz) and, for illustration only, after a 60 Hz notch
   designed here with the same Q and band (the pipeline config is NOT changed).
   Line-noise prominence at f = 10*log10(PSD(f) / median PSD in f±[3, 10] Hz).
2. Artefact / label-noise screening per trial on the filtered signal (scale-free ratios, no calibration):
   spike ratio = max window RMS / median window RMS (per channel) and edge ratio = RMS of the first/last
   5 windows / median window RMS (all channels summed).

Run from the repo root:  python -m emg_pipeline.reports.analysis.a03_psd_qc
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from emg_pipeline import config  # noqa: E402
from emg_pipeline.dataset import load_dataset  # noqa: E402
from emg_pipeline.processing import filter_emg, window_rms  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FIG = HERE.parent / "figures"
LINES = (50, 60, 100, 120, 150, 180, 240, 300)


def welch(x):
    f, p = signal.welch(x, fs=config.FS, nperseg=1000, axis=-1)
    return f, p


def prominence(f, p, f0):
    """p: (..., n_freq). dB of the bin at f0 over the median of the neighbouring bins."""
    k = int(np.argmin(np.abs(f - f0)))
    nb = np.r_[k - 10 : k - 2, k + 3 : k + 11]
    return 10 * np.log10(p[..., k] / np.median(p[..., nb], axis=-1))


def filter_with_notch(x, notch_hz):
    b, a = signal.iirnotch(notch_hz, config.NOTCH_Q, fs=config.FS)
    sos = np.vstack([signal.tf2sos(b, a),
                     signal.butter(config.BUTTER_ORDER, config.BANDPASS_HZ, "bandpass", fs=config.FS, output="sos")])
    x = x - x[..., : config.TRANSIENT].mean(axis=-1, keepdims=True)
    return signal.sosfilt(sos, x, axis=-1)[..., config.TRANSIENT :]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    X = data["X"].astype(np.float64)
    raw = X - X.mean(axis=-1, keepdims=True)
    filt50 = filter_emg(X)
    filt60 = filter_with_notch(X, 60.0)

    f, p_raw = welch(raw)
    _, p50 = welch(filt50)
    _, p60 = welch(filt60)
    rest = data["y"] == 2
    res = {"n_trials": int(len(X)), "prominence_db": {}}
    for name, p in (("raw", p_raw), ("filtered_current_notch50", p50), ("filtered_notch60_illustration", p60)):
        mean_all, mean_rest = p.mean(axis=0), p[rest].mean(axis=0)
        res["prominence_db"][name] = {
            "all_trials_mean_psd": {str(f0): prominence(f, mean_all, f0).round(2).tolist() for f0 in LINES},
            "rest_trials_mean_psd": {str(f0): prominence(f, mean_rest, f0).round(2).tolist() for f0 in LINES},
        }
    # Per subject, per channel: prominence of 60 and 180 Hz in the mean raw PSD of the subject's trials.
    rows = []
    for s in np.unique(data["subject"]):
        m = data["subject"] == s
        ps = p_raw[m].mean(axis=0)
        row = {"subject": int(s)}
        for f0 in (50, 60, 180):
            for c, v in enumerate(prominence(f, ps, f0)):
                row["prom{}_ch{}_db".format(f0, c + 1)] = v
        rows.append(row)
    sub = pd.DataFrame(rows).set_index("subject")
    # Share of trials with a clear 60 Hz line (> 6 dB) per channel.
    pr60 = prominence(f, p_raw, 60)
    res["share_trials_prom60_gt_6db_per_channel"] = (pr60 > 6).mean(axis=0).round(3).tolist()
    pr180 = prominence(f, p_raw, 180)
    res["share_trials_prom180_gt_6db_per_channel"] = (pr180 > 6).mean(axis=0).round(3).tolist()
    # Energy share of 400-450 Hz band in the filtered signal (band edge question).
    band = (f >= 400) & (f <= 450)
    tot = (f >= 20) & (f <= 450)
    res["filtered_energy_share_400_450hz_per_channel"] = (p50[..., band].sum(-1) / p50[..., tot].sum(-1)).mean(0).round(4).tolist()
    # Where is the analog notch of DS1? Minimum of the mean raw PSD in 50-80 Hz, depth vs. 40 and 100 Hz.
    win = (f >= 50) & (f <= 80)
    mr = p_raw.mean(axis=0)
    kmin = np.argmin(mr[:, win], axis=1)
    fmin = f[win][kmin]
    res["raw_mean_psd_min_50_80hz"] = {
        "freq_hz": fmin.tolist(),
        "depth_db_vs_40hz": (10 * np.log10(mr[np.arange(3), np.flatnonzero(win)[kmin]] / mr[:, 40])).round(1).tolist(),
        "depth_db_vs_100hz": (10 * np.log10(mr[np.arange(3), np.flatnonzero(win)[kmin]] / mr[:, 100])).round(1).tolist(),
        "current_notch50_attenuation_db_at_50hz": (10 * np.log10(p50.mean(0)[:, 50] / mr[:, 50])).round(1).tolist(),
    }

    # ---- artefact / label-noise screening ----
    qc = []
    for i in range(len(X)):
        r = window_rms(filt50[i])  # (81, 3)
        med = np.median(r, axis=0)
        spike = r.max(axis=0) / med
        tot_r = r.sum(axis=1)
        edge_start = tot_r[:5].mean() / np.median(tot_r)
        edge_end = tot_r[-5:].mean() / np.median(tot_r)
        qc.append({"mov": int(data["mov"][i]), "trial": int(data["trial"][i]), "subject": int(data["subject"][i]),
                   "y": int(data["y"][i]), **{"spike_ch{}".format(c + 1): spike[c] for c in range(3)},
                   "edge_start": edge_start, "edge_end": edge_end})
    qc = pd.DataFrame(qc)
    qc["spike_max"] = qc[["spike_ch1", "spike_ch2", "spike_ch3"]].max(axis=1)
    qc.to_csv(OUT / "a03_trial_qc.csv", index=False, float_format="%.4f")
    by_class = qc.groupby("y").agg(
        n=("trial", "size"), spike_median=("spike_max", "median"), spike_p95=("spike_max", lambda v: v.quantile(0.95)),
        n_spike_gt5=("spike_max", lambda v: int((v > 5).sum())), n_spike_gt10=("spike_max", lambda v: int((v > 10).sum())),
        edge_start_median=("edge_start", "median"), n_edge_start_lt05=("edge_start", lambda v: int((v < 0.5).sum())),
        edge_end_median=("edge_end", "median"), n_edge_end_lt05=("edge_end", lambda v: int((v < 0.5).sum())))
    by_class.index = [config.GESTURES[k] for k in by_class.index]
    by_class.to_csv(OUT / "a03_qc_by_class.csv", float_format="%.3f")
    t100 = qc[(qc.mov == 3) & (qc.trial == 100)]
    res["rest_trial_100"] = t100.round(3).to_dict(orient="records")
    # Per subject artefact rate vs LOSO accuracy.
    ps = pd.read_csv(config.OUT_DIR / "loso" / "loso_per_subject.csv")
    acc = ps.pivot(index="subject", columns="model", values="acc").mean(axis=1)
    rate = qc.groupby("subject").spike_max.apply(lambda v: float((v > 5).mean()))
    rho, p = spearmanr(rate.loc[acc.index], acc)
    rho60, p60s = spearmanr(sub.loc[acc.index, "prom60_ch3_db"], acc)
    res["spearman_spike_rate_vs_loso_acc"] = {"rho": float(rho), "p": float(p)}
    res["spearman_prom60_ch3_vs_loso_acc"] = {"rho": float(rho60), "p": float(p60s)}
    sub["spike_gt5_rate"] = rate
    sub["loso_acc_mean_5_models"] = acc
    # Rest trials only: share of the filtered (current pipeline) 20-450 Hz power that sits in the
    # 60 and 120 Hz lines (±2 Hz), per subject and channel, vs. Rest recall in LOSO.
    rest_recall = ps.pivot(index="subject", columns="model", values="recall_rest").mean(axis=1)
    line = ((f >= 58) & (f <= 62)) | ((f >= 118) & (f <= 122))
    for s in sub.index:
        m = rest & (data["subject"] == s)
        pr = p50[m].mean(axis=0)
        share = pr[:, line].sum(-1) / pr[:, tot].sum(-1)
        for c in range(3):
            sub.loc[s, "rest_line60_120_power_share_ch{}".format(c + 1)] = share[c]
            sub.loc[s, "rest_prom60_ch{}_db".format(c + 1)] = prominence(f, pr, 60)[c]
    sub["rest_line_share_max_ch"] = sub[["rest_line60_120_power_share_ch{}".format(c + 1) for c in range(3)]].max(axis=1)
    sub["rest_recall_mean_5_models"] = rest_recall
    rho_r, p_r = spearmanr(sub.loc[acc.index, "rest_line_share_max_ch"], rest_recall.loc[acc.index])
    res["spearman_rest_line_share_vs_rest_recall"] = {"rho": float(rho_r), "p": float(p_r)}
    res["rest_line_share_max_ch_top5"] = sub.rest_line_share_max_ch.nlargest(5).round(3).to_dict()
    sub.to_csv(OUT / "a03_per_subject_line_noise_and_spikes.csv", float_format="%.3f")
    (OUT / "a03_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # ---- figure ----
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    for c in range(3):
        for row, (lo, hi) in enumerate(((0, 500), (30, 200))):
            ax = axes[row, c]
            sel = (f >= lo) & (f <= hi)
            for p, lab, col in ((p_raw, "thô (trừ DC)", "k"), (p50, "lọc hiện tại: notch 50 + 20–450", "tab:blue"),
                                (p60, "minh họa: notch 60 + 20–450", "tab:red")):
                ax.semilogy(f[sel], p.mean(axis=0)[c, sel], color=col, lw=1, label=lab)
            for f0, ls in ((50, ":"), (60, "--"), (180, "--")):
                ax.axvline(f0, color="grey", ls=ls, lw=0.8)
            ax.set_title("{} – {}".format(config.CHANNEL_NAMES[c], "0–500 Hz" if row == 0 else "zoom 30–200 Hz"))
            ax.set_xlabel("Hz")
    axes[0, 0].set_ylabel("PSD trung bình 1994 trial (đơn vị thô²/Hz)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("DS1: PSD Welch (nperseg = 1000) – đường chấm 50 Hz, đường gạch 60 và 180 Hz")
    fig.savefig(str(FIG / "fig_d_psd_ds1.png"), dpi=120)
    plt.close(fig)

    print(json.dumps(res, indent=1))
    print(by_class.round(3).to_string())
    print(sub.round(2).to_string())


if __name__ == "__main__":
    main()
