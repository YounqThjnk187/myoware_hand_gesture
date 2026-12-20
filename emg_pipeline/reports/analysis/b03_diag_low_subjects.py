"""Step 0b, task 6: diagnosis of the low-accuracy subjects on the 16 dev subjects (lockbox excluded).

Subjects: S19, S11, S18, S20, S12 minus the lockbox (emg_pipeline/reports/lockbox.json).
Every projection / reference distribution for subject s is fitted on the train subjects of s's fold only
(the other 15 dev subjects). Lockbox subjects are removed before anything is loaded into the analysis.

  (a) per-subject confusion matrices (global and oracle calibration) from proba_<model>.npz;
      per-trial majority prediction of each class (mean3 = proba averaged over LDA, MLP, SVM).
  (b) LDA projection (StandardScaler + LDA, 4 components, fitted on the fold's train windows with their own
      calibration, i.e. exactly the train features of evaluate_loso): distance of each test-class centroid
      to the train-class centroids, for global and oracle test features. The svd LDA transform makes the
      pooled within-class covariance ~identity, so these distances are Mahalanobis-like. Reference: the
      same statistics for every dev subject held out in its own fold.
  (c) inter-channel RMS pattern per gesture on the filtered, uncalibrated signal:
      share = RMS_ch / sum_ch RMS (invariant to a gain common to the 3 channels) and
      P = log RMS[c, ch] - mean_c log RMS[c, ch] (invariant to any per-channel gain, i.e. to everything
      a per-channel amplitude calibration can change), z-scored against the fold's train subjects.
  (d) label / mapping checks: trial counts, full-signal equality Mov*.mat trial == P<s>.tdms group slice,
      gesture block order in recording time (TDMS wf_start_time), Rest = lowest-RMS class, swap pattern.

Run from the repo root:  python -m emg_pipeline.reports.analysis.b03_diag_low_subjects
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from nptdms import TdmsFile  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from emg_pipeline import config, evaluate_loso  # noqa: E402
from emg_pipeline.dataset import load_dataset  # noqa: E402
from emg_pipeline.processing import filter_emg, window_rms  # noqa: E402

ROOT = config.ROOT
STEP = config.OUT_DIR / "step0b"
OUT = STEP / "diag"
RUNS = {"global": STEP / "baseline16_global", "oracle": STEP / "oracle16"}
CANDIDATES = [19, 11, 18, 20, 12]
MODELS = ["lda", "knn", "rf", "mlp", "svm"]
MEAN3 = ["lda", "mlp", "svm"]
SHORT = evaluate_loso.SHORT
NC = len(SHORT)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # validated default slots 1-5 (light)
MARKERS = ["o", "s", "^", "D", "v"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


# ----------------------------------------------------------------------------- (a) confusion
def load_proba():
    out = {}
    for cal, d in RUNS.items():
        for m in MODELS:
            with np.load(d / "proba_{}.npz".format(m)) as z:
                out[(cal, m)] = {k: z[k] for k in z.files}
    return out


def confusions(proba, subjects):
    rows, trial_rows = [], []
    for cal in RUNS:
        for s in subjects:
            mats = {}
            for m in MODELS:
                z = proba[(cal, m)]
                k = z["subject"] == s
                pred = np.argmax(z["proba"][k], axis=1)
                cm = np.zeros((NC, NC))
                np.add.at(cm, (z["y_true"][k], pred), 1)
                mats[m] = cm / cm.sum(axis=1, keepdims=True)
            mats["mean3"] = np.mean([mats[m] for m in MEAN3], axis=0)
            for m, cm in mats.items():
                for t in range(NC):
                    for p in range(NC):
                        rows.append({"calibration": cal, "subject": s, "model": m, "true": SHORT[t],
                                     "pred": SHORT[p], "rate": cm[t, p]})
            # per-trial majority prediction of the mean3 ensemble (proba averaged over LDA, MLP, SVM)
            ref = proba[(cal, "lda")]
            k = ref["subject"] == s
            pa = np.mean([proba[(cal, m)]["proba"][proba[(cal, m)]["subject"] == s] for m in MEAN3], axis=0)
            for m in MEAN3:  # same window order in every file
                assert np.array_equal(proba[(cal, m)]["trial"][proba[(cal, m)]["subject"] == s], ref["trial"][k])
            pred = np.argmax(pa, axis=1)
            for mov, tr in sorted(set(zip(ref["mov"][k].tolist(), ref["trial"][k].tolist()))):
                w = (ref["mov"][k] == mov) & (ref["trial"][k] == tr)
                counts = np.bincount(pred[w], minlength=NC)
                trial_rows.append({"calibration": cal, "subject": s, "mov": mov, "trial": tr,
                                   "true": SHORT[ref["y_true"][k][w][0]], "majority_pred": SHORT[int(np.argmax(counts))],
                                   "share_majority": counts.max() / w.sum(), "acc_trial": float(np.mean(pred[w] == ref["y_true"][k][w]))})
    return pd.DataFrame(rows), pd.DataFrame(trial_rows)


# ----------------------------------------------------------------------------- (b) LDA projection
def lda_fold(s, data, filtered, cache):
    f_glob = evaluate_loso.fold_inputs(s, data, filtered, cache, "global")
    f_orac = evaluate_loso.fold_inputs(s, data, filtered, cache, "oracle")
    y = data["y"]
    proj = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=NC - 1))
    proj.fit(f_glob["F_tr"], y[f_glob["g_tr"]])
    Ztr = proj.transform(f_glob["F_tr"])
    ytr = y[f_glob["g_tr"]]
    mu_tr = np.array([Ztr[ytr == c].mean(axis=0) for c in range(NC)])
    res = {"Ztr": Ztr, "ytr": ytr, "mu_tr": mu_tr, "train_subjects": f_glob["train_subjects"]}
    for cal, f in (("global", f_glob), ("oracle", f_orac)):
        Z = proj.transform(f["F_te"])
        yte = y[f["g_te"]]
        res[cal] = (Z, yte)
    return res


def lda_stats(s, res):
    rows = []
    for cal in ("global", "oracle"):
        Z, yte = res[cal]
        for c in range(NC):
            Zc = Z[yte == c]
            mu = Zc.mean(axis=0)
            d = np.linalg.norm(res["mu_tr"] - mu, axis=1)
            dw = np.linalg.norm(Zc[:, None, :] - res["mu_tr"][None], axis=2)
            rows.append({"subject": s, "calibration": cal, "class": SHORT[c], "d_own_centroid": d[c],
                         "nearest_train_class": SHORT[int(np.argmin(d))], "d_nearest_other": np.delete(d, c).min(),
                         "ncc_recall": float(np.mean(np.argmin(dw, axis=1) == c)),
                         "test_spread": float(np.mean(np.linalg.norm(Zc - mu, axis=1))),
                         **{"d_to_" + SHORT[k]: d[k] for k in range(NC)}})
    return rows


# ----------------------------------------------------------------------------- (c) channel pattern
def channel_rms(filtered, data):
    med = np.array([np.median(window_rms(x), axis=0) for x in filtered])  # (n_trials, 3)
    subjects = sorted(int(s) for s in np.unique(data["subject"]))
    R = np.zeros((len(subjects), NC, 3))
    for i, s in enumerate(subjects):
        for c in range(NC):
            R[i, c] = np.median(med[(data["subject"] == s) & (data["y"] == c)], axis=0)
    return subjects, R


def channel_tables(diag, subjects, R):
    share = R / R.sum(axis=2, keepdims=True)
    L = np.log(R)
    P = L - L.mean(axis=1, keepdims=True)
    rows = []
    for s in diag:
        i = subjects.index(s)
        ref = [j for j, t in enumerate(subjects) if t != s]
        for c in range(NC):
            for ch in range(3):
                pr, sr = P[ref, c, ch], share[ref, c, ch]
                rows.append({"subject": s, "class": SHORT[c], "channel": ch + 1,
                             "rms_uncal": R[i, c, ch],
                             "share": share[i, c, ch], "share_ref_median": np.median(sr),
                             "share_ref_min": sr.min(), "share_ref_max": sr.max(),
                             "P_gain_free": P[i, c, ch], "P_ref_mean": pr.mean(), "P_ref_sd": pr.std(ddof=1),
                             "P_z": (P[i, c, ch] - pr.mean()) / pr.std(ddof=1),
                             "P_rank_among_16": int((P[:, c, ch] < P[i, c, ch]).sum()) + 1})
    # reference: |z| of every dev subject vs the other 15, to calibrate what a "large" z is
    ref_rows = []
    for i, s in enumerate(subjects):
        ref = [j for j in range(len(subjects)) if j != i]
        z = (P[i] - P[ref].mean(axis=0)) / P[ref].std(axis=0, ddof=1)
        ref_rows.append({"subject": s, "max_abs_P_z": float(np.abs(z).max()),
                         "mean_abs_P_z": float(np.abs(z).mean()),
                         "rest_is_lowest_rms_all_channels": bool(np.all(np.argmin(R[i], axis=0) == 2))})
    return pd.DataFrame(rows), pd.DataFrame(ref_rows)


# ----------------------------------------------------------------------------- (d) label / mapping
def tdms_groups(s, with_data):
    out = {}
    with TdmsFile.open(str(config.DATA_DIR / "P{}.tdms".format(s))) as f:
        for g in f.groups():
            ch = g.channels()
            if len(ch) != 3 or len(ch[0]) == 0:
                continue
            out[g.name] = {"t0": ch[0].properties.get("wf_start_time"),
                           "data": np.stack([c[:] for c in ch]) if with_data else None}
    return out


def mapping_checks(diag, dev_subjects, data):
    idx = pd.read_csv(config.TRIAL_INDEX)
    rows, blocks = [], []
    for s in dev_subjects:
        g = tdms_groups(s, with_data=s in diag)
        lab = idx[idx.subject == s].drop_duplicates(["subject", "group"], keep=False)
        order = sorted(lab.itertuples(), key=lambda r: g[r.group]["t0"])
        seq = [int(r.mov) for r in order]
        runs = [(m, sum(1 for _ in grp)) for m, grp in __import__("itertools").groupby(seq)]
        blocks.append({"subject": s, "n_labelled_groups": len(seq), "n_runs": len(runs),
                       "runs_per_mov": {m: sum(1 for r in runs if r[0] == m) for m in range(1, NC + 1)},
                       "sequence": " ".join("{}x{}".format(m, n) for m, n in runs)})
        if s not in diag:
            continue
        k = np.flatnonzero(data["subject"] == s)
        maxdiff, n_bad = 0.0, 0
        for i in k:
            r = idx[(idx.mov == data["mov"][i]) & (idx.trial == data["trial"][i])]
            assert len(r) == 1 and int(r.subject.iloc[0]) == s
            r = r.iloc[0]
            seg = g[r.group]["data"][:, int(r.start): int(r.start) + int(r.length)]
            d = float(np.abs(seg - data["X"][i].astype(np.float64)).max()) if seg.shape == data["X"][i].shape else np.inf
            maxdiff = max(maxdiff, d)
            n_bad += d > 1e-6
        rows.append({"subject": s, "n_trials": int(len(k)),
                     "trials_per_class": {SHORT[c]: int(np.sum(data["y"][k] == c)) for c in range(NC)},
                     "n_trials_signal_mismatch_tdms": int(n_bad), "max_abs_diff_vs_tdms": maxdiff,
                     "n_groups_reused": int(lab.group.duplicated().sum())})
    return rows, blocks


# ----------------------------------------------------------------------------- figures
def fig_lda(diag, folds, path):
    fig, axes = plt.subplots(1, len(diag), figsize=(4.3 * len(diag), 4.6), constrained_layout=True, squeeze=False)
    rng = np.random.RandomState(0)
    for ax, s in zip(axes[0], diag):
        r = folds[s]
        pick = rng.choice(len(r["ytr"]), 4000, replace=False)
        for c in range(NC):
            m = r["ytr"][pick] == c
            ax.scatter(*r["Ztr"][pick][m, :2].T, s=3, c=COLORS[c], alpha=0.18, lw=0, rasterized=True)
        for c in range(NC):
            ax.scatter(*r["mu_tr"][c, :2], s=110, marker=MARKERS[c], c=COLORS[c], edgecolors="white", lw=2, zorder=4)
            ax.annotate("train " + SHORT[c], r["mu_tr"][c, :2], xytext=(6, 6), textcoords="offset points",
                        fontsize=7, color=INK2)
            mg = r["global"][0][r["global"][1] == c].mean(axis=0)[:2]
            mo = r["oracle"][0][r["oracle"][1] == c].mean(axis=0)[:2]
            ax.scatter(*mg, s=80, marker=MARKERS[c], facecolors="white", edgecolors=COLORS[c], lw=2, zorder=5)
            ax.scatter(*mo, s=80, marker=MARKERS[c], c=COLORS[c], edgecolors=INK, lw=1, zorder=6)
            ax.annotate("", mo, mg, arrowprops=dict(arrowstyle="->", color=INK2, lw=1), zorder=5)
            ax.annotate("S{} {}".format(s, SHORT[c]), mo, xytext=(6, -10), textcoords="offset points",
                        fontsize=7, color=INK)
        ax.set_title("S{}: fold-train LDA (15 dev subjects)".format(s), fontsize=9, color=INK)
        ax.set_xlabel("LD1", color=INK2, fontsize=8)
        ax.set_ylabel("LD2", color=INK2, fontsize=8)
        ax.grid(color=GRID, lw=0.5)
        ax.tick_params(colors=INK2, labelsize=7)
        for sp in ax.spines.values():
            sp.set_color("#c2c2c2")
    fig.suptitle("Test-class centroids: hollow = global calibration, filled = oracle (arrow global -> oracle); "
                 "dots = train windows (4,000 sampled), large markers = train centroids", fontsize=8.5, color=INK2)
    fig.savefig(str(path), dpi=130)
    plt.close(fig)


def fig_pattern(diag, ch_tab, path):
    cmap = LinearSegmentedColormap.from_list("div", ["#1b64be", "#efefef", "#dc3c3d"])
    fig, axes = plt.subplots(1, len(diag), figsize=(3.0 * len(diag) + 1, 3.4), constrained_layout=True, squeeze=False)
    for ax, s in zip(axes[0], diag):
        d = ch_tab[ch_tab.subject == s].pivot(index="class", columns="channel", values="P_z").loc[SHORT]
        im = ax.imshow(d.to_numpy(), cmap=cmap, vmin=-4, vmax=4, aspect="auto")
        for (i, j), v in np.ndenumerate(d.to_numpy()):
            ax.text(j, i, "{:+.1f}".format(v), ha="center", va="center", fontsize=8, color=INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["ch1", "ch2", "ch3"], fontsize=8, color=INK2)
        ax.set_yticks(range(NC))
        ax.set_yticklabels(SHORT, fontsize=8, color=INK2)
        ax.set_title("S{}".format(s), fontsize=9, color=INK)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="z vs the 15 fold-train subjects")
    fig.suptitle("Per-channel-gain-free activation pattern P = log RMS[c,ch] - mean_c log RMS[c,ch]",
                 fontsize=8.5, color=INK2)
    fig.savefig(str(path), dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lockbox = json.loads((ROOT / "emg_pipeline" / "reports" / "lockbox.json").read_text(encoding="utf-8"))
    lock = lockbox["lockbox_subjects"]
    diag = [s for s in CANDIDATES if s not in lock]
    data = evaluate_loso.exclude_subjects(load_dataset(), lock)
    dev = sorted(int(s) for s in np.unique(data["subject"]))
    assert not set(lock) & set(dev) and len(dev) == 16
    for d in RUNS.values():
        rep = json.loads((d / "loso_report.json").read_text(encoding="utf-8"))
        assert rep["excluded_subjects"] == sorted(lock) and rep["protocol"]["folds"] == dev

    proba = load_proba()
    for z in proba.values():
        assert not set(np.unique(z["subject"]).tolist()) & set(lock)
    conf, trials = confusions(proba, diag)
    conf.to_csv(OUT / "confusion_per_subject.csv", index=False, float_format="%.4f")
    trials.to_csv(OUT / "trial_majority_mean3.csv", index=False, float_format="%.4f")

    filtered = filter_emg(data["X"])
    cache = evaluate_loso.prepare(data, filtered)
    lda_rows, folds = [], {}
    for s in dev:
        r = lda_fold(s, data, filtered, cache)
        assert s not in r["train_subjects"] and not set(lock) & set(r["train_subjects"])
        lda_rows += lda_stats(s, r)
        if s in diag:
            folds[s] = r
    lda_tab = pd.DataFrame(lda_rows)
    lda_tab.to_csv(OUT / "lda_centroid_distances_all_dev.csv", index=False, float_format="%.4f")
    fig_lda(diag, folds, OUT / "lda2d_low_subjects.png")

    subjects, R = channel_rms(filtered, data)
    ch_tab, ch_ref = channel_tables(diag, subjects, R)
    ch_tab.to_csv(OUT / "channel_pattern_low_subjects.csv", index=False, float_format="%.4f")
    ch_ref.to_csv(OUT / "channel_pattern_reference_all_dev.csv", index=False, float_format="%.4f")
    # median window RMS (filtered, uncalibrated) per dev subject x class x channel, and the ratio to Rest
    pd.DataFrame([{"subject": s, "class": SHORT[c], "channel": ch + 1, "rms_uncal": R[i, c, ch],
                   "ratio_to_rest": R[i, c, ch] / R[i, 2, ch]}
                  for i, s in enumerate(subjects) for c in range(NC) for ch in range(3)]).to_csv(
        OUT / "channel_rms_all_dev.csv", index=False, float_format="%.6g")
    fig_pattern(diag, ch_tab, OUT / "channel_pattern_z.png")

    map_rows, blocks = mapping_checks(diag, dev, data)
    rep = json.loads((RUNS["oracle"] / "loso_report.json").read_text(encoding="utf-8"))
    scale_ratio = {s: (np.array(rep["test_calibration_per_fold"][str(s)])
                       / np.array(rep["global_calibration_per_fold"][str(s)])).round(3).tolist() for s in diag}

    # swap pattern (mean3, global): A->B and B->A both > 0.5
    m3 = conf[(conf.model == "mean3")]
    swaps = []
    for (cal, s), d in m3.groupby(["calibration", "subject"]):
        t = d.pivot(index="true", columns="pred", values="rate")
        for a in SHORT:
            for b in SHORT:
                if a < b and t.loc[a, b] > 0.5 and t.loc[b, a] > 0.5:
                    swaps.append({"calibration": cal, "subject": s, "pair": [a, b]})

    summary = {"diagnosed_subjects": diag, "dropped_because_lockbox": [s for s in CANDIDATES if s in lock],
               "dev_subjects": dev, "own_over_global_scale_per_channel": scale_ratio,
               "mapping": map_rows, "block_order_all_dev": blocks, "mutual_swaps_gt_0.5": swaps,
               "channel_pattern_reference_max_abs_z_median_over_dev": float(ch_ref.max_abs_P_z.median()),
               "rest_lowest_rms_all_channels": ch_ref.set_index("subject").rest_is_lowest_rms_all_channels.to_dict()}
    (OUT / "diag_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    pd.set_option("display.width", 250)
    for s in diag:
        print("\n==== S{}  own/global scale {}".format(s, scale_ratio[s]))
        for cal in RUNS:
            t = conf[(conf.subject == s) & (conf.model == "mean3") & (conf.calibration == cal)].pivot(
                index="true", columns="pred", values="rate").loc[SHORT, SHORT]
            print("-- mean3 confusion ({})\n{}".format(cal, t.round(2)))
        print(lda_tab[lda_tab.subject == s][["calibration", "class", "d_own_centroid", "nearest_train_class",
                                             "d_nearest_other", "ncc_recall"]].round(2).to_string(index=False))
        print(ch_tab[ch_tab.subject == s][["class", "channel", "share", "share_ref_median", "P_z"]].round(2)
              .to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("mapping", "mutual_swaps_gt_0.5")}, indent=1, default=str))
    for b in blocks:
        print(b["subject"], b["n_runs"], b["sequence"][:160])


if __name__ == "__main__":
    main()
