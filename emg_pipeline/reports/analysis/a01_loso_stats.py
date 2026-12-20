"""Read-only statistics of the Bước 0 LOSO artifacts used by STATUS_AND_ROADMAP.md.

Inputs (never modified): artifacts/emg_pipeline/loso/*, train_report.json, train_report_subject_split.json.
Outputs: emg_pipeline/reports/analysis/out/a01_*.csv|json, emg_pipeline/reports/figures/fig_a_*.png, fig_b_*.png.
Run from the repo root:  python -m emg_pipeline.reports.analysis.a01_loso_stats
"""

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binom, norm, spearmanr, wilcoxon  # noqa: E402

from emg_pipeline import config  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FIG = HERE.parent / "figures"
LOSO = config.OUT_DIR / "loso"
MODELS = ["lda", "knn", "rf", "mlp", "svm"]
SHORT = ["fist", "thumb", "rest", "finger", "middle_ring"]
NAMES = ["Fist", "Thumb", "Rest", "Finger ext.", "Mid+ring"]


def load():
    ps = pd.read_csv(LOSO / "loso_per_subject.csv")
    summ = pd.read_csv(LOSO / "loso_summary.csv").set_index("model")
    trial = json.loads(config.REPORT_PATH.read_text(encoding="utf-8"))["evaluation"]["models"]
    old = json.loads((config.OUT_DIR / "train_report_subject_split.json").read_text(encoding="utf-8"))
    uni = pd.read_csv(LOSO / "svm_uniform_sampling" / "loso_per_subject.csv")
    rep = json.loads((LOSO / "loso_report.json").read_text(encoding="utf-8"))
    cms = {m: pd.read_csv(LOSO / "loso_confusion_{}.csv".format(m), index_col=0).to_numpy() for m in MODELS}
    return ps, summ, trial, old, uni, rep, cms


def before_after(summ, trial, old):
    rows = []
    for m in MODELS:
        s = summ.loc[m]
        o = old.get(m, {})
        rows.append({
            "model": m,
            "trial_cv_f1": trial[m]["cv_f1_mean"], "trial_acc": trial[m]["test_accuracy"],
            "trial_f1": trial[m]["test_f1_macro"], "trial_voted": trial[m]["test_voted_accuracy"],
            "old_subject_cv_f1": o.get("cv_f1_mean", np.nan), "old_subject_cv_f1_std": o.get("cv_f1_std", np.nan),
            "old_subject_acc": o.get("test_accuracy", np.nan), "old_subject_f1": o.get("test_f1_macro", np.nan),
            "old_subject_voted": o.get("test_voted_accuracy", np.nan),
            "loso_acc_mean": s.acc_mean, "loso_acc_std": s.acc_std, "loso_acc_min": s.acc_min,
            "loso_acc_median": s.acc_median, "loso_acc_max": s.acc_max,
            "loso_f1_mean": s.macro_f1_mean, "loso_f1_std": s.macro_f1_std, "loso_f1_min": s.macro_f1_min,
            "loso_f1_max": s.macro_f1_max, "loso_n_below_0.5": int(s["n_subjects_acc_below_0.5"]),
            "loso_voted_strict": s.acc_voted_strict_mean, "loso_voted_decided": s.acc_voted_decided_mean,
            "loso_coverage": s.coverage_mean, "loso_balanced_acc": s.balanced_acc_mean,
        })
    t = pd.DataFrame(rows)
    t["gap_trial_minus_loso_acc"] = t.trial_acc - t.loso_acc_mean
    t["loso_minus_old_subject_acc"] = t.loso_acc_mean - t.old_subject_acc
    t["f1_minus_acc_loso"] = t.loso_f1_mean - t.loso_acc_mean
    for col in ("trial_acc", "trial_cv_f1", "old_subject_acc", "loso_acc_mean", "loso_f1_mean"):
        t["rank_" + col] = t[col].rank(ascending=False, method="min")
    return t


def subjects(ps):
    acc = ps.pivot(index="subject", columns="model", values="acc")[MODELS]
    n_err = ps.assign(err=(1 - ps.acc) * ps.n_windows).pivot(index="subject", columns="model", values="err")[MODELS]
    out = {"worst3": {}, "concentration": {}}
    for m in MODELS:
        w = acc[m].nsmallest(3)
        out["worst3"][m] = [{"subject": int(s), "acc": float(a)} for s, a in w.items()]
        out["concentration"][m] = {
            "share_of_error_windows_from_worst3": float(n_err.loc[w.index, m].sum() / n_err[m].sum()),
            "share_if_uniform": 3 / len(acc),
            "mean_acc_without_worst3": float(acc[m].drop(w.index).mean()),
            "mean_acc_all": float(acc[m].mean()),
        }
    # Two-way decomposition (subject x model, no replication) of per-subject accuracy.
    a = acc.to_numpy()
    grand = a.mean()
    ss_tot = ((a - grand) ** 2).sum()
    ss_sub = a.shape[1] * ((a.mean(axis=1) - grand) ** 2).sum()
    ss_mod = a.shape[0] * ((a.mean(axis=0) - grand) ** 2).sum()
    rho = spearmanr(a).correlation
    iu = np.triu_indices(len(MODELS), 1)
    subj_mean = acc.mean(axis=1).sort_values()
    out["variance_share"] = {"subject": float(ss_sub / ss_tot), "model": float(ss_mod / ss_tot),
                             "residual": float(1 - (ss_sub + ss_mod) / ss_tot)}
    out["spearman_between_models"] = {"mean": float(rho[iu].mean()), "min": float(rho[iu].min()),
                                      "max": float(rho[iu].max())}
    out["subject_mean_acc_over_models"] = {int(k): float(v) for k, v in subj_mean.items()}
    out["n_models_below_0.5_per_subject"] = {int(k): int(v) for k, v in (acc < 0.5).sum(axis=1).items() if v}
    return acc, out


def confusions(cms, ps):
    rows = []
    for m in MODELS:
        cm = cms[m]
        rate = cm / cm.sum(axis=1, keepdims=True)
        for i in range(5):
            for j in range(5):
                if i != j:
                    rows.append({"model": m, "true": SHORT[i], "pred": SHORT[j], "rate": rate[i, j], "windows": int(cm[i, j])})
    pairs = pd.DataFrame(rows)
    pooled = pairs.groupby(["true", "pred"]).agg(rate_mean=("rate", "mean"), rate_min=("rate", "min"),
                                                 rate_max=("rate", "max")).sort_values("rate_mean", ascending=False)
    recall_pooled = pd.DataFrame({m: np.diag(cms[m]) / cms[m].sum(axis=1) for m in MODELS}, index=SHORT)
    precision_pooled = pd.DataFrame({m: np.diag(cms[m]) / cms[m].sum(axis=0) for m in MODELS}, index=SHORT)
    rec_cols = ["recall_" + s for s in SHORT]
    recall_subject = ps.groupby("model")[rec_cols].agg(["mean", "std", "min"]).loc[MODELS]
    rest_low = ps[ps.recall_rest < 0.5][["model", "subject", "recall_rest"]]
    return pairs, pooled, recall_pooled, precision_pooled, recall_subject, rest_low


def gates(ps, uni):
    """Noise floor of a per-subject paired comparison, from runs measured in Bước 0."""
    s = ps[ps.model == "svm"].set_index("subject").acc
    u = uni.set_index("subject").acc
    d0 = (s - u).to_numpy()
    acc = ps.pivot(index="subject", columns="model", values="acc")[MODELS]
    sds = [float((acc[a] - acc[b]).std(ddof=1)) for i, a in enumerate(MODELS) for b in MODELS[i + 1:]]
    n = len(acc)
    sd_change = float(np.median(sds))
    out = {
        "null_svm_stratified_vs_uniform": {
            "mean_diff": float(d0.mean()), "sd_diff": float(d0.std(ddof=1)), "max_abs_diff": float(np.abs(d0).max()),
            "wilcoxon_p": float(wilcoxon(d0).pvalue), "n_subjects": int(len(d0)),
        },
        "model_pair_sd_of_per_subject_diff": {"median": sd_change, "min": float(min(sds)), "max": float(max(sds))},
        "between_subject_sd_acc_median_over_models": float(ps.groupby("model").acc.std(ddof=1).median()),
    }
    for n_dev in (20, 16):
        se = sd_change / np.sqrt(n_dev)
        out["n{}".format(n_dev)] = {
            "se_mean_diff": se,
            "mde_alpha05_power80": float((norm.ppf(0.975) + norm.ppf(0.8)) * se),
            "sign_test_min_improved_one_sided_p05": int(next(k for k in range(n_dev + 1)
                                                            if binom.sf(k - 1, n_dev, 0.5) < 0.05)),
            "p_at_that_k": float(binom.sf(next(k for k in range(n_dev + 1) if binom.sf(k - 1, n_dev, 0.5) < 0.05) - 1,
                                          n_dev, 0.5)),
        }
    out["single_subject_noise_2sd"] = float(2 * d0.std(ddof=1))
    return out


def timing(ps, rep):
    t = ps.assign(task=ps.fit_seconds + ps.predict_seconds).groupby("model").task.agg(["sum", "mean", "max"]).loc[MODELS]
    total_task = t["sum"].sum()
    wall = rep["runtime_seconds"]
    t["wall_share_estimate_s"] = t["sum"] / total_task * wall
    return t, {"runtime_seconds_full_run": wall, "n_jobs": rep["n_jobs"], "sum_task_seconds": float(total_task)}


def fig_before_after(t):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    x = np.arange(len(MODELS))
    w = 0.26
    for ax, metric, title in ((axes[0], "acc", "Accuracy (theo cửa sổ)"), (axes[1], "f1", "Macro-F1")):
        trial = t["trial_" + metric]
        old = t["old_subject_" + metric]
        mean, sd = t["loso_{}_mean".format(metric)], t["loso_{}_std".format(metric)]
        ax.bar(x - w, trial, w, label="Trước: trial split (cùng người, 399 trial)", color="#9ecae1")
        ax.bar(x, old.fillna(0), w, label="Trước: subject split cũ (4 người, chưa có SVM)", color="#fdae6b")
        ax.bar(x + w, mean, w, yerr=sd, capsize=4, label="Sau: LOSO 20 người (mean ± SD theo người)", color="#74c476")
        ax.scatter(x + w, t["loso_{}_min".format(metric)], marker="v", color="k", zorder=3, label="LOSO min theo người")
        for k, v in enumerate(old):
            if np.isnan(v):
                ax.text(x[k], 0.02, "n/a", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([m.upper() for m in MODELS])
        ax.set_ylim(0, 1)
        ax.axhline(0.5, color="grey", ls=":", lw=1)
        ax.set_title(title)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Trước vs sau Bước 0: cùng mô hình, ba giao thức đánh giá")
    fig.savefig(str(FIG / "fig_a_before_after.png"), dpi=130)
    plt.close(fig)


def fig_subject_heatmap(acc):
    order = acc.mean(axis=1).sort_values().index
    a = acc.loc[order]
    fig, ax = plt.subplots(figsize=(6.2, 7), constrained_layout=True)
    im = ax.imshow(a.to_numpy(), cmap="RdYlGn", vmin=0.4, vmax=0.86, aspect="auto")
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            ax.text(j, i, "{:.2f}".format(a.iat[i, j]), ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([m.upper() for m in MODELS])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(["S{}".format(s) for s in order])
    ax.set_title("LOSO acc theo người × mô hình\n(sắp theo trung bình 5 mô hình, thấp nhất ở trên)")
    fig.colorbar(im, ax=ax, shrink=0.6)
    fig.savefig(str(FIG / "fig_b2_subject_model_heatmap.png"), dpi=130)
    plt.close(fig)


def fig_confusions(cms):
    fig, axes = plt.subplots(1, 5, figsize=(19, 4), constrained_layout=True)
    for ax, m in zip(axes, MODELS):
        r = cms[m] / cms[m].sum(axis=1, keepdims=True)
        ax.imshow(r, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, "{:.2f}".format(r[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if r[i, j] > 0.6 else "black")
        ax.set_xticks(range(5))
        ax.set_xticklabels(NAMES, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(5))
        ax.set_yticklabels(NAMES if m == "lda" else [], fontsize=8)
        ax.set_title(m.upper())
    fig.suptitle("Ma trận nhầm lẫn LOSO cộng dồn 20 fold, chuẩn hóa theo hàng (hàng = thật, cột = dự đoán)")
    fig.savefig(str(FIG / "fig_e_loso_confusions.png"), dpi=120)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    ps, summ, trial, old, uni, rep, cms = load()

    t = before_after(summ, trial, old)
    t.to_csv(OUT / "a01_before_after.csv", index=False, float_format="%.4f")
    acc, subj = subjects(ps)
    pairs, pooled, rec_p, prec_p, rec_s, rest_low = confusions(cms, ps)
    pooled.to_csv(OUT / "a01_confusion_pairs_mean_over_models.csv", float_format="%.4f")
    pairs.to_csv(OUT / "a01_confusion_pairs_per_model.csv", index=False, float_format="%.4f")
    rec_p.to_csv(OUT / "a01_recall_pooled.csv", float_format="%.4f")
    prec_p.to_csv(OUT / "a01_precision_pooled.csv", float_format="%.4f")
    rec_s.to_csv(OUT / "a01_recall_per_subject_stats.csv", float_format="%.4f")
    rest_low.to_csv(OUT / "a01_rest_recall_below_0.5.csv", index=False, float_format="%.4f")
    g = gates(ps, uni)
    tm, tm_meta = timing(ps, rep)
    tm.to_csv(OUT / "a01_timing.csv", float_format="%.2f")
    disagree = ps[ps.model == "svm"].predict_vs_proba_disagree
    summary = {
        "subjects": subj, "gates": g, "timing": tm_meta,
        "svm_predict_vs_argmax_disagree": {"mean": float(disagree.mean()), "min": float(disagree.min()),
                                           "max": float(disagree.max()),
                                           "other_models_max": float(ps[ps.model != "svm"].predict_vs_proba_disagree.max())},
        "windows_per_trial": {"full_4500": (4500 - config.WINDOW) // config.STEP + 1,
                              "after_transient": (4500 - config.TRANSIENT - config.WINDOW) // config.STEP + 1,
                              "overlap": 1 - config.STEP / config.WINDOW},
        "global_calibration_per_fold_range": {
            "min": np.min(list(rep["global_calibration_per_fold"].values()), axis=0).tolist(),
            "max": np.max(list(rep["global_calibration_per_fold"].values()), axis=0).tolist()},
    }
    (OUT / "a01_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig_before_after(t)
    fig_subject_heatmap(acc)
    fig_confusions(cms)
    shutil.copyfile(str(LOSO / "loso_per_subject.png"), str(FIG / "fig_b_loso_per_subject.png"))

    pd.set_option("display.width", 250)
    print(t.round(3).T.to_string())
    print(json.dumps(summary, indent=1))
    print(pooled.head(8).round(3))
    print("recall pooled\n", rec_p.round(3))
    print("precision pooled\n", prec_p.round(3))
    print(rec_s.round(3).T)
    print("Rest recall < 0.5:\n", rest_low.round(3).to_string(index=False))
    print(tm.round(1))


if __name__ == "__main__":
    main()
