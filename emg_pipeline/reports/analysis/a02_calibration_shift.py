"""Read-only: how far is each held-out subject's own calibration from the fold's global calibration?

The held-out subject is featurised with the global scale (median of the 19 train subjects). If its own
P95-RMS scale differs by a factor r, every log-amplitude feature of that subject is shifted by -log(r)
relative to what its own calibration would give. This script measures r per subject/channel from
loso_report.json and correlates it with the LOSO scores (correlation only, not causation).

Run from the repo root:  python -m emg_pipeline.reports.analysis.a02_calibration_shift
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from emg_pipeline import config  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FIG = HERE.parent / "figures"
LOSO = config.OUT_DIR / "loso"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rep = json.loads((LOSO / "loso_report.json").read_text(encoding="utf-8"))
    ps = pd.read_csv(LOSO / "loso_per_subject.csv")
    own = {int(s): np.array(v) for s, v in rep["own_calibration_per_subject"].items()}
    glob = {int(s): np.array(v) for s, v in rep["global_calibration_per_fold"].items()}
    rows = []
    for s in sorted(glob):
        r = own[s] / glob[s]
        rows.append({"subject": s, **{"ratio_ch{}".format(c + 1): r[c] for c in range(3)},
                     "mean_abs_log2_ratio": float(np.mean(np.abs(np.log2(r)))),
                     "max_abs_log2_ratio": float(np.max(np.abs(np.log2(r))))})
    cal = pd.DataFrame(rows).set_index("subject")
    acc = ps.pivot(index="subject", columns="model", values="acc")
    cal["acc_mean_5_models"] = acc.mean(axis=1)
    cal["acc_lda"] = acc["lda"]
    cal["rest_recall_mean_5_models"] = ps.pivot(index="subject", columns="model", values="recall_rest").mean(axis=1)
    cal.to_csv(OUT / "a02_calibration_ratio_per_subject.csv", float_format="%.4f")

    corr = {}
    for x in ["mean_abs_log2_ratio", "max_abs_log2_ratio", "ratio_ch1", "ratio_ch2", "ratio_ch3"]:
        for y in ["acc_mean_5_models", "rest_recall_mean_5_models"]:
            rho, p = spearmanr(cal[x], cal[y])
            corr["{} vs {}".format(x, y)] = {"spearman_rho": float(rho), "p": float(p)}
    ratios = cal[["ratio_ch1", "ratio_ch2", "ratio_ch3"]].to_numpy()
    summary = {
        "ratio_own_over_global_min_per_channel": ratios.min(axis=0).tolist(),
        "ratio_own_over_global_max_per_channel": ratios.max(axis=0).tolist(),
        "n_subjects_any_channel_off_by_more_than_x1.5": int(np.sum(np.any((ratios > 1.5) | (ratios < 1 / 1.5), axis=1))),
        "n_subjects_any_channel_off_by_more_than_x2": int(np.sum(np.any((ratios > 2) | (ratios < 0.5), axis=1))),
        "correlations": corr,
    }
    (OUT / "a02_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    x = np.arange(len(cal))
    for c in range(3):
        axes[0].bar(x + (c - 1) * 0.27, np.log2(cal["ratio_ch{}".format(c + 1)]), 0.27, label="Ch{}".format(c + 1))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["S{}".format(s) for s in cal.index], rotation=90)
    axes[0].axhline(0, color="k", lw=0.8)
    for v in (np.log2(1.5), -np.log2(1.5)):
        axes[0].axhline(v, color="grey", ls=":", lw=0.8)
    axes[0].set_ylabel("log2(hệ số riêng / hệ số chung của fold)")
    axes[0].set_title("Lệch thang của người test so với hệ số chung (đường chấm: ×1.5)")
    axes[0].legend(fontsize=8)
    axes[1].scatter(cal.mean_abs_log2_ratio, cal.acc_mean_5_models)
    for s, r in cal.iterrows():
        axes[1].annotate("S{}".format(s), (r.mean_abs_log2_ratio, r.acc_mean_5_models), fontsize=7,
                         xytext=(3, 2), textcoords="offset points")
    k = corr["mean_abs_log2_ratio vs acc_mean_5_models"]
    axes[1].set_xlabel("mean |log2 ratio| trên 3 kênh")
    axes[1].set_ylabel("LOSO acc (trung bình 5 mô hình)")
    axes[1].set_title("Spearman rho = {:.2f} (p = {:.2f}), n = 20".format(k["spearman_rho"], k["p"]))
    fig.savefig(str(FIG / "fig_f_calibration_shift.png"), dpi=130)
    plt.close(fig)

    print(cal.round(3).to_string())
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
