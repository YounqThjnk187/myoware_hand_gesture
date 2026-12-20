"""Step 0b, task 5: paired, per-subject comparison oracle vs global calibration (16 dev subjects).

Endpoint (fixed in STATUS_AND_ROADMAP 2.0 before any result): per-subject window accuracy averaged over
LDA, MLP and SVM ("mean3"). Also reported for every model separately.
Gate G0 (fixed before any result): oracle delta-mean(mean3) >= 0.03 -> keep 2a/2b; < 0.03 -> 2c only.
The full improvement gate of 2.0 (n = 16: X = 0.035, Y = 11/16, Z1 = 0.06, Z2 = 0.03, dF1 >= 0) is
evaluated for reference only. If 0.03 <= delta < 0.035 the verdict is "borderline" and left to the user.

Run from the repo root:  python emg_pipeline/reports/analysis/b02_oracle_compare.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[3]
STEP = ROOT / "artifacts" / "emg_pipeline" / "step0b"
BASE, ORAC, OUT = STEP / "baseline16_global", STEP / "oracle16", STEP / "compare"
MODELS = ["lda", "knn", "rf", "mlp", "svm"]
MEAN3 = ["lda", "mlp", "svm"]
G0 = 0.03
X16, Y16, Z1, Z2 = 0.035, 11, 0.06, 0.03


def table(path: Path) -> pd.DataFrame:
    """Per-subject acc / macro-F1, one column per model plus mean3."""
    d = pd.read_csv(path / "loso_per_subject.csv")
    acc = d.pivot(index="subject", columns="model", values="acc")[MODELS]
    f1 = d.pivot(index="subject", columns="model", values="macro_f1")[MODELS]
    acc["mean3"], f1["mean3"] = acc[MEAN3].mean(axis=1), f1[MEAN3].mean(axis=1)
    return acc, f1


def wil(d: np.ndarray) -> float:
    return 1.0 if np.all(d == 0) else float(wilcoxon(d).pvalue)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    acc_b, f1_b = table(BASE)
    acc_o, f1_o = table(ORAC)
    assert list(acc_b.index) == list(acc_o.index)
    rows, per_subj = [], []
    for ep in ["mean3"] + MODELS:
        b, o = acc_b[ep], acc_o[ep]
        d = (o - b).to_numpy()
        df1 = (f1_o[ep] - f1_b[ep]).to_numpy()
        worst = int(np.argmin(d))
        low = int(np.argmin(b.to_numpy()))
        rows.append({
            "endpoint": ep, "n_subjects": len(d),
            "acc_mean_global": b.mean(), "acc_mean_oracle": o.mean(),
            "acc_sd_global": b.std(ddof=1), "acc_sd_oracle": o.std(ddof=1),
            "acc_min_global": b.min(), "acc_min_oracle": o.min(),
            "delta_mean": d.mean(), "delta_median": float(np.median(d)), "delta_sd": d.std(ddof=1),
            "n_improved": int((d > 0).sum()), "n_worse": int((d < 0).sum()),
            "wilcoxon_p": wil(d),
            "worst_delta": d[worst], "worst_delta_subject": int(b.index[worst]),
            "lowest_global_subject": int(b.index[low]), "lowest_global_subject_delta": d[low],
            "delta_min_acc": o.min() - b.min(),
            "f1_mean_global": f1_b[ep].mean(), "f1_mean_oracle": f1_o[ep].mean(),
            "delta_macro_f1_mean": df1.mean(), "wilcoxon_p_macro_f1": wil(df1),
        })
        for s in b.index:
            per_subj.append({"endpoint": ep, "subject": int(s), "acc_global": b[s], "acc_oracle": o[s],
                             "delta_acc": o[s] - b[s], "f1_global": f1_b[ep][s], "f1_oracle": f1_o[ep][s],
                             "delta_f1": f1_o[ep][s] - f1_b[ep][s]})
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "oracle_vs_global_summary.csv", index=False, float_format="%.6f")
    pd.DataFrame(per_subj).to_csv(OUT / "oracle_vs_global_per_subject.csv", index=False, float_format="%.6f")

    # Recall per class, mean3, to see which classes the oracle scale changes.
    rc = [c for c in pd.read_csv(BASE / "loso_per_subject.csv").columns if c.startswith("recall_")]
    rb = pd.read_csv(BASE / "loso_per_subject.csv").query("model in @MEAN3").groupby("subject")[rc].mean()
    ro = pd.read_csv(ORAC / "loso_per_subject.csv").query("model in @MEAN3").groupby("subject")[rc].mean()
    rec = pd.concat({"global": rb, "oracle": ro, "delta": ro - rb}, axis=1)
    rec.to_csv(OUT / "recall_mean3_per_subject.csv", float_format="%.4f")

    m = summ.set_index("endpoint").loc["mean3"]
    dm = float(m.delta_mean)
    if dm >= X16:
        g0 = "pass"
    elif dm >= G0:
        g0 = "borderline (0.03 <= delta < 0.035): decision left to the user"
    else:
        g0 = "fail"
    full_gate = {
        "i_delta_mean_ge_0.035": dm >= X16, "ii_wilcoxon_p_lt_0.05": float(m.wilcoxon_p) < 0.05,
        "iii_n_improved_ge_11_of_16": int(m.n_improved) >= Y16,
        "iv_no_subject_drop_gt_0.06": float(m.worst_delta) >= -Z1,
        "iv_min_acc_drop_le_0.03": float(m.delta_min_acc) >= -Z2,
        "v_delta_macro_f1_ge_0": float(m.delta_macro_f1_mean) >= 0,
    }
    res = {"endpoint": "mean3 = per-subject acc averaged over " + ",".join(MEAN3),
           "g0_threshold": G0, "improvement_gate_X_n16": X16, "delta_mean_mean3": dm, "G0": g0,
           "improvement_gate_n16_reference_only": full_gate,
           "recall_delta_mean3_mean_over_subjects": (ro - rb).mean().round(4).to_dict(),
           "sources": {"baseline": str(BASE.relative_to(ROOT)), "oracle": str(ORAC.relative_to(ROOT))}}
    (OUT / "g0_verdict.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(summ.round(4).to_string(index=False))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
