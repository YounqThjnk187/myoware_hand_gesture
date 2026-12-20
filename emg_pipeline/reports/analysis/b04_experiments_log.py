"""Step 0b, task 7: create emg_pipeline/reports/experiments.csv (columns of STATUS_AND_ROADMAP 2.0, point 6).

One row per (run, endpoint). Endpoint "mean3" = per-subject acc averaged over LDA, MLP, SVM (primary);
single-model rows are secondary. delta / n_improved / wilcoxon_p / worst_subject_delta are paired per subject
against the baseline named in config_diff (empty for baselines). Refuses to overwrite an existing log.

Run from the repo root:  python emg_pipeline/reports/analysis/b04_experiments_log.py
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[3]
STEP = ROOT / "artifacts" / "emg_pipeline" / "step0b"
OUT = ROOT / "emg_pipeline" / "reports" / "experiments.csv"
MODELS = ["lda", "knn", "rf", "mlp", "svm"]
MEAN3 = ["lda", "mlp", "svm"]
COLS = ["exp_id", "step", "git_commit", "config_diff", "models", "n_subjects", "seed", "acc_mean", "acc_sd",
        "acc_min", "f1_mean", "delta_vs_baseline", "n_improved", "wilcoxon_p", "worst_subject_delta", "gate",
        "out_dir", "runtime_s"]


def per_subject(d: Path, ep: str):
    t = pd.read_csv(d / "loso_per_subject.csv")
    acc = t.pivot(index="subject", columns="model", values="acc")
    f1 = t.pivot(index="subject", columns="model", values="macro_f1")
    if ep == "mean3":
        return acc[MEAN3].mean(axis=1), f1[MEAN3].mean(axis=1)
    return acc[ep], f1[ep]


def main():
    if OUT.exists():
        sys.exit("experiments.csv already exists: {}".format(OUT))
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "emg_pipeline/evaluate_loso.py"],
                                    cwd=str(ROOT), text=True).strip()
    commit = head + ("+uncommitted(evaluate_loso.py)" if dirty else "")
    verdict = json.loads((STEP / "compare" / "g0_verdict.json").read_text(encoding="utf-8"))
    runs = [
        ("E0b-01", "regression_default20", None, "default flags (calibration=global, 20 subjects); "
         "no-regression check vs artifacts/emg_pipeline/loso", "identical to Step 0 (regression_check.json)"),
        ("E0b-02", "baseline16_global", None, "--exclude-subjects <lockbox> --save-proba (calibration=global)",
         "baseline"),
        ("E0b-03", "oracle16", "baseline16_global", "--calibration oracle --exclude-subjects <lockbox> --save-proba "
         "(vs E0b-02)", "G0: " + verdict["G0"]),
    ]
    rows = []
    for exp, d, base, diff, gate in runs:
        rep = json.loads((STEP / d / "loso_report.json").read_text(encoding="utf-8"))
        for ep in ["mean3"] + MODELS:
            a, f = per_subject(STEP / d, ep)
            r = {"exp_id": "{}-{}".format(exp, ep), "step": "0b", "git_commit": commit, "config_diff": diff,
                 "models": "mean(lda,mlp,svm)" if ep == "mean3" else ep, "n_subjects": len(a),
                 "seed": rep["seed"], "acc_mean": a.mean(), "acc_sd": a.std(ddof=1), "acc_min": a.min(),
                 "f1_mean": f.mean(), "delta_vs_baseline": np.nan, "n_improved": np.nan, "wilcoxon_p": np.nan,
                 "worst_subject_delta": np.nan, "gate": gate if ep == "mean3" else "secondary endpoint",
                 "out_dir": str((STEP / d).relative_to(ROOT)).replace("\\", "/"),
                 "runtime_s": round(rep["runtime_seconds"], 1)}
            if base:
                b, _ = per_subject(STEP / base, ep)
                dd = (a - b).to_numpy()
                r.update({"delta_vs_baseline": dd.mean(), "n_improved": int((dd > 0).sum()),
                          "wilcoxon_p": float(wilcoxon(dd).pvalue), "worst_subject_delta": dd.min()})
            rows.append(r)
    pd.DataFrame(rows)[COLS].to_csv(OUT, index=False, float_format="%.6f")
    print(pd.DataFrame(rows)[COLS].to_string(index=False))


if __name__ == "__main__":
    main()
