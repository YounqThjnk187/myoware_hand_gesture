"""Read-only: per-subject "class collapse" in LOSO (a gesture almost never recognised for a held-out subject).

collapse(subject, class) = recall < 0.10 for at least 3 of the 5 models.
Run from the repo root:  python -m emg_pipeline.reports.analysis.a06_class_collapse
"""

import json
from pathlib import Path

import pandas as pd

from emg_pipeline import config

OUT = Path(__file__).resolve().parent / "out"
SHORT = ["fist", "thumb", "rest", "finger", "middle_ring"]


def main() -> None:
    ps = pd.read_csv(config.OUT_DIR / "loso" / "loso_per_subject.csv")
    rows = []
    for s, d in ps.groupby("subject"):
        for c in SHORT:
            n_low = int((d["recall_" + c] < 0.10).sum())
            rows.append({"subject": int(s), "class": c, "n_models_recall_lt_0.10": n_low,
                         "recall_mean_5_models": float(d["recall_" + c].mean()), "collapse": n_low >= 3})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "a06_class_collapse.csv", index=False, float_format="%.3f")
    col = t[t.collapse]
    acc = ps.groupby("subject").acc.mean()
    with_c = sorted(col.subject.unique().tolist())
    res = {
        "collapsed_pairs": col[["subject", "class", "n_models_recall_lt_0.10", "recall_mean_5_models"]].round(3).to_dict(orient="records"),
        "n_subjects_with_collapse": len(with_c),
        "subjects_with_collapse": with_c,
        "collapses_per_class": col["class"].value_counts().to_dict(),
        "mean_acc_subjects_with_collapse": float(acc.loc[with_c].mean()),
        "mean_acc_subjects_without_collapse": float(acc.drop(with_c).mean()),
    }
    (OUT / "a06_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
