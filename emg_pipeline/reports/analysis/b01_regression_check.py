"""Step 0b, task 3: no-regression check of the modified evaluate_loso.py.

Compares loso_per_subject.csv / loso_summary.csv / loso_confusion_*.csv / loso_paired_tests.csv of the new
default run with the Step 0 run, value by value (timing columns excluded, they are wall-clock).

Run from the repo root:
  python emg_pipeline/reports/analysis/b01_regression_check.py <new_dir> [<old_dir>]
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "artifacts" / "emg_pipeline" / "loso"
TIME = {"fit_seconds", "predict_seconds"}


def compare(old: Path, new: Path, name: str, drop=()):
    a = pd.read_csv(old / name, dtype=str, keep_default_na=False)
    b = pd.read_csv(new / name, dtype=str, keep_default_na=False)
    cols = [c for c in a.columns if c not in drop]
    res = {"file": name, "same_shape": a.shape == b.shape, "same_columns": list(a.columns) == list(b.columns),
           "columns_compared": len(cols), "rows": len(a)}
    if res["same_shape"] and res["same_columns"]:
        diff = (a[cols] != b[cols])
        res["n_cells_different"] = int(diff.values.sum())
        res["columns_with_differences"] = [c for c in cols if diff[c].any()]
    return res


def main():
    new = Path(sys.argv[1])
    old = Path(sys.argv[2]) if len(sys.argv) > 2 else OLD
    names = ["loso_per_subject.csv", "loso_summary.csv", "loso_paired_tests.csv"] + sorted(
        p.name for p in old.glob("loso_confusion_*.csv"))
    out = [compare(old, new, n, TIME if n == "loso_per_subject.csv" else ()) for n in names]
    ro, rn = (json.loads((d / "loso_report.json").read_text(encoding="utf-8")) for d in (old, new))
    keys = ["global_calibration_per_fold", "own_calibration_per_subject", "trial_index_sha256", "dataset", "seed",
            "sampling", "n_fit_windows", "versions", "preprocessing"]
    report_same = {k: ro.get(k) == rn.get(k) for k in keys}
    ok = all(r.get("n_cells_different") == 0 for r in out) and all(report_same.values())
    result = {"old_dir": str(old), "new_dir": str(new), "files": out, "report_fields_identical": report_same,
              "new_report_fields": sorted(set(rn) - set(ro)), "identical": ok,
              "excluded_columns": sorted(TIME)}
    (new / "regression_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
