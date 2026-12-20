"""Step 0b, task 1: freeze the lockbox (option A) before any experiment.

Rule (fixed before looking at any Step 0b result):
  * difficulty of a subject = mean over the 5 models of its LOSO window accuracy in the Step 0 run
    (artifacts/emg_pipeline/loso/loso_per_subject.csv);
  * sort the 20 subjects by (difficulty, subject id) ascending and cut them into 4 quartiles of 5;
  * rng = numpy.random.RandomState(42); for quartile 1 (hardest) .. 4 (easiest) draw one subject with
    rng.choice(sorted subject ids of that quartile).
Writes emg_pipeline/reports/lockbox.json. Refuses to overwrite an existing lockbox.

Run from the repo root:  python emg_pipeline/reports/analysis/b00_lockbox.py
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "artifacts" / "emg_pipeline" / "loso" / "loso_per_subject.csv"
OUT = ROOT / "emg_pipeline" / "reports" / "lockbox.json"
SEED = 42


def main():
    if OUT.exists():
        sys.exit("lockbox already frozen: {}".format(OUT))
    df = pd.read_csv(SRC)
    models = sorted(df.model.unique())
    assert len(models) == 5 and df.subject.nunique() == 20
    diff = df.groupby("subject")["acc"].mean()
    order = sorted(diff.index, key=lambda s: (diff[s], s))
    quartiles = [sorted(int(s) for s in order[5 * q: 5 * q + 5]) for q in range(4)]
    rng = np.random.RandomState(SEED)
    picks = [int(rng.choice(q)) for q in quartiles]
    lockbox = {
        "lockbox_subjects": sorted(picks),
        "picks_by_quartile": {"Q{}".format(k + 1): p for k, p in enumerate(picks)},
        "quartiles": {"Q{}".format(k + 1): q for k, q in enumerate(quartiles)},
        "difficulty_mean_acc_5_models": {str(int(s)): round(float(diff[s]), 6) for s in order},
        "rule": "difficulty = mean LOSO acc over {} in the Step 0 run; sort by (difficulty, subject) ascending; "
                "4 quartiles of 5 (Q1 hardest); rng = numpy.random.RandomState({}); for Q1..Q4 in order, "
                "pick rng.choice(sorted subject ids of the quartile)".format(models, SEED),
        "seed": SEED,
        "source": str(SRC.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
        "policy": "Frozen at the start of Step 0b, before any Step 0b experiment. These subjects are excluded "
                  "(--exclude-subjects) from every training, test and subject-level analysis until the single "
                  "final lockbox evaluation (Step F).",
        "frozen_by": "emg_pipeline/reports/analysis/b00_lockbox.py",
    }
    OUT.write_text(json.dumps(lockbox, indent=2), encoding="utf-8")
    print(json.dumps({k: lockbox[k] for k in ("lockbox_subjects", "picks_by_quartile", "quartiles")}, indent=2))


if __name__ == "__main__":
    main()
