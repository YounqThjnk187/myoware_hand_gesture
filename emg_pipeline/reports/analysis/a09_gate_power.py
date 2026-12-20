"""Read-only: power of the proposed gate thresholds, from the per-subject SD of paired differences measured in Bước 0 (a01_summary.json: gates.model_pair_sd_of_per_subject_diff.median).

Run from the repo root:  python emg_pipeline/reports/analysis/a09_gate_power.py
"""
from scipy.stats import binom, norm
import json
sd_d = 0.06864179230317108
out = {}
for n, X in ((20, 0.03), (16, 0.035)):
    p = float(norm.cdf(X / sd_d))
    se = sd_d / n ** 0.5
    out["n{}".format(n)] = {"X": X, "p_subject_improves_if_true_effect_X": p,
        "expected_improved": n * p,
        "P_improved_ge_sign_test_k": {k: float(binom.sf(k - 1, n, p)) for k in ((13, 15) if n == 20 else (11, 12))},
        "power_paired_z_alpha05_two_sided_at_X": float(norm.cdf(X / se - 1.959964))}
print(json.dumps(out, indent=1))
open("emg_pipeline/reports/analysis/out/a09_gate_power.json", "w").write(json.dumps(out, indent=1))
