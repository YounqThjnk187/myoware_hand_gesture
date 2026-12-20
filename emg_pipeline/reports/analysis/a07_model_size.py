"""Read-only: size of the production SVM vs the evaluation-only SVM that was benchmarked on the Pi.

Prediction cost of an RBF SVC grows with the number of support vectors, so the Pi latency measured for
the evaluation-only bundle (fit on 15,000 windows) does not transfer to the production bundle (fit on
every valid window). No timing is done here; only model attributes and file sizes are read.
Run from the repo root:  python -m emg_pipeline.reports.analysis.a07_model_size
"""

import json
from pathlib import Path

import joblib

from emg_pipeline import config

OUT = Path(__file__).resolve().parent / "out"


def describe(path: Path) -> dict:
    b = joblib.load(str(path))
    svc = b["model"].named_steps.get("svc") if hasattr(b["model"], "named_steps") else None
    return {"path": str(path.relative_to(config.ROOT)), "model_name": b["model_name"],
            "training_scope": b.get("training_scope"), "n_fit_windows": b.get("training", {}).get("n_windows"),
            "n_support_vectors": int(svc.support_vectors_.shape[0]) if svc is not None else None,
            "file_mb": round(path.stat().st_size / 2 ** 20, 2)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"production": describe(config.MODEL_PATH),
           "evaluation_only_benchmarked_on_pi": describe(config.OUT_DIR / "evaluation_only" / "gesture_model_eval_only.joblib")}
    p, e = res["production"]["n_support_vectors"], res["evaluation_only_benchmarked_on_pi"]["n_support_vectors"]
    res["sv_ratio_production_over_eval"] = round(p / e, 2) if p and e else None
    (OUT / "a07_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
