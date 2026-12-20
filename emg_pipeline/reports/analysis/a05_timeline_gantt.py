"""Timeline (relative weeks) and Gantt chart for the roadmap; machine time derived from Bước 0 runtimes.

Machine-time basis (measured in Bước 0, see a01_timing.csv / loso_report.json):
  full LOSO run, 5 models, 20 folds, --n-jobs 10 on 20 logical CPUs: 404.5 s ~ 6.8 min
  screening run without RF (LDA + kNN + MLP + SVM): ~65 s ~ 1.1 min (wall time apportioned by task seconds)
Durations are working days (5 per week) for 1 person + agent; three-point estimates (optimistic/expected/pessimistic).

Run from the repo root:  python -m emg_pipeline.reports.analysis.a05_timeline_gantt
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FIG = HERE.parent / "figures"

FULL_MIN = 404.5 / 60
SCREEN_MIN = 65.0 / 60

# id, label, depends_on, (opt, exp, pess) days, screen runs, full runs, cost multiplier, gate, output
MAIN = [
    ("0b", "0b. Chẩn đoán người điểm thấp + oracle calibration + hạ tầng", [], (2, 3, 4), 0, 2, 1.0,
     "G0: oracle Δacc ≥ 0.03 → giữ Bước 2; chốt cơ chế lockbox", "diag_low_subjects.md, oracle_calib CSV, experiments.csv"),
    ("1", "1. Lọc theo nguồn dữ liệu (DS1 60 Hz / MyoWare 50 Hz)", ["0b"], (2, 3, 4), 4, 2, 1.0,
     "G1: không kém hơn (Δ ≥ −0.015) + PSD sạch", "filter profile, PSD trước/sau, bảng LOSO"),
    ("2", "2. Few-shot calibration k = 0..3 (+ z-score, fine-tune)", ["1"], (4, 5, 7), 50, 3, 1.0,
     "G2: gate cải tiến; nếu G0 thất bại → bỏ qua, sang 4", "đường cong acc theo k"),
    ("4", "4. Đặc trưng liên kênh + ablation nhóm", ["2"], (3, 4, 6), 10, 2, 1.0,
     "G4: gate cải tiến trên Fist↔Mid+ring", "ablation table"),
    ("3", "3. Augmentation biên độ/nhiễu + lọc ngoại lai", ["4"], (3, 4, 6), 10, 2, 3.0,
     "G3: gate cải tiến", "bảng augmentation"),
    ("5", "5. Tinh chỉnh mô hình (GroupKFold theo người)", ["3"], (4, 5, 8), 0, 2, 1.0,
     "G5: gate cải tiến + độ trễ Pi ≤ 50 ms", "grid results, model card"),
    ("6", "6. Hậu xử lý (EMA, vote 5–7, hysteresis, ngưỡng)", ["5"], (2, 2, 3), 0, 1, 1.0,
     "G6: acc_decided ↑ ở coverage ≥ 0.95", "đường cong acc–coverage"),
    ("7", "7. Kiểm tra nhãn trong trial (tùy chọn)", ["6"], (1, 1.5, 3), 3, 1, 1.0,
     "G7: chỉ giữ nếu gate cải tiến", "QC nhãn"),
    ("F", "Lockbox 1 lần + refit production + báo cáo cuối", ["7"], (2, 3, 4), 0, 1, 1.0,
     "Go/No-go triển khai", "final report, bundle mới"),
]
TUNING_MACHINE_H = (2, 4, 6)  # Bước 5 nested grid, see report §2.1 Bước 5

MYOWARE = [
    ("M1", "M1. Bench test + firmware 12 byte + quy đổi ADC→V", [], 0, (5, 7, 10)),
    ("M2", "M2. Thí điểm 1–2 người (cần profile 50 Hz của Bước 1)", ["1"], None, (3, 5, 7)),
    ("M3", "M3. Thu chính thức: phiên A 100 + phiên B 50 trial/người", ["M2", "2"], None, (10, 15, 20)),
    ("M4", "M4. Đánh giá domain shift DS1 → MyoWare", ["F", "M3"], None, (3, 5, 8)),
]


def schedule(k):
    """Start/end (days) of every task with point estimate index k (0 opt, 1 exp, 2 pess)."""
    end, start = {}, {}
    for tid, _, deps, dur, *_ in MAIN:
        start[tid] = max([end[d] for d in deps], default=0)
        end[tid] = start[tid] + dur[k]
    for tid, _, deps, s0, dur in MYOWARE:
        start[tid] = s0 if s0 is not None else max(end[d] for d in deps)
        end[tid] = start[tid] + dur[k]
    return start, end


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    sched = [schedule(k) for k in range(3)]
    rows = []
    for tid, label, deps, dur, n_screen, n_full, mult, gate, output in MAIN:
        machine = (n_screen * SCREEN_MIN + n_full * FULL_MIN) * mult
        if tid == "5":
            machine_txt = "{}–{} h (nested grid) + {:.0f} min".format(TUNING_MACHINE_H[0], TUNING_MACHINE_H[2], n_full * FULL_MIN)
        else:
            machine_txt = "≈ {:.0f} min".format(machine)
        rows.append({"id": tid, "task": label, "depends_on": ", ".join(deps) or "–",
                     "days_opt_exp_pess": "{}/{}/{}".format(*dur), "loso_runs_screen_full": "{} / {}".format(n_screen, n_full),
                     "machine_time": machine_txt, "gate": gate, "output": output,
                     "start_day_exp": sched[1][0][tid], "end_day_exp": sched[1][1][tid],
                     "end_week_opt_exp_pess": "{:.1f}/{:.1f}/{:.1f}".format(*(s[1][tid] / 5 for s in sched))})
    for tid, label, deps, _, dur in MYOWARE:
        rows.append({"id": tid, "task": label, "depends_on": ", ".join(deps) or "–",
                     "days_opt_exp_pess": "{}/{}/{}".format(*dur), "loso_runs_screen_full": "–", "machine_time": "–",
                     "gate": "", "output": "", "start_day_exp": sched[1][0][tid], "end_day_exp": sched[1][1][tid],
                     "end_week_opt_exp_pess": "{:.1f}/{:.1f}/{:.1f}".format(*(s[1][tid] / 5 for s in sched))})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "a05_timeline.csv", index=False)
    totals = {
        "main_track_end_days_opt_exp_pess": [s[1]["F"] for s in sched],
        "main_track_end_weeks_opt_exp_pess": [round(s[1]["F"] / 5, 1) for s in sched],
        "if_step2_skipped_end_days_opt_exp_pess": [s[1]["F"] - MAIN[2][3][k] for k, s in enumerate(sched)],
        "myoware_end_weeks_opt_exp_pess": [round(s[1]["M4"] / 5, 1) for s in sched],
        "basis": {"full_run_min": FULL_MIN, "screen_run_min": SCREEN_MIN},
    }
    (OUT / "a05_summary.json").write_text(json.dumps(totals, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- Gantt ----
    s_exp, e_exp = sched[1]
    e_pess = sched[2][1]
    s_pess = sched[2][0]
    items = [(r[0], r[1], "main") for r in MAIN] + [(r[0], r[1], "myo") for r in MYOWARE]
    fig, ax = plt.subplots(figsize=(14, 7), constrained_layout=True)
    for y, (tid, label, track) in enumerate(items):
        col = "#4c72b0" if track == "main" else "#dd8452"
        ax.barh(y, e_exp[tid] - s_exp[tid], left=s_exp[tid], color=col, alpha=0.9)
        ax.barh(y, e_pess[tid] - s_pess[tid], left=s_pess[tid], color="none", edgecolor=col, hatch="//", lw=0.8)
        if track == "main" and tid not in ("7",):
            ax.plot(e_exp[tid], y, marker="D", color="crimson", ms=7, zorder=3)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([lab for _, lab, _ in items], fontsize=9)
    ax.invert_yaxis()
    weeks = int(max(e_pess.values()) // 5) + 2
    ax.set_xticks([5 * w for w in range(weeks)])
    ax.set_xticklabels(["T{}".format(w + 1) for w in range(weeks)])
    for w in range(weeks):
        ax.axvline(5 * w, color="grey", lw=0.4, ls=":")
    ax.set_xlabel("Tuần tương đối (đầu mỗi tuần, 5 ngày làm việc)")
    ax.set_title("Roadmap: thanh đặc = dự kiến, khung gạch = bi quan; ◆ = điểm quyết định (gate)\n"
                 "Xanh = pipeline (tuần tự), cam = track thu dữ liệu MyoWare")
    fig.savefig(str(FIG / "fig_c_gantt.png"), dpi=130)
    plt.close(fig)
    pd.set_option("display.width", 250)
    print(t[["id", "depends_on", "days_opt_exp_pess", "loso_runs_screen_full", "machine_time", "start_day_exp",
             "end_day_exp", "end_week_opt_exp_pess"]].to_string(index=False))
    print(json.dumps(totals, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
