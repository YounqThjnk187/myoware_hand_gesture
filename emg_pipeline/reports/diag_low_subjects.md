# Bước 0b: chẩn đoán người điểm thấp và oracle calibration

*Ngày chạy: 2026-12-20. Code: HEAD `1206e17` + thay đổi chưa commit ở `emg_pipeline/evaluate_loso.py` và `tests/test_evaluate_loso.py`. Mọi số có file nguồn ghi ngay cạnh; đường dẫn tương đối từ gốc repo.*

**Nhãn:** **[Đo được]** có artifact · **[Suy luận]** hợp lý, chưa kiểm chứng · **[Giả thuyết]** cần thí nghiệm.

## 0. Tóm tắt

1. **Lockbox** (chốt trước mọi thí nghiệm): **S8, S16, S17, S19**. Phát triển trên 16 người còn lại. [`emg_pipeline/reports/lockbox.json`]
2. **Không hồi quy:** chạy mặc định (20 người, 5 mô hình, seed 42) cho ra `loso_per_subject.csv`, `loso_summary.csv`, 5 `loso_confusion_*.csv` và `loso_paired_tests.csv` **trùng từng ô** với Bước 0 (đã loại 2 cột thời gian). [`artifacts/emg_pipeline/step0b/regression_default20/regression_check.json`]
3. **Oracle vs global (16 người, endpoint mean3 = TB LDA/MLP/SVM):** Δmean = **+0.0305**, Δmedian = +0.0291, 10/16 người cải thiện, Wilcoxon p = 0.193, người giảm nhiều nhất S12 −0.092, ΔF1 = +0.039. [`artifacts/emg_pipeline/step0b/compare/oracle_vs_global_summary.csv`]
4. **G0: lưng chừng.** 0.03 ≤ 0.0305 < 0.035, đúng vùng mà ngưỡng G0 (0.03) và ngưỡng X của gate cải tiến cho n = 16 (0.035) mâu thuẫn nhau. **Không tự quyết**, xem mục 5. [`artifacts/emg_pipeline/step0b/compare/g0_verdict.json`]
5. **Chẩn đoán (S11, S18, S20, S12; S19 đã vào lockbox nên bị bỏ):** không thấy lỗi ánh xạ người/trial hay lỗi thứ tự khối nhãn. Sụp lớp mang tính **hệ thống** (20/20 trial của lớp bị sụp có cùng một kiểu dự đoán sai). Với S11, S20 và S12, mẫu kích hoạt lệch rõ khỏi người train **sau khi đã loại mọi độ lợi theo kênh**, và oracle không sửa được lớp sụp. S18 là ngoại lệ: oracle giúp nhiều (+0.171).

## 1. Lockbox (phương án A)

- **Quy tắc** (viết trong [analysis/b00_lockbox.py](analysis/b00_lockbox.py) trước khi chạy bất kỳ thí nghiệm 0b nào):
  - Độ khó = acc trung bình 5 mô hình của từng người trong `artifacts/emg_pipeline/loso/loso_per_subject.csv` (SHA-256 lưu trong `lockbox.json`).
  - Sắp tăng dần theo (độ khó, mã người), chia 4 tứ phân vị × 5 người.
  - `numpy.random.RandomState(42)`; lần lượt Q1 → Q4, mỗi tứ phân vị `rng.choice(danh sách mã người đã sắp)`.
- **Kết quả [Đo được]:**

  | Tứ phân vị | Thành viên | Rút |
  |---|---|---|
  | Q1 (khó nhất) | 11, 12, 18, 19, 20 | **19** |
  | Q2 | 1, 6, 9, 15, 17 | **17** |
  | Q3 | 3, 7, 8, 10, 14 | **8** |
  | Q4 | 2, 4, 5, 13, 16 | **16** |

- **Hệ quả:** S19, người khó nhất ở Bước 0 (TB 5 mô hình 0.461), nằm trong lockbox nên không được chẩn đoán. Dev set còn 4 trong 5 người Q1, nên trung bình dev thấp hơn bộ 20 người.

## 2. Thay đổi code

`emg_pipeline/evaluate_loso.py` (mặc định giữ nguyên hành vi):

| Cờ | Hành vi |
|---|---|
| `--calibration {global,oracle}` (mặc định `global`) | `oracle`: người test dùng hệ số P95-RMS tính từ **toàn bộ** trial của chính họ (`Calibration.fit(filtered[test_idx])`), có assert bằng đúng hệ số đã cache. Người train, hệ số chung và **mọi assert chống rò rỉ phía train** giữ nguyên ở cả hai chế độ. Phần nới duy nhất là hệ số của người test. Sau vòng lặp có assert `test_scale` = global (chế độ global) hoặc = hệ số riêng (chế độ oracle). |
| `--save-proba` | `proba_<model>.npz`: `proba` (cửa sổ × 5), `y_true`, `subject`, `mov`, `trial` (khóa trial của file .mat), `window` (vị trí trong trial), `classes`, `gestures`, `model`, `calibration`. Có assert ánh xạ cửa sổ → người. |
| `--exclude-subjects` | Loại mọi trial của các người này **trước** cache, hiệu chuẩn và chia fold. Báo lỗi nếu mã người không tồn tại. Có assert không người bị loại nào xuất hiện ở train/fit/test. |

`loso_report.json` có thêm các trường `calibration`, `excluded_subjects`, `save_proba`, `test_calibration_per_fold`. Các trường cũ giữ nguyên.

**Test** (`python -m unittest discover -s tests`): **26/26 pass**. Trong `tests/test_evaluate_loso.py` có 11 test: 5 test cũ và 6 test mới:
- mặc định = global;
- oracle chỉ đổi phía test (F_tr, g_tr, global scale, train subjects giữ nguyên; F_te = đặc trưng đã cache với hệ số riêng);
- `run_task` chỉ trả proba khi được yêu cầu, và argmax của proba khớp acc;
- `exclude_subjects`;
- end-to-end `main` với cả ba cờ (dữ liệu giả lập; kiểm tra ánh xạ (mov, trial) → (người, nhãn) của từng cửa sổ trong npz);
- `main` mặc định không sinh npz.

**Kiểm tra không hồi quy [Đo được]:** 8 file CSV, 0 ô khác (`regression_check.json`). Các trường `global_calibration_per_fold`, `own_calibration_per_subject`, `trial_index_sha256`, `dataset`, `versions`, `preprocessing` của report cũng trùng.

## 3. Oracle vs global trên 16 người

Cả hai lần chạy: seed 42, `--n-jobs 10`, `--save-proba`, `--exclude-subjects 8 16 17 19`. Thư mục: `artifacts/emg_pipeline/step0b/baseline16_global/` và `.../oracle16/`.

**Bảng 1. So sánh theo cặp, theo người** ([oracle_vs_global_summary.csv](../../artifacts/emg_pipeline/step0b/compare/oracle_vs_global_summary.csv))

| Endpoint | acc global → oracle | Δmean | Δmedian | # cải thiện / giảm | Wilcoxon p | Δ tệ nhất (người) | Δ người thấp nhất (global) | ΔF1 mean (p) |
|---|---|---|---|---|---|---|---|---|
| **mean3** | 0.632 → 0.663 | **+0.0305** | +0.0291 | 10 / 6 | 0.193 | −0.092 (S12) | +0.171 (S18) | +0.039 (0.117) |
| LDA | 0.656 → 0.687 | +0.0304 | +0.0135 | 12 / 4 | 0.074 | −0.069 (S12) | +0.121 (S18) | +0.040 (0.083) |
| kNN | 0.623 → 0.636 | +0.0122 | +0.0035 | 11 / 5 | 0.323 | −0.106 (S13) | −0.013 (S20) | +0.009 (0.669) |
| RF | 0.638 → 0.693 | +0.0549 | +0.0157 | 9 / 7 | 0.375 | −0.123 (S20) | +0.419 (S18) | +0.076 (0.193) |
| MLP | 0.614 → 0.650 | +0.0360 | +0.0306 | 9 / 7 | 0.348 | −0.094 (S12) | +0.204 (S18) | +0.047 (0.211) |
| SVM | 0.626 → 0.651 | +0.0251 | +0.0057 | 8 / 8 | 0.597 | −0.113 (S12) | +0.189 (S18) | +0.029 (0.495) |

- **[Đo được]** Theo người (mean3, [oracle_vs_global_per_subject.csv](../../artifacts/emg_pipeline/step0b/compare/oracle_vs_global_per_subject.csv)): S7 +0.229, S18 +0.171, S15 +0.082, S10 +0.076, …, S13 −0.075, S12 −0.092. 4 người có Δ > +0.06, 2 người có Δ < −0.06.
- **[Đo được] Δmean phụ thuộc vào 1–2 người** ([delta_sensitivity.json](../../artifacts/emg_pipeline/step0b/compare/delta_sensitivity.json)): bỏ lần lượt từng người, Δmean dao động **0.017–0.039**. Bỏ S7 còn 0.017, bỏ S18 còn 0.021.
- **[Đo được] Oracle dời lỗi giữa các lớp chứ không đồng loạt sửa** ([recall_mean3_per_subject.csv](../../artifacts/emg_pipeline/step0b/compare/recall_mean3_per_subject.csv)): Δrecall trung bình là Fist +0.063, **Thumb −0.070**, Rest −0.015, Finger +0.108, Mid+ring +0.066. Nhiều người có thay đổi lớn theo cả hai chiều, ví dụ S4 Fist +0.80 nhưng Mid+ring −0.77; S7 Mid+ring +0.79; S13 Fist −0.50 và Thumb −0.48.
- Gate cải tiến đầy đủ cho n = 16 (chỉ để tham chiếu): (i) Δ ≥ 0.035 **không đạt**, (ii) p < 0.05 **không đạt**, (iii) ≥ 11/16 **không đạt** (10), (iv) không người nào giảm > 0.06 **không đạt** (S12 −0.092, S13 −0.075), min acc không giảm **đạt**, (v) ΔF1 ≥ 0 **đạt**.

## 4. Chẩn đoán S11, S18, S20, S12

Phương pháp ([analysis/b03_diag_low_subjects.py](analysis/b03_diag_low_subjects.py), đầu ra `artifacts/emg_pipeline/step0b/diag/`):
- Phép chiếu LDA (StandardScaler + LDA 4 thành phần) và mọi phân bố tham chiếu đều **fit chỉ trên 15 người train của fold** đó. Lockbox bị loại trước khi nạp.
- Khoảng cách tính trong không gian LDA 4D, nơi hiệp phương sai trong lớp gộp ≈ đơn vị.
- "Mẫu kích hoạt không phụ thuộc độ lợi" P = log RMS[lớp, kênh] − TB theo lớp của log RMS[·, kênh]. P bất biến với **mọi** độ lợi theo từng kênh, tức là bất biến với mọi thứ một hiệu chuẩn thang theo kênh có thể thay đổi. z của P tính so với 15 người train. Tham chiếu: trung vị của max|z| trên 16 người dev là **1.89**.

**Bảng 2. Tổng hợp** (mean3; ma trận đầy đủ ở [confusion_per_subject.csv](../../artifacts/emg_pipeline/step0b/diag/confusion_per_subject.csv); khoảng cách ở [lda_centroid_distances_all_dev.csv](../../artifacts/emg_pipeline/step0b/diag/lda_centroid_distances_all_dev.csv); P ở [channel_pattern_low_subjects.csv](../../artifacts/emg_pipeline/step0b/diag/channel_pattern_low_subjects.csv); tỉ lệ so với Rest ở [channel_rms_all_dev.csv](../../artifacts/emg_pipeline/step0b/diag/channel_rms_all_dev.csv))

| Người | acc mean3 global → oracle | Hệ số riêng / chung (ch1, ch2, ch3) | Lớp sụp (global → oracle) | max\|z\| của P |
|---|---|---|---|---|
| S11 | 0.514 → 0.562 | 1.26, 1.49, 2.27 | Thumb 0.00 → 0.00 (→ Fist 0.66, Rest 0.34); Mid+ring 0.25 → 0.46 (→ Fist) | **5.36** (Thumb ch3) |
| S18 | 0.386 → 0.557 | 1.17, 1.24, 1.56 | Thumb 0.00 → 0.17 (→ Finger 0.99 → 0.74); Fist 0.18 → 0.46 (→ Finger); Rest 0.43 → 0.84 | 1.60 |
| S20 | 0.496 → 0.468 | 1.87, 1.05, 1.80 | Thumb 0.00 → 0.01 (→ Mid+ring/Fist) | **4.69** (Thumb ch1) |
| S12 | 0.582 → 0.490 | 0.64, 0.74, 0.63 | Rest 0.31 → 0.11 (→ Thumb 0.68); Thumb 0.74 → **0.14** (→ Finger 0.83) | 2.76 |

### S11
- **[Đo được]** Thumb: 20/20 trial có đa số cửa sổ là Fist, cả global lẫn oracle ([trial_majority_mean3.csv](../../artifacts/emg_pipeline/step0b/diag/trial_majority_mean3.csv)). Tâm Thumb cách tâm Thumb của train 3.43 (global) và 4.53 (oracle). Trung vị 16 người là 1.91 / 1.90; S11 xếp hạng 14/16 và 15/16. Oracle **đẩy xa hơn**.
- **[Đo được]** RMS Thumb / RMS Rest = 1.27 / 1.28 / 1.17 (ch1/2/3), trong khi trung vị người train là 1.58 / 2.66 / 2.67. Tỉ lệ kênh của Thumb (0.44, 0.31, 0.26) gần với Rest (0.43, 0.30, 0.27) và Fist (0.41, 0.33, 0.26) của chính S11. Người train có trung vị tỉ lệ Thumb ch3 = 0.60. Giá trị z của P ở Thumb ch3 là −5.36, cao nhất trong 16 người dev.
- **[Đo được]** Mid+ring → Fist 0.75 (global), 0.54 (oracle). Rest → Fist 0.53 / 0.49.
- **[Suy luận]** Thumb của S11 gần như không tạo kích hoạt riêng ở ch3. Đây là lệch **mẫu** (bất biến với độ lợi), nên đổi thang không sửa được, và oracle xác nhận điều đó.
- **[Giả thuyết]** Có hai cách giải thích: người này làm Thumb với lực rất nhỏ, hoặc điện cực ch3 không nằm trên cơ gấp ngón cái. Không phân biệt được bằng dữ liệu hiện có. Rest → Fist có thể liên quan tới nhiễu lưới ở ch3 của S11, vốn chiếm 55% công suất Rest (Bước 0, `analysis/out/a03_per_subject_line_noise_and_spikes.csv`).

### S18
- **[Đo được]** Thumb → Finger 20/20 trial (global), 20/20 (oracle). Fist → Finger 20/20 trial (global), còn 9/20 (oracle). Rest: 4/20 trial đúng (global) → 20/20 (oracle).
- **[Đo được]** max|z| của P = 1.60, nằm trong vùng bình thường (trung vị 1.89). Thumb/Rest = 4.55 / 4.53 / 4.08, **cao hơn** trung vị train. Tâm Fist/Rest/Finger tiến gần tâm train khi dùng oracle: Fist 2.77 → 2.00, Rest 1.76 → 1.26, Finger 1.15 → 0.50.
- **[Suy luận]** S18 là trường hợp **lệch thang** điển hình. Mẫu kênh của S18 bình thường, và đổi hệ số kéo phần lớn các lớp về đúng chỗ (+0.171). Riêng Thumb vẫn bị nhận thành Finger dù P của Thumb không lệch: d(Thumb → tâm Finger train) = 1.03 (global) / 1.01 (oracle). Phần lệch này nằm ở đặc trưng ngoài biên độ (ZC/SSC/phổ/AR), chưa định vị được.

### S20
- **[Đo được]** Thumb: tâm cách tâm Thumb train 5.70 (global, hạng 16/16) và 4.66 (oracle, 16/16). Thumb/Rest ở ch1 = **17.1**, trung vị train 1.47. P Thumb ch1 có z = +4.69, Mid+ring ch1 có z = −3.53. Oracle: Thumb recall 0.00 → 0.01; Finger 0.47 → 0.31.
- **[Suy luận]** Thumb của S20 kích hoạt mạnh ch1 (kiểu "co cả nắm"), nên bị đọc thành Fist/Mid+ring. Đây là lệch mẫu, không phải lệch thang.

### S12
- **[Đo được]** Biên độ co rất thấp so với Rest: Thumb/Rest 0.86 / 1.04 / 1.53; Finger/Rest 0.99 / 1.21 / 1.93; Fist/Rest ở ch3 = 0.61 (Fist **nhỏ hơn** Rest ở ch3). Rest không phải lớp có RMS thấp nhất ở mọi kênh. Điều này cũng gặp ở S1, S6, S15 ([channel_pattern_reference_all_dev.csv](../../artifacts/emg_pipeline/step0b/diag/channel_pattern_reference_all_dev.csv)). Hệ số riêng / chung = 0.64–0.74.
- **[Đo được]** Rest → Thumb 20/20 trial (global) và 18/20 (oracle). Oracle làm Thumb sụp (0.74 → 0.14, Thumb → Finger 19/20 trial). Δ mean3 = **−0.092**, mức giảm lớn nhất trong 16 người.
- **[Suy luận]** Tỉ số tín hiệu co/nghỉ của S12 thấp. Hệ số P95-RMS bị Rest và nhiễu chi phối, nên nâng thang lên ×1/0.64 đẩy mọi lớp về phía "mạnh" (Rest → Thumb, Thumb → Finger). Đây là trường hợp hiệu chuẩn bằng một con số **gây hại**.
- **[Giả thuyết]** Lực co thấp hoặc tiếp xúc điện cực kém. Nhiễu lưới ở Rest (ch2 16% theo a03) góp phần.

### Kiểm tra nhãn và ánh xạ ([diag_summary.json](../../artifacts/emg_pipeline/step0b/diag/diag_summary.json))
- **[Đo được]** Số trial/lớp: S11 20/20/21/20/20, S12 20 × 5, S18 20 × 5, S20 20/20/19/19/20.
- **[Đo được]** Mọi trial của 4 người khớp **toàn bộ** 3 × 4500 mẫu với lát cắt `start:start+length` của nhóm TDMS tương ứng trong `P<s>.tdms` (sai khác tuyệt đối lớn nhất 1.8e-7, chỉ là làm tròn float32). Không nhóm TDMS nào được dùng hai lần. Cách tạo `trial_index.csv` ban đầu chỉ so 4 mẫu đầu, nên đây là kiểm tra mạnh hơn.
- **[Đo được]** Theo thời gian ghi (`wf_start_time`), cả 16 người dev đều ghi theo đúng **5 khối liên tục Mov1 → Mov5**, không có trial nào nằm ngoài khối.
- **[Đo được]** Không có cặp lớp nào bị hoán đổi hai chiều (A → B và B → A cùng > 0.5).
- **Kết luận:** không phát hiện lỗi ánh xạ người/trial hay lỗi nhãn ở mức trial.
- **Giới hạn:** kiểm tra này **không** loại trừ được trường hợp cả một khối được thực hiện sai cử chỉ, chẳng hạn S11 Thumb có biên độ gần Rest. Lỗi như vậy trông giống hệt "cách làm cử chỉ khác".

Hình: [lda2d_low_subjects.png](../../artifacts/emg_pipeline/step0b/diag/lda2d_low_subjects.png) (tâm global rỗng → tâm oracle đặc, nền là cửa sổ train), [channel_pattern_z.png](../../artifacts/emg_pipeline/step0b/diag/channel_pattern_z.png).

## 5. Gate G0

| Điều kiện | Giá trị | Kết luận |
|---|---|---|
| G0: Δmean (mean3) ≥ 0.03 | 0.0305 | đạt sát ngưỡng |
| Gate cải tiến n = 16: X = 0.035 | 0.0305 | không đạt |
| **Phán quyết** | 0.03 ≤ Δ < 0.035 | **Lưng chừng: chờ người dùng quyết định** |

Bằng chứng nghiêng về hai phía:
- **Nghiêng về "không đạt" [Đo được]:**
  - p = 0.19;
  - 10/16 người cải thiện;
  - bỏ S7 thì Δ còn 0.017;
  - 2 người giảm > 0.06;
  - với S11 và S20, lớp sụp không đổi hoặc xấu đi khi dùng oracle;
  - với S12, oracle gây hại.
- **Nghiêng về "đạt" [Đo được]:**
  - Δ dương ở cả 5/5 mô hình riêng lẻ, trong đó 4/5 có Δ ≥ 0.025 (RF +0.055);
  - người thấp nhất (S18) tăng +0.171, và S7 +0.229;
  - ΔF1 = +0.039.
- **[Suy luận]** Oracle là cận trên của hiệu chuẩn thang. Một phương pháp thực tế (2a, k trial) khó vượt được +0.03 trung bình, nên gate cải tiến (≥ 0.035) gần như chắc không đạt với 2a. Riêng việc thang ảnh hưởng **rất mạnh** tới ranh giới lớp ở từng người (Δrecall ±0.5–0.8) cho thấy mô hình đang dựa nhiều vào biên độ tuyệt đối. Điều này ủng hộ hướng đặc trưng bất biến thang (Bước 4).

## 6. Sai khác so với kế hoạch và điều chưa chắc

- **Lần oracle bị máy ngủ giữa chừng.** Máy vào Modern Standby từ 18:12 đến 19:52 (System log, Kernel-Power 506/507) trong lúc RF đang fit, nên `runtime_seconds` = 6313.9 s **không đại diện** (baseline là 416.3 s). Đã chạy lại riêng RF oracle (`step0b/oracle16_rf_rerun_after_standby/`): 0/272 ô khác, confusion trùng ([rerun_check.json](../../artifacts/emg_pipeline/step0b/oracle16_rf_rerun_after_standby/rerun_check.json)). LDA/kNN/MLP/SVM có thời gian fit bình thường.
- Lần hồi quy 20 người mất 672.9 s, so với 404.5 s ở Bước 0. Đây là thời gian đồng hồ, không ảnh hưởng kết quả; nguyên nhân chưa xác định.
- Roadmap ghi thư mục `oracle_calibration/`; ở đây theo yêu cầu dùng `artifacts/emg_pipeline/step0b/`.
- Mục (e) "Commit Bước 0" của roadmap **chưa làm** (ràng buộc: không commit). Cột `git_commit` của `experiments.csv` ghi `1206e17…+uncommitted(evaluate_loso.py)`.
- `emg_pipeline/README.md` chưa ghi ba cờ mới.
- Chẩn đoán dùng ensemble mean3 (proba trung bình 3 mô hình) cho phần đa số theo trial. Ma trận nhầm lẫn từng mô hình có trong `confusion_per_subject.csv`.
- Vị trí lỗi Thumb → Finger của S18 trong nhóm đặc trưng nào chưa được định vị; cần ablation theo nhóm (Bước 4).
- Chưa thể phân biệt "cách làm cử chỉ khác" với "khối trial thực hiện sai" ở S11 Thumb, vì không có video hay nhật ký phiên ghi.

## Tái tạo

```powershell
python emg_pipeline/reports/analysis/b00_lockbox.py                       # chỉ chạy 1 lần; từ chối ghi đè
python -m emg_pipeline.evaluate_loso --n-jobs 10 --diag-predict-agreement --out-dir artifacts/emg_pipeline/step0b/regression_default20
python emg_pipeline/reports/analysis/b01_regression_check.py artifacts/emg_pipeline/step0b/regression_default20
python -m emg_pipeline.evaluate_loso --n-jobs 10 --seed 42 --save-proba --exclude-subjects 8 16 17 19 --calibration global --out-dir artifacts/emg_pipeline/step0b/baseline16_global
python -m emg_pipeline.evaluate_loso --n-jobs 10 --seed 42 --save-proba --exclude-subjects 8 16 17 19 --calibration oracle --out-dir artifacts/emg_pipeline/step0b/oracle16
python emg_pipeline/reports/analysis/b02_oracle_compare.py
python -m emg_pipeline.reports.analysis.b03_diag_low_subjects
python emg_pipeline/reports/analysis/b04_experiments_log.py               # từ chối ghi đè experiments.csv
```
