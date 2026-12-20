# emg_pipeline: Status trước/sau Bước 0 (LOSO) và Roadmap Bước 1–7

*Báo cáo chỉ dựa trên code trong repo, các artifacts của Bước 0 (`artifacts/emg_pipeline/loso/`) và các phân tích chỉ đọc trong [analysis/](analysis/). Mọi con số có dòng tương ứng trong [CLAIMS_TO_SOURCES.csv](CLAIMS_TO_SOURCES.csv).*

**Nhãn phát biểu:** **[Đo được]** có artifact, **[Suy luận]** hợp lý nhưng chưa kiểm chứng, **[Giả thuyết]** cần thí nghiệm.

## Mục lục
- [Tóm tắt điều hành](#tóm-tắt-điều-hành)
- [Phần 1. Status và so sánh trước/sau Bước 0](#phần-1-status-và-so-sánh-trướcsau-bước-0)
  - [1.1 Pipeline hiện làm được gì](#11-pipeline-hiện-làm-được-gì-sau-bước-0)
  - [1.2 Bảng trước vs sau](#12-bảng-so-sánh-trước-vs-sau-bước-0)
  - [1.3 Kết quả và ý nghĩa](#13-kết-quả-con-số-trước-và-sau-và-ý-nghĩa)
  - [1.4 Sổ rủi ro](#14-sổ-rủi-ro-và-điểm-chưa-hợp-lý-còn-tồn-tại)
- [Phần 2. Kế hoạch Bước 1–7](#phần-2-kế-hoạch-các-bước-còn-lại)
  - [2.0 Nguyên tắc thực nghiệm và gate](#20-nguyên-tắc-thực-nghiệm)
  - [2.1–2.2 Từng bước](#21-kế-hoạch-từng-bước)
  - [2.3 Timeline](#23-timeline)
  - [2.4 Ma trận đối chiếu](#24-ma-trận-đối-chiếu)
- [Phụ lục: tái tạo số liệu](#phụ-lục-tái-tạo-số-liệu)

---

## Tóm tắt điều hành

1. **[Đo được]** Với người mới (LOSO, 20 người), cả 5 mô hình đạt acc trung bình **0.628–0.664**, độ lệch chuẩn theo người **0.10–0.12**, và người thấp nhất chỉ được **0.41–0.48**. Không cặp mô hình nào khác nhau có ý nghĩa (p nhỏ nhất = 0.076).
2. **[Đo được]** **Người** giải thích **85.5%** phương sai của acc theo người, còn **mô hình chỉ 1.2%**. Muốn cải thiện thì phải giải quyết khác biệt giữa người, không phải chọn mô hình. Vì vậy Bước 5 (tinh chỉnh mô hình) có ưu tiên thấp nhất.
3. **[Đo được]** Lỗi lớn nhất là **Fist → Middle+ring** (36–50% cửa sổ Fist). Tiếp theo là **Thumb ↔ Finger extension** và **Thumb → Rest** (12–20%).
4. **[Đo được]** Có 9/20 người bị **"sụp lớp"**: một cử chỉ gần như không bao giờ được nhận ra (recall < 0.10 ở ≥ 3/5 mô hình). Trường hợp hay gặp nhất là Thumb ở S11, S18, S19, S20.
5. **[Đo được, trái với kỳ vọng]** Hệ số hiệu chuẩn riêng của người test lệch hệ số chung **×0.37–×2.64**, nhưng độ lệch này **không tương quan** với acc (Spearman ρ = 0.09, p = 0.71). Lệch thang biên độ chưa được chứng minh là nguyên nhân chính.
6. **[Đo được]** Trong DS1, vùng 60 Hz đã bị notch analog cắt sâu (lõm −22 đến −25 dB ở 65–66 Hz). Notch 50 Hz của pipeline thì cắt khoảng **−6 dB năng lượng EMG thật** ở 50 Hz. Nhiễu lưới 60/120 Hz chỉ còn lại ở trial **Rest** của vài người, nhưng ở đó rất mạnh (tới 55% công suất kênh 3 của S11).
7. **[Đo được]** Chênh lệch 0.1 điểm giữa Pi và PC được **giải thích hoàn toàn** bởi `predict()` ≠ argmax `predict_proba` (0.46% cửa sổ). Ngoài ra, latency đo trên Pi (7.5 ms) là của **model production (32,294 support vector)**, còn accuracy đo trên Pi là của model đánh giá.
8. **Đề xuất thứ tự:**
   - Thêm **Bước 0b** (chẩn đoán người điểm thấp + thí nghiệm *oracle calibration*, khoảng 13 phút máy) trước Bước 2. Kết quả 0b quyết định Bước 2 nên làm hiệu chuẩn không giám sát hay fine-tune có nhãn.
   - Giữ Bước 1 (chi phí thấp, đồng thời là điều kiện cho dữ liệu MyoWare).
   - Đưa **Bước 4 lên trước Bước 3**.
   - Gộp Bước 7 vào QC của track MyoWare.

---

## Phần 1. Status và so sánh trước/sau Bước 0

### 1.1. Pipeline hiện làm được gì (sau Bước 0)

| Bước | Làm gì | File / hàm | Mới ở Bước 0? |
|---|---|---|---|
| Nạp + QC | Đọc `dataset_raw.npz` hoặc `.mat`, ánh xạ người từ `trial_index.csv` (96–101 trial/người), loại 6 trial có nhãn mâu thuẫn → 1994 trial | [dataset.py](../dataset.py) `load_dataset`, `subject_lookup`, `conflicting_trials` | Không |
| Lọc | Trừ DC → notch **50 Hz** Q=30 → Butterworth bậc 4, 20–450 Hz, causal → bỏ 300 mẫu | [processing.py](../processing.py) `design_filter`, `filter_emg`; [config.py](../config.py) dòng 25–29 | Không |
| Hiệu chuẩn | Hệ số = P95 RMS cửa sổ, tính theo người và kênh; người lạ dùng trung vị hệ số các người train | `processing.Calibration`, `train.fit_calibrations` | Không |
| Cửa sổ | 200 mẫu, bước 50 (chồng lấp 75%) → 81 cửa sổ/trial | `processing.sliding_windows` | Không |
| Đặc trưng | 11 × 3 kênh = 33, mỗi kênh độc lập | `processing.extract_features` | Không |
| Huấn luyện | LDA, kNN(7), RF(150), MLP(64,32), SVM(C=10, RBF). LDA/RF dùng mọi cửa sổ train; kNN/MLP/SVM dùng 15,000 | `train.build_models`, `train.evaluate` | Không |
| Đánh giá A | Trial split 80/20 (cùng người) + CV `StratifiedGroupKFold` trên mẫu con 10k | `train.split("trial")` | Không |
| Đánh giá B | Subject split 1 lần, giữ 4 người (S1, S2, S16, S18) | `train.split("subject")` | Không |
| **Đánh giá C** | **LOSO 20 fold**: mọi bước fit nằm trong fold; nhãn = argmax `predict_proba`; điểm theo người; Wilcoxon cặp; sanity assert | **[evaluate_loso.py](../evaluate_loso.py)** | **Có** |
| Hậu xử lý | Vote 3 cửa sổ, ngưỡng 0.6, trong phạm vi một trial | [recognizer.py](../recognizer.py) `vote` | Không (LOSO thêm `strict/decided/coverage`) |
| Đóng gói | Bundle joblib gồm model, `preprocessing_params`, hệ số hiệu chuẩn, provenance; production refit trên 1994 trial | `train.main`, `train.fit_production`; [predict.py](../predict.py) | Không |

**Tính năng mới của Bước 0** (tất cả trong [evaluate_loso.py](../evaluate_loso.py)):
- `--models`, `--n-jobs`, `--seed`, `--n-fit-windows`, `--sampling {stratified,uniform}`, `--diag-predict-agreement`, `--smoke`, `--out-dir`.
- Cache đặc trưng của người train, kèm assert trong mỗi fold.
- Bảy loại đầu ra: per-subject, summary, confusion, paired tests, report JSON, hình, log.
- 5 unit test trong [tests/test_evaluate_loso.py](../../tests/test_evaluate_loso.py).

### 1.2. Bảng so sánh Trước vs Sau Bước 0

| Hạng mục | Trước | Sau | Thay đổi | Nguồn |
|---|---|---|---|---|
| Giao thức "người mới" | 1 lần chia, 4 người test | LOSO 20 fold, mỗi fold 1 người | 4 → 20 người được đo | `train.py:56`, `loso_report.json` |
| Số mô hình có điểm theo subject | 4 (SVM chưa chạy) | 5 | +SVM | `train_report_subject_split.json`, `loso_summary.csv` |
| Nhãn dự đoán | `train.py`: argmax proba; `evaluate_model.py` (Pi): `predict()` | argmax proba cho mọi mô hình; tùy chọn đo bất đồng | Thống nhất + đo được độ lệch | `train.py:148`, `evaluate_model.py:31`, `loso_per_subject.csv` |
| `acc_voted` | 1 biến thể (None = sai) | `strict` (giống cũ), `decided`, `coverage` | Thêm 2 cột | `train.py:151`, `loso_per_subject.csv` |
| Mẫu con 15k | Uniform `rng.choice`, ngoài fold không có khái niệm người | Stratified theo (người, lớp) trong fold; `uniform` tái hiện đúng `train.py` | Chênh 0.002 acc với SVM (p = 0.67) | `train.py:131`, `svm_uniform_sampling/` |
| Thống kê | 1 con số/mô hình, CV std 0.05–0.10 | mean ± SD/min/median/max theo 20 người, số người < 0.5, Wilcoxon 10 cặp × 2 metric | Có phân bố + kiểm định | `loso_summary.csv`, `loso_paired_tests.csv` |
| Tái lập | Seed 42 | Seed, phiên bản thư viện, SHA-256 `trial_index.csv` (`120fe0cb…108c`), hệ số chung từng fold | Đầy đủ metadata | `loso_report.json` |
| Kiểm tra rò rỉ | Không có test | Assert trong mỗi fold + 5 unit test | Mới | `evaluate_loso.py:117–155, 394`, `tests/test_evaluate_loso.py` |
| File code | — | **Mới:** `emg_pipeline/evaluate_loso.py`, `tests/test_evaluate_loso.py`. **Sửa:** `emg_pipeline/README.md` (+19 dòng, chỉ tài liệu) | Chưa commit (untracked) | [analysis/out/a08_git_state.txt](analysis/out/a08_git_state.txt) |
| Artifacts | — | `artifacts/emg_pipeline/loso/` (11 file) + `smoke/` + `svm_uniform_sampling/` | Không ghi đè file cũ | [a08_hash_check_vs_before_step0.csv](analysis/out/a08_hash_check_vs_before_step0.csv) |

Kiểm tra không hồi quy:
- **[Đo được]** 41/42 file có trước Bước 0 giữ nguyên SHA-256. File duy nhất đổi là `README.md`, do Bước 0 chủ động cập nhật tài liệu.
- **[Đo được]** 20/20 unit test pass ([a08_unittest.txt](analysis/out/a08_unittest.txt)).
- `Document/SurfaceEMG…pdf` đã ở trạng thái "modified" từ trước Bước 0, không do Bước 0 gây ra.

### 1.3. Kết quả: con số trước và sau, và ý nghĩa

![Trước vs sau](figures/fig_a_before_after.png)

**Bảng 1. Acc / macro-F1 theo ba giao thức** ([a01_before_after.csv](analysis/out/a01_before_after.csv))

| Mô hình | Trial split acc / F1 | Subject split cũ acc / F1 (4 người) | **LOSO acc** mean ± SD [min, max] | **LOSO F1** mean ± SD [min, max] | # người acc < 0.5 | Trial − LOSO |
|---|---|---|---|---|---|---|
| LDA | 0.742 / 0.743 | **0.668** / 0.666 | 0.652 ± 0.124 [0.467, 0.857] | 0.610 ± 0.138 [0.382, 0.856] | 2 | 0.090 |
| kNN | 0.864 / 0.865 | 0.628 / 0.621 | 0.628 ± 0.121 [0.447, 0.814] | 0.606 ± 0.128 [0.368, 0.788] | 4 | 0.237 |
| RF | **0.918** / 0.918 | 0.641 / 0.632 | **0.664 ± 0.103** [0.482, 0.844] | **0.626 ± 0.126** [0.388, 0.838] | 3 | 0.254 |
| MLP | 0.896 / 0.896 | 0.649 / 0.639 | 0.648 ± 0.124 [0.412, 0.822] | 0.616 ± 0.137 [0.323, 0.798] | 2 | 0.248 |
| SVM | 0.899 / 0.900 | — | 0.637 ± 0.119 [0.434, 0.811] | 0.607 ± 0.129 [0.348, 0.804] | 3 | 0.263 |

**Thứ hạng và ý nghĩa:**
- **[Đo được] Thứ hạng thay đổi theo giao thức:**
  - Trial split (acc): RF > SVM > MLP > kNN > LDA.
  - Subject split cũ: LDA > MLP > RF > kNN.
  - **LOSO (acc): RF > LDA > MLP > SVM > kNN.**
  - CV F1 trên trial split, tức tiêu chí đã chọn model production, xếp SVM số 1. Trên LOSO, SVM chỉ đứng **4/5** cả về acc lẫn F1.
- **[Đo được]** Mọi khác biệt đều nằm trong nhiễu. Không cặp nào có p < 0.05; nhỏ nhất là RF vs kNN (p = 0.076, RF tốt hơn ở 13/20 người). RF − SVM = +0.027 acc (p = 0.12) ([loso_paired_tests.csv](../../artifacts/emg_pipeline/loso/loso_paired_tests.csv)).
- **[Đo được]** Khoảng cách giữa "cùng người" và "người mới" là **24–26 điểm** với kNN/RF/MLP/SVM, nhưng chỉ **9 điểm** với LDA. Mô hình càng linh hoạt càng học được đặc điểm riêng của từng người, và lợi thế đó mất đi khi gặp người lạ.
- **[Đo được]** LOSO khớp subject split cũ trong ±2.3 điểm (LDA −1.6, kNN 0.0, RF +2.3, MLP 0.0). Không có dấu hiệu rò rỉ hay lệch ánh xạ người.

**Đính chính:**
- README mục 5 viết "với người mới … LDA đơn giản tổng quát hóa tốt nhất". Trên LOSO, LDA đứng thứ 2 và không phân biệt được với RF/MLP (p ≥ 0.54). Nhận định cũ đến từ một lần chia 4 người.
- **Tự đính chính Bước 0:** tôi đã viết "Macro F1 thấp hơn acc khoảng 4 điểm ở mọi mô hình". Đúng ra là **2.2–4.2 điểm** (kNN 2.2, LDA 4.2).

![Điểm theo người](figures/fig_b_loso_per_subject.png)

**Người thấp nhất và mức tập trung lỗi** ([a01_summary.json](analysis/out/a01_summary.json), [heatmap](figures/fig_b2_subject_model_heatmap.png)):

| Mô hình | 3 người thấp nhất (acc) | % cửa sổ sai đến từ 3 người này (đều = 15%) | Mean bỏ 3 người |
|---|---|---|---|
| LDA | S18 0.467, S20 0.476, S19 0.505 | 22.2% | 0.682 |
| kNN | S19 0.447, S20 0.458, S11 0.463 | 21.9% | 0.658 |
| RF | S19 0.482, S18 0.482, S15 0.495 | 23.0% | 0.696 |
| MLP | S11 0.412, S19 0.436, S12 0.527 | 23.3% | 0.682 |
| SVM | S19 0.434, S11 0.465, S18 0.499 | 22.2% | 0.667 |

- **[Đo được]** Độ khó gắn với người, không gắn với mô hình:
  - Spearman giữa acc theo người của các cặp mô hình: trung bình 0.82 (0.76–0.91).
  - Phân rã người × mô hình: người 85.5%, mô hình 1.2%, phần dư 13.3%.
  - S19, S11, S18 dưới 0.5 ở ≥ 3/5 mô hình. Trung bình 5 mô hình của S19 là 0.461, còn S13 là 0.806.
- **[Đo được]** Lỗi **không** chỉ do vài người. Bỏ 3 người tệ nhất chỉ nâng mean thêm khoảng 3 điểm, và phần lỗi của họ (22–23%) chỉ hơi cao hơn mức chia đều (15%). Vấn đề là khác biệt giữa người **trải rộng**, không phải vài ngoại lai.
- **[Đo được] "Sụp lớp"** ([a06_summary.json](analysis/out/a06_summary.json)):
  - 9/20 người có ít nhất một lớp recall < 0.10 ở ≥ 3/5 mô hình.
  - Fist bị sụp ở S2, S4, S8, S9, S15 (gồm cả người có acc cao). Thumb sụp ở S11, S18, S19, S20. Finger sụp ở S19, Mid+ring ở S18.
  - Acc trung bình của nhóm có sụp lớp là 0.597, nhóm không có là 0.686.

![Confusion LOSO](figures/fig_e_loso_confusions.png)

**Ma trận nhầm lẫn cộng dồn và đối chiếu giả thuyết cũ** ([a01_confusion_pairs_mean_over_models.csv](analysis/out/a01_confusion_pairs_mean_over_models.csv)):

| Giả thuyết cũ | LOSO (tỉ lệ cửa sổ của lớp thật, min–max qua 5 mô hình) | Kết luận |
|---|---|---|
| Fist ↔ Middle+ring là lỗi chính | Fist→Mid+ring **0.36–0.50**; Mid+ring→Fist **0.30–0.38** | **Xác nhận, mạnh hơn dự kiến** (trial split chỉ ~12%) |
| Thumb flexion ↔ Finger extension | Thumb→Finger 0.13–0.17; Finger→Thumb 0.14–0.17 | **Xác nhận** |
| Rest recall thấp ở người mới (RF subject split cũ: 0.77) | Rest recall gộp **0.84–0.91**, cao nhất trong 5 lớp | **Bác bỏ ở mức tổng thể**, đúng **theo người**: S12 trung bình 0.18, S1 0.51, S11 0.66 |
| Fist → Finger extension 29% (RF subject split cũ) | 0.026–0.037 | **Bác bỏ**: đặc thù 4 người test cũ, không tổng quát |
| (chưa nêu) | **Thumb → Rest 0.13–0.20**, Rest → Thumb 0.08–0.13 | **Mới**: Thumb là lớp yếu thứ hai (recall 0.49–0.58), sau Fist (0.41–0.56) |

**`--diag-predict-agreement` và chênh lệch giữa Pi và PC:**
- **[Đo được]** Trong LOSO, SVM có `predict()` ≠ argmax `predict_proba` trung bình ở **2.07%** cửa sổ test (0.60–6.54% tùy người). Bốn mô hình còn lại có tỉ lệ 0.
- **[Đo được]** Trên tập test của trial split, với model đánh giá đã chạy trên Pi ([a04_summary.json](analysis/out/a04_summary.json)):
  - acc của `predict()` = **0.898388**, trùng tuyệt đối với kết quả trên Pi.
  - acc của argmax proba = **0.899409**, trùng với `train_report.json`.
  - 149/32,319 cửa sổ (0.46%) cho hai nhãn khác nhau.
  - Kết luận: chênh 0.1 điểm **không** do số học trên Pi, mà do quy tắc lấy nhãn. Platt scaling của SVC (CV nội bộ của `probability=True`) không bảo toàn argmax của `decision_function`.

**Bỏ phiếu (`strict` / `decided` / `coverage`):**
- **[Đo được] Con số 0.907 của SVM trong báo cáo cũ**: `decided` = 0.921 với `coverage` = 0.985. Vậy 0.907 **thấp hơn 1.4 điểm** so với độ chính xác trên các cửa sổ có quyết định, chênh này đến từ 1.5% cửa sổ chưa có quyết định. 0.907 vẫn là con số đúng nếu coi việc chưa quyết định là lỗi.
- **[Đo được]** Trên LOSO, `decided − strict` = 1.1–2.9 điểm và `coverage` = 0.959–0.984. Vote **không** làm tăng `strict` so với acc theo cửa sổ (LDA 0.648 so với 0.652). Lỗi ở người mới là lỗi **kéo dài cả trial** (sụp lớp), nên đa số 3 cửa sổ không sửa được.

**Các con số/nhận định cũ cần đính chính:**
1. README mục 5 viết production là **RF**. Thực tế `gesture_model.joblib` là **SVM** fit trên 161,514 cửa sổ ([a07_summary.json](analysis/out/a07_summary.json)). Bảng trial split trong README cũng thiếu SVM và vẫn đánh dấu RF "được chọn".
2. `log_subject_split.txt` / `train_report_subject_split.json` dùng schema cũ (`_deployed: rf`, không có SVM, không có `n_fit_windows`). Chỉ dùng làm tham chiếu thô.
3. Báo cáo `EMG_Pipeline_Results_Report.docx` ghi "Mov3 trial 100, **người 5**". Theo `trial_index.csv`, trial này thuộc **người 6**. Báo cáo cũ có lẽ đã dùng giả định 20 trial/người.
4. Cùng báo cáo đó ghi "đỉnh gần 60 Hz và **180 Hz** ở kênh 3". Đây là quan sát trên một trial. Trên toàn DS1 không có vạch 180 Hz (độ nổi ≤ 0.4 dB), nhưng có vạch **120 Hz** trong Rest (2.7–5.2 dB). Xem Bước 1.
5. **Tự đính chính Bước 0:** tôi đã viết "hệ số chung gần như không đổi giữa các fold (< 15%) nên điểm thấp không đến từ hệ số chung bị lệch". Lập luận này **sai**. Hệ số chung ổn định giữa các fold không nói gì về khoảng cách từ hệ số riêng của từng người tới nó, mà khoảng cách đó là ×0.37–×2.64 (xem 1.4). Điều còn đúng là: độ lệch này **không tương quan** với acc.
6. Bước 0 khẳng định "chạy 2 lần cùng seed ra kết quả giống hệt" là **[Đo được trong phiên]**, nhưng thư mục chạy lại đã bị xóa khi dọn file tạm. Muốn có artifact để truy vết thì cần chạy lại (khoảng 7 phút).

### 1.4. Sổ rủi ro và điểm chưa hợp lý còn tồn tại

| # | Vấn đề | Bằng chứng | Ảnh hưởng | Bước giải quyết | Bước 0 đã giải quyết? |
|---|---|---|---|---|---|
| R1 | Notch 50 Hz trên dữ liệu lưới 60 Hz | `config.py:25`. PSD: notch analog DS1 lõm −22…−25 dB ở 65–66 Hz; notch 50 cắt −6.1…−6.3 dB EMG thật ở 50 Hz; Rest còn vạch 60 Hz (ch2 13.5 dB, ch3 6.0 dB) và 120 Hz; công suất vạch tới 55% (S11 ch3) | Trung bình thấp, cục bộ cao (Rest của 5–7 người) | 1 | Không |
| R2 | Dải thông 20–450 Hz vượt 400 Hz của bộ lọc analog DS1 | DS1_Dataset_Report: analog 20–400 Hz. 400–450 Hz chiếm 2.9–4.1% công suất sau lọc | Thấp | 1 (biến thể 20–400) | Không |
| R3 | Hệ số chung cho người mới | Hệ số riêng / chung: ×0.37–×2.64; 15/20 người lệch > ×1.5, 8/20 lệch > ×2 ở ≥ 1 kênh. **Không** tương quan với acc (ρ = 0.09) | Chưa rõ, cần 0b | 0b, 2, 3 | Đã đo, chưa giải quyết |
| R4 | Ánh xạ kênh–cơ mâu thuẫn (kênh 1/3) | `config.py:20` chỉ ghi vị trí. DS1_Dataset_Report dòng 78–88: văn bản và Bảng 3 của bài báo đảo kênh 1/3 | Thấp cho phân loại; cao cho diễn giải và cho việc đặt điện cực MyoWare | 4 (diễn giải), M1 | Không |
| R5 | 75% vs 80% overlap; 87 vs 81 cửa sổ | 87 = (4500−200)/50+1; 81 sau khi bỏ 300 mẫu; 80% → bước 40 → 108 cửa sổ | Không ảnh hưởng (đã lý giải) | — | Đã giải thích, đóng |
| R6 | MLP `early_stopping` tách validation theo cửa sổ | `train.py:51` | Thấp (chỉ ảnh hưởng điểm dừng) | 5 | Ghi vào `loso_report.json` |
| R7 | CV nội bộ dùng mẫu con 10k, chỉ để chọn mô hình | `train.py:130–139`. Tiêu chí này chọn SVM, nhưng SVM đứng 4/5 trên LOSO | **Trung bình**: chọn model production sai tiêu chí | 5 (chọn bằng LOSO/GroupKFold theo người) | Có thước đo thay thế, chưa đổi `train.py` |
| R8 | Nhiễu chuyển động | 13/1994 trial có RMS cửa sổ lớn nhất > 5× trung vị; 1 trial > 10×. Rest trial 100 chỉ 2.48× (p95 của Rest 2.17×). Không tương quan với acc (ρ = −0.30, p = 0.20) | Thấp | 3 (lọc ngoại lai) | Đã đo |
| R9 | Chia 1 lần 4 người | SD theo người 0.10–0.12 → SE của mean 4 người khoảng 0.06 | Đã cao | — | **Có** (LOSO) |
| R10 | Chưa đo trên Pi: lọc, đặc trưng, `predict_proba`, độ trễ đầu-cuối | Benchmark Pi chỉ đo `predict()` trên vector ngẫu nhiên (7.54 ms, production SVM); accuracy trên Pi dùng đặc trưng đã tính trên PC | **Trung bình** | F + mọi bước (mục 8) | Không |
| R11 | `predict()` ≠ argmax proba với SVC | 0.46% (trial split), 2.07% (LOSO) | Thấp, nhưng gây nhầm khi so số liệu | Kit Pi (ngoài pipeline) | Đã đo |
| R12 | Model production khác chế độ với model đã đánh giá | Production SVM: 161,514 cửa sổ, 32,294 SV; model đánh giá: 15,000 cửa sổ, 4,882 SV (×6.6) | Trung bình: metric báo cáo không đại diện cho model chạy thật | 5, F | Không |
| R13 | Sụp lớp theo người | 9/20 người ([a06](analysis/out/a06_summary.json)) | **Cao** | 0b, 2, 4 | Đã đo |
| R14 | Nhãn đầu/cuối trial | Tỉ lệ RMS 5 cửa sổ đầu/cuối so với trung vị: median 0.94–1.14; chỉ 1–2 trial < 0.5 | Thấp với DS1 | 7 → QC MyoWare | Đã đo |
| R15 | Bước 0 chưa commit | `git status`: untracked | Thấp | Ngay | Không |

---

## Phần 2. Kế hoạch các bước còn lại

### 2.0. Nguyên tắc thực nghiệm

1. **Mỗi lần đổi một yếu tố**, cùng seed (42), cùng protocol LOSO (`evaluate_loso.py`), so với baseline chạy lại trong cùng commit. Mọi thay đổi pipeline đi qua cờ cấu hình có mặc định = hành vi hiện tại. Cách này giữ artifacts cũ tái tạo được.
2. **So sánh theo cặp, theo người.** Báo cáo Δmean, Δmedian, số người cải thiện, Wilcoxon signed-rank và Δ của người thấp nhất, không chỉ so mean.
3. **Endpoint chính:** acc theo người, lấy trung bình trên 3 mô hình sàng lọc (LDA, MLP, SVM, khoảng 1.1 phút/lần). RF (khoảng 5.7 phút) chỉ chạy để xác nhận cấu hình đã qua gate. **[Suy luận]** Lấy trung bình 3 mô hình làm giảm nhiễu so với 1 mô hình, nên ngưỡng dưới đây là bảo thủ.
4. **Chống overfit vào LOSO.**
   - **Vấn đề:** roadmap sẽ thử khoảng 100 cấu hình (tổng số lần sàng lọc ở bảng 2.3). Với α = 0.05, chỉ do ngẫu nhiên đã có thể có vài cấu hình "qua gate".
   - **Đề xuất (cần người dùng quyết định, xem cuối báo cáo):**
     - **(A)** Khóa 4 người làm *lockbox*, rút bằng seed và phân tầng theo tứ phân vị độ khó của Bước 0 (mỗi tứ phân vị 1 người). Phát triển bằng LOSO trên 16 người. Lockbox chỉ chạy 1 lần ở cuối.
     - **(B)** Tập kiểm tra ngoài thực sự là 3–4 người MyoWare giữ riêng.
   - **Đánh đổi [Đo được → tính]:** 16 người làm SE của Δmean tăng từ 0.0153 lên 0.0172, và hiệu nhỏ nhất phát hiện được (α = 0.05, power 80%) tăng từ 4.3 lên 4.8 điểm. Lockbox 4 người có SE của Δ khoảng 0.034, chỉ đủ để phát hiện **sụp đổ** (≥ 7–10 điểm), không đủ để xác nhận cải thiện nhỏ.
   - Cả 20 người đã "lộ" trong Bước 0, nhưng chưa có quyết định nào được tối ưu trên họ, nên mức nhiễm bẩn **[Suy luận]** là nhỏ.
5. **Gate định lượng, suy ra từ phương sai đo ở Bước 0** ([a01_summary.json](analysis/out/a01_summary.json) → `gates`, [a09_gate_power.json](analysis/out/a09_gate_power.json)):
   - **Nhiễu thuần**, đo bằng SVM stratified vs uniform (cùng mô hình, chỉ đổi mẫu con): SD hiệu theo người σ₀ = **0.030**, |Δ| lớn nhất = **0.063**, Δmean = 0.002 (p = 0.67).
   - **Độ dao động của một thay đổi thật**, đo bằng SD hiệu theo người giữa hai mô hình: σ_d = **0.069** (trung vị; 0.043–0.085). Suy ra SE(Δmean) = σ_d/√n = **0.0153** (n = 20) và **0.0172** (n = 16).

   | Gate | Điều kiện | Cách suy ra |
   |---|---|---|
   | **Cải tiến** | (i) Δmean acc ≥ **X = 0.03** (n = 20) / **0.035** (n = 16) **và** (ii) Wilcoxon hai phía p < 0.05 **và** (iii) số người cải thiện ≥ **Y = 13/20** (11/16) **và** (iv) không người nào giảm > **Z₁ = 0.06**, acc của người thấp nhất không giảm > **Z₂ = 0.03** **và** (v) Δmacro-F1 ≥ 0 | X ≈ 2·SE. Với hiệu thật đúng bằng X, P(một người cải thiện) = Φ(X/σ_d) = 0.67, nên kỳ vọng 13.4/20 người cải thiện. Y = 13 qua với xác suất 0.67. Nếu đòi ngưỡng sign test (15/20) thì chỉ qua với xác suất 0.30, quá khắt khe. Z₁ = 2σ₀ ≈ \|Δ\| lớn nhất của nhiễu thuần (0.063). Z₂ = σ₀ |
   | **Không kém hơn** (sửa lỗi đúng đắn, cấu hình theo nguồn) | Δmean ≥ **−0.015** (≈ −1 SE) và (iv) | Chấp nhận thay đổi đúng về kỹ thuật nếu không gây hại đo được |

   **Lưu ý:** power để phát hiện hiệu 3 điểm chỉ khoảng 50% (z-test cặp, n = 20). Gate được thiết kế để ít dương tính giả, chấp nhận bỏ sót hiệu nhỏ. Hiệu < 3 điểm chỉ nên tích lũy nếu chúng có cơ chế rõ ràng.
6. **Nhật ký thống nhất:** `emg_pipeline/reports/experiments.csv` (sẽ tạo ở 0b). Mỗi cấu hình một dòng, gồm: `exp_id, step, git_commit, config_diff, models, n_subjects, seed, acc_mean, acc_sd, acc_min, f1_mean, delta_vs_baseline, n_improved, wilcoxon_p, worst_subject_delta, gate, out_dir, runtime_s`.

### 2.1. Kế hoạch từng bước

**Thứ tự đề xuất (khác roadmap gốc):** 0b → 1 → 2 (rẽ nhánh theo G0) → **4 → 3** → 5 → 6 → 7 (tùy chọn) → lockbox. Lý do nằm trong từng bước và tổng hợp ở 2.4.

Cơ sở chi phí máy **[Đo được]**: một lần LOSO đầy đủ 5 mô hình mất **404.5 s ≈ 6.8 phút** (`--n-jobs 10`, 20 CPU logic). Phân bổ theo task-giây: RF khoảng 340 s, SVM 49 s, MLP 11 s, LDA 4 s, kNN 1.5 s. Một lần sàng lọc không có RF mất khoảng **65 s ≈ 1.1 phút** ([a01_timing.csv](analysis/out/a01_timing.csv)). Chi phí của bước = (số lần sàng lọc × 1.1 + số lần đầy đủ × 6.8) × hệ số tăng dữ liệu.

---

#### Bước 0b (mới). Chẩn đoán người điểm thấp và oracle calibration

1. **Hiện làm gì:** chưa có. Bước 0 chỉ có recall theo người, không lưu xác suất hay ma trận nhầm lẫn theo người.
2. **Điểm chưa hợp lý + bằng chứng:**
   - Phương sai do người chiếm 85.5% [Đo được].
   - 9/20 người sụp lớp [Đo được].
   - Lệch thang không tương quan với acc [Đo được].
   - Do đó **chưa biết** Bước 2 sẽ giúp hay không.
3. **Vì sao cần (cơ chế):**
   - Bước 2 dựa trên giả định "người mới sai vì thang biên độ lệch".
   - Nếu chỉ lệch thang (cùng một hệ số cho mọi cử chỉ trên mỗi kênh), mọi đặc trưng log-biên độ dịch cùng một lượng. Kiểu lỗi kỳ vọng là đẩy *mọi* lớp về phía "mạnh" hoặc "yếu", chứ không làm mất riêng một lớp như Thumb ở S11 trong khi Fist/Finger vẫn có recall 0.91/0.95 (LDA) [Suy luận].
   - Sụp lớp gợi ý **mẫu kích hoạt cơ khác** (vị trí điện cực, giải phẫu, cách làm cử chỉ) [Giả thuyết]. Few-shot không nhãn (chỉ đổi hệ số) sẽ không sửa được kiểu lỗi này; cần dữ liệu có nhãn (fine-tune).
   - *Oracle calibration* tách được hai cơ chế với chi phí 1 lần chạy LOSO: cho người test dùng hệ số riêng tính từ **toàn bộ** trial của chính họ, tức cận trên của mọi phương pháp hiệu chuẩn thang.
4. **Thiết kế:**
   - (a) Thêm `--calibration {global,oracle}` vào `evaluate_loso.py`, mặc định `global`, giữ nguyên đầu ra cũ.
   - (b) Thêm `--save-proba` để lưu `proba_<model>.npz` (cửa sổ × lớp, kèm trial id). Phục vụ ma trận nhầm lẫn theo người và Bước 6.
   - (c) Với S19, S11, S18, S20, S12: ma trận nhầm lẫn riêng, phân bố đặc trưng của lớp bị sụp so với train (chiếu LDA 2D), tỉ lệ RMS giữa kênh theo cử chỉ, và kiểm tra nhãn/ánh xạ (ví dụ Thumb của S11 bị dự đoán thành gì).
   - (d) Chốt cơ chế lockbox và tạo `experiments.csv`.
   - (e) Commit Bước 0.
5. **Gate G0:**
   - Oracle Δmean ≥ 0.03 → giữ Bước 2 theo hướng hiệu chuẩn thang (2a/2b).
   - Oracle Δmean < 0.03 → Bước 2 chỉ làm nhánh **2c (fine-tune có nhãn)**, và chuyển trọng tâm sang Bước 4.
   - Nếu (c) phát hiện lỗi dữ liệu (nhãn hoặc ánh xạ) → dừng lại để sửa dữ liệu trước.
6. **Chi phí:** 2 lần đầy đủ (oracle, và baseline trên 16 người nếu chọn lockbox) ≈ 13 phút máy; 2–4 ngày công.
7. **Rủi ro/đầu ra:** `diag_low_subjects.md`, `oracle_calibration/`, `experiments.csv`. Không phụ thuộc bước nào.
8. **Pi:** không ảnh hưởng.

#### Bước 1. Bộ lọc theo từng nguồn dữ liệu (DS1 60 Hz / MyoWare Việt Nam 50 Hz)

1. **Hiện làm gì:** một SOS duy nhất cho mọi nguồn. `config.NOTCH_HZ = 50.0`, `NOTCH_Q = 30`, `BANDPASS_HZ = (20, 450)` (`config.py:25–27`). `processing.SOS` được dựng một lần ở import (`processing.py:17`). Bundle lưu tham số trong `preprocessing_params()`.
2. **Điểm chưa hợp lý + bằng chứng** ([fig_d_psd_ds1.png](figures/fig_d_psd_ds1.png), [a03_summary.json](analysis/out/a03_summary.json)):
   - [Đo được] PSD thô trung bình có vùng lõm sâu **−22…−25 dB tại 65–66 Hz** ở cả 3 kênh. Đây là dấu vết notch analog của DS1 (DS1_Dataset_Report: notch analog 60 Hz; tâm thực tế lệch lên 65–66 Hz).
   - [Đo được] Notch 50 Hz số giảm **−6.1…−6.3 dB** tại 50 Hz, nơi chỉ có EMG thật, không có nhiễu.
   - [Đo được] Vạch nhiễu còn lại chỉ thấy trong **Rest**: 60 Hz nổi 13.5 dB (ch2) / 6.0 dB (ch3); 120 Hz nổi 5.2 / 4.2 / 2.7 dB; 180 Hz ≤ 0.4 dB. 19.4% trial có vạch 60 Hz > 6 dB ở ch2, 10.4% ở ch3.
   - [Đo được] Theo người, ở trial Rest, công suất trong 60 ± 2 và 120 ± 2 Hz chiếm: **S11 ch3 55%**, S14 ch2 51%, S13 ch2 39%, S10 ch3 24%, S19 ch3 19%, S12 ch2 16%. Mức nền khoảng 2%.
   - [Đo được] Tương quan giữa tỉ lệ này và Rest recall có hướng âm nhưng không có ý nghĩa (ρ = −0.27, p = 0.25).
3. **Vì sao cần sửa (cơ chế):**
   - [Suy luận] Trong Rest, EMG thật rất nhỏ nên vạch 60/120 Hz chiếm phần lớn công suất. Nó thổi phồng logMAV/logRMS/logWL (biên độ) và kéo MNF/MDF về khoảng 60 Hz, nên cửa sổ Rest trông giống co cơ yếu. Điều này khớp với lỗi Rest → Thumb (0.08–0.13) và Rest recall thấp của S11 (0.66) và S12 (0.18). Tuy vậy S13/S14 có nhiễu mạnh mà Rest recall vẫn cao, nên đây không thể là cơ chế duy nhất.
   - [Đo được + suy luận] Notch 50 Hz bỏ năng lượng EMG thật ở 50 Hz. Hiệu ứng lên đặc trưng chắc nhỏ (băng notch khoảng 50/Q ≈ 1.7 Hz), nhưng đây là thao tác sai về nguyên tắc.
   - **Lý do bắt buộc phải tách theo nguồn:** dữ liệu MyoWare thu ở Việt Nam có lưới 50 Hz. Một hằng số `NOTCH_HZ` dùng chung sẽ đúng với nguồn này và sai với nguồn kia.
4. **Thiết kế:**
   - **Code:** thêm `FILTER_PROFILES` vào `config.py`:
     - `"legacy"`: notch (50,), band (20, 450). Đây là mặc định, cho SOS giống hệt bản hiện tại.
     - `"ds1"`: notch theo biến thể thắng.
     - `"myoware_vn"`: notch (50, 100), band (20, 450). Sẽ được xác nhận lại bằng PSD ở M2.
   - Thêm `processing.design_filter(profile="legacy")`, giữ biến `SOS` cũ cho tương thích. `filter_emg(x, profile=None)`.
   - Bundle ghi thêm `FILTER_PROFILE` và danh sách notch. `predict.compatibility_issues` cảnh báo khi profile của dữ liệu khác profile của model.
   - `--filter-profile` cho `train.py` và `evaluate_loso.py`. Bỏ cache đặc trưng khi đổi profile.
   - **Biến thể trên DS1**, mỗi biến thể chỉ đổi một yếu tố so với V0:

     | ID | Cấu hình |
     |---|---|
     | V0 | legacy (notch 50, 20–450) |
     | V1 | không notch số |
     | V2 | notch 60 |
     | V3 | notch 60 + 120 |
     | V4 | V-tốt-nhất + band 20–400 |

     Biến thể 60 + 180 (theo mô tả gốc) chỉ thêm nếu PSD theo người cho thấy vạch 180 Hz. Hiện tại chỉ S15 ch3 có vạch 180 Hz, 2.9 dB.
   - **Kiểm chứng PSD:** chạy lại [a03_psd_qc.py](analysis/a03_psd_qc.py) với từng profile. Yêu cầu: vạch 60/120 Hz trong Rest ≤ 1 dB, tỉ lệ công suất vạch về khoảng 2% với mọi người, và không còn lõm tại 50 Hz.
   - **Transient [Suy luận, tính]:** hằng số thời gian của notch IIR ≈ Q/(π·f₀) = 30/(π·60) ≈ 0.16 s = 160 mẫu, nhỏ hơn 300 mẫu bị bỏ. Không cần đổi `TRANSIENT`.
5. **Gate G1:**
   - Gate **không kém hơn** + tiêu chí PSD. Đây là sửa lỗi đúng đắn, nên được chấp nhận ngay cả khi Δmean ≈ 0.
   - Nếu biến thể nào qua gate **cải tiến** thì ghi nhận thêm.
   - Báo cáo riêng Rest recall của S11, S12, S13, S14, S19.
   - **Dừng** nếu mọi biến thể đều kém hơn V0 quá 1 SE. Khi đó giữ legacy cho DS1, nhưng vẫn giữ cơ chế profile cho MyoWare.
6. **Chi phí:** 4 lần sàng lọc + 2 lần đầy đủ ≈ 18 phút máy; 2–4 ngày công (code profile + test tương thích chiếm phần lớn).
7. **Rủi ro/phụ thuộc/đầu ra:**
   - Phụ thuộc 0b (commit, nhật ký).
   - Rủi ro: model production cũ dùng legacy. Phải refit (bước F) và cập nhật `predict.py`.
   - Đầu ra: PSD trước/sau, bảng LOSO V0–V4.
   - M2 (thí điểm MyoWare) chờ profile `myoware_vn`.
8. **Pi:** mỗi notch thêm 1 biquad, chi phí không đáng kể. Bộ lọc là causal, nên chạy được theo luồng mẫu-mẫu. Hệ số SOS lấy từ bundle, không hard-code trên Pi.

#### Bước 2. Few-shot calibration (k = 0, 1, 2, 3 trial/cử chỉ)

1. **Hiện làm gì:** người không có trong `calibs` dùng `global_calib` = trung vị các hệ số P95-RMS (`train.fit_calibrations`, `train.features_for`; `predict.py:143–146`).
2. **Điểm chưa hợp lý + bằng chứng:**
   - [Đo được] Hệ số riêng / chung: ×0.37–×2.64; 8/20 người lệch > ×2 ở ít nhất một kênh ([fig_f_calibration_shift.png](figures/fig_f_calibration_shift.png)).
   - [Đo được] Mức lệch **không** tương quan với acc (ρ = 0.09) hay Rest recall (ρ = −0.01).
   - [Đo được] Rest recall thấp chỉ ở S12/S1/S11, không đồng loạt.
3. **Vì sao (cơ chế):**
   - Với log-đặc trưng, hệ số sai lệch r làm dịch logMAV/logRMS/logWL đúng −log r. Ngưỡng ZC/SSC (đơn vị đã hiệu chuẩn, `config.ZC_THRESHOLD`) cũng bị lệch theo.
   - [Suy luận] Việc không có tương quan có thể vì P95-RMS trộn hai yếu tố: *độ lợi điện cực* và *lực co của người*. Một người co mạnh có hệ số lớn nhưng không nhất thiết bị dịch đặc trưng theo hướng có hại.
   - [Giả thuyết] Khi có nhãn (k ≥ 1), fine-tune với vài trial của chính người dùng có thể sửa sụp lớp (cơ chế ở 0b). Chỉ đổi thang thì không sửa được.
4. **Thiết kế:**
   - **Tập chấm cố định:** với mỗi người test, rút trước một "pool" 3 trial/cử chỉ (15 trial) bằng seed. Pool không bao giờ được chấm điểm, nên tập chấm (khoảng 85 trial) giống hệt nhau với mọi k. Lặp R = 5 lần rút để ước lượng phương sai do việc chọn trial.
   - **2a (thang, không nhãn lớp):** hệ số riêng = P95-RMS trên k × 5 trial của pool. k = 0 là baseline.
   - **2b (z-score đặc trưng theo người):** chuẩn hóa mỗi người bằng mean/std đặc trưng trên các cửa sổ hiệu chuẩn. **Người train cũng chuẩn hóa bằng một tập con k trial/cử chỉ của chính họ** (đối xứng, tránh rò rỉ và lệch phân phối).
   - **2c (fine-tune có nhãn):** thêm cửa sổ của k × 5 trial vào tập fit với `sample_weight` w ∈ {1, 5, 20}.
     - LDA và kNN không nhận `sample_weight` → nhân bản cửa sổ.
     - MLP: cần kiểm tra phiên bản sklearn 1.8 có hỗ trợ không [chưa có dữ liệu].
     - Mọi thứ nằm trong fold; scaler fit lại.
   - **Theo G0:** nếu oracle < 0.03 thì bỏ 2a/2b, chỉ làm 2c.
   - **Đầu ra:** đường cong acc (mean ± SD theo người, min) theo k cho mỗi biến thể, và bảng theo người.
   - **Code:** module mới `emg_pipeline/fewshot.py` gọi lại các hàm fold của `evaluate_loso`; `evaluate_loso.py` chỉ thêm cờ.
5. **Gate G2:** gate cải tiến tại **k = 3** so với k = 0, và đường cong không giảm theo k. Chọn k nhỏ nhất đạt ≥ 80% mức cải thiện của k = 3. **Dừng** nếu k = 3 vẫn < X với mọi biến thể; khi đó sang Bước 4 và ghi nhận "hiệu chuẩn không giúp với DS1".
6. **Chi phí:** khoảng 50 lần sàng lọc (3 k × 5 lần rút × 2–3 biến thể, cộng lưới w) + 3 lần đầy đủ ≈ 74 phút máy; 4–7 ngày công.
7. **Rủi ro/phụ thuộc/đầu ra:**
   - Phụ thuộc 1 (profile lọc), 0b (G0).
   - Rủi ro: R = 5 có thể chưa đủ để ổn định với k = 1.
   - Đầu ra: `fewshot_curve.png`, `fewshot_per_subject.csv`.
   - **Nối với thu dữ liệu MyoWare:** k tối ưu quyết định **phiên hiệu chuẩn** đầu mỗi lần đeo (ví dụ k = 3 ⇒ 15 trial ≈ 15 × 4.5 s ≈ 1.1 phút tín hiệu). Phiên B (dán lại điện cực) dùng để đo xem có cần hiệu chuẩn lại sau mỗi lần đeo hay không.
8. **Pi:**
   - 2a/2b: chỉ cần tính P95 hoặc mean/std trên Pi, rẻ.
   - 2c: cần **huấn luyện lại** trên thiết bị hoặc trên PC. LDA/MLP fit lại trên Pi khả thi [Suy luận]. SVM với 30k+ cửa sổ thì không, nên phải fine-tune trên PC rồi gửi bundle.

#### Bước 4 (đưa lên trước Bước 3). Đặc trưng liên kênh

1. **Hiện làm gì:** `extract_features` tính 11 đặc trưng **độc lập cho từng kênh** → 33 chiều (`processing.py:68–88`). Không có quan hệ giữa các kênh.
2. **Điểm chưa hợp lý + bằng chứng:**
   - [Đo được] Lỗi lớn nhất là Fist → Mid+ring (0.36–0.50) và Mid+ring → Fist (0.30–0.38); tiếp theo là Thumb ↔ Finger (0.13–0.17).
   - [Đo được] Fist sụp ở 5 người, kể cả người có acc tổng cao (S2, S4).
3. **Vì sao (cơ chế):**
   - [Suy luận] Fist và Middle+ring flexion đều là gập ngón và cùng kích hoạt cơ gấp nông các ngón. Fist khác ở chỗ có thêm gập ngón cái (flexor pollicis longus) và đồng co nhiều hơn.
   - Thông tin phân biệt vì vậy nằm ở **tỉ lệ kích hoạt giữa các kênh**, không nằm ở biên độ tuyệt đối từng kênh. Biên độ tuyệt đối lại là thứ biến động mạnh nhất giữa người (×0.37–×2.64).
   - Hiệu logRMS giữa các kênh bất biến với độ lợi **chung** cho mọi kênh. Hệ số tương quan chéo bất biến với mọi độ lợi.
   - Không biết chắc kênh 1 hay kênh 3 là cơ gấp ngón cái (R4), nên đặc trưng phải **đối xứng mọi cặp** (1-2, 1-3, 2-3), không dựa vào giải phẫu giả định.
4. **Thiết kế:**
   - **Nhóm E mới (9 đặc trưng):**
     - logRMSᵢ − logRMSⱼ (3)
     - tỉ lệ năng lượng RMSᵢ²/ΣRMS² (3)
     - hệ số Pearson giữa các cặp kênh trong cửa sổ (3)
   - Tùy chọn: tương quan của đường bao. Tất cả tính từ chính cửa sổ, không có bước fit nên không có rò rỉ. Nếu sau này thêm chuẩn hóa theo thống kê dữ liệu thì phải fit trong fold.
   - **Code:** `config.FEATURE_SET = "base33"` (mặc định) / `"base33+xch"`; `extract_features(w, feature_set=None)`. `FEATURE_NAMES` sinh theo `feature_set`; bundle ghi `feature_set`.
   - **Ablation theo nhóm:** A biên độ (logMAV, logRMS, logWL), B đếm (ZC, SSC), C phổ (MNF, MDF), D AR1–4, E liên kênh. Chạy *bỏ-một-nhóm* (5 lần) và *chỉ-nhóm* (A, A+E, E) → 8–10 lần sàng lọc.
5. **Gate G4:**
   - Gate cải tiến cho base33+E so với base33.
   - Thêm tiêu chí chẩn đoán: tỉ lệ Fist → Mid+ring giảm (báo cáo, không bắt buộc).
   - **Dừng** nếu E không qua gate và ablation không chỉ ra nhóm nào gây hại. Ghi nhận "giới hạn nằm ở cảm biến/đặt điện cực".
6. **Chi phí:** 10 lần sàng lọc + 2 lần đầy đủ ≈ 24 phút máy; 3–6 ngày công.
7. **Rủi ro/phụ thuộc/đầu ra:**
   - Phụ thuộc 1 (bộ lọc ảnh hưởng đặc trưng phổ), 2 (nếu z-score được chọn thì áp dụng lên cả nhóm E).
   - Rủi ro: thêm chiều làm kNN kém đi [Suy luận].
   - Đầu ra: `ablation_features.csv`, hình Δ theo nhóm.
8. **Pi:** 9 đặc trưng dùng lại RMS đã tính, cộng 3 tích vô hướng 200 mẫu, rẻ hơn AR (giải hệ 4×4). Kích thước vector 33 → 42. Phải cập nhật `feature_names` trong bundle và kit Pi.

#### Bước 3. Augmentation và lọc ngoại lai

1. **Hiện làm gì:** không augmentation; mọi cửa sổ train đều được dùng (`train.features_for`).
2. **Điểm chưa hợp lý + bằng chứng:**
   - [Đo được] Lệch thang giữa người rất lớn (×0.37–×2.64), nhưng không tương quan với acc.
   - [Đo được] Ngoại lai biên độ hiếm: 13/1994 trial > 5× trung vị; không tương quan với acc (ρ = −0.30, p = 0.20).
3. **Vì sao (cơ chế) và vì sao xếp sau Bước 4:**
   - [Suy luận] Nhân biên độ ngẫu nhiên theo từng kênh lên tín hiệu train dạy mô hình bất biến với độ lợi điện cực. Cách này tác động cùng cơ chế với Bước 2a và với nhóm E (bất biến tỉ lệ).
   - Vì bằng chứng hiện tại không gắn lệch thang với lỗi, kỳ vọng cải thiện **thấp hơn** Bước 4 [Suy luận]. Nhiễu Gaussian mô phỏng sàn nhiễu của cảm biến khác, có ích hơn cho domain shift sang MyoWare [Giả thuyết].
   - Lọc ngoại lai: với ≤ 0.7% trial bị ảnh hưởng, kỳ vọng tác động lên mean **gần 0** [Suy luận].
4. **Thiết kế:**
   - **Chỉ trên tín hiệu train, trong fold, sau lọc + hiệu chuẩn, trước trích đặc trưng.** Test giữ nguyên.
   - **Biến thể:**
     - g ~ log-uniform[1/r, r], r ∈ {1.5, 2}. Khoảng này lấy từ phân bố hệ số đo được: 15/20 người > ×1.5, 8/20 > ×2.
     - Độc lập từng kênh vs chung 3 kênh.
     - M = 2 bản sao/trial.
     - Nhiễu Gaussian SNR {20, 30} dB.
     - Lọc cửa sổ có RMS > median + 5·MAD trong trial (chỉ ở train).
   - Cache đặc trưng train không dùng được nữa → chi phí × (1 + M).
   - **Code:** `emg_pipeline/augment.py`, cờ `--augment` trong `evaluate_loso.py`. Mặc định tắt.
5. **Gate G3:** gate cải tiến. **Dừng** nếu cả 4 biến thể chính (r = 1.5/2 × kênh độc lập/chung) đều không đạt X.
6. **Chi phí:** 10 lần sàng lọc × 3 (M = 2) + 2 lần đầy đủ × 3 ≈ 73 phút máy; 3–6 ngày công.
7. **Phụ thuộc/đầu ra:**
   - Phụ thuộc 1, 4 (augment áp dụng lên bộ đặc trưng đã khóa).
   - Rủi ro: augmentation và z-score (2b) có thể trùng tác dụng.
   - Đầu ra: `augmentation_results.csv`.
8. **Pi:** không ảnh hưởng suy luận (chỉ dùng khi train). Model lớn hơn nếu dữ liệu fit tăng (SVM nhiều SV hơn, xem R12).

#### Bước 5. Tinh chỉnh mô hình (chỉ vào khi 1–4 đã khóa)

1. **Hiện làm gì:** siêu tham số cố định (`train.py:45–53`). kNN/MLP/SVM dùng 15,000 cửa sổ (`config.MAX_FIT_SAMPLES`). Production chọn bằng CV F1 trên trial split. Production SVM fit trên toàn bộ 161,514 cửa sổ.
2. **Điểm chưa hợp lý + bằng chứng:**
   - [Đo được] Mô hình chỉ giải thích 1.2% phương sai, mọi cặp p ≥ 0.076.
   - [Đo được] Tiêu chí chọn hiện tại xếp SVM số 1, trong khi LOSO xếp SVM số 4.
   - [Đo được] Production SVM có 32,294 SV, gấp 6.6 lần model đã đánh giá.
3. **Vì sao (cơ chế):**
   - Tối ưu siêu tham số trên trial split chọn mô hình **ghi nhớ đặc điểm từng người** (trial − LOSO = 25–26 điểm với SVM/RF).
   - Chọn bằng GroupKFold **theo người** thưởng cho khả năng tổng quát hóa. Ví dụ: C nhỏ hơn hoặc gamma nhỏ hơn cho SVM, shrinkage cho LDA [Suy luận].
   - Kỳ vọng cải thiện **nhỏ** (≤ 2–3 điểm) [Suy luận, từ tỉ lệ phương sai 1.2%].
4. **Thiết kế:**
   - **Lưới có kiểm soát chi phí:**
     - SVM: C ∈ {1, 3, 10, 30} × gamma ∈ {0.3, 1, 3}·scale (12 cấu hình), n_fit ∈ {15k, 40k}.
     - LDA: solver lsqr + shrinkage auto.
     - Logistic Regression: C ∈ {0.1, 1, 10}.
     - MLP: (64, 32)/(128, 64) × alpha {1e-4, 1e-3, 1e-2}.
     - RF: min_samples_leaf {2, 5, 10} × max_features {sqrt, 0.5}.
     - Soft-vote top-3.
   - **Chọn:** *nested*. Mỗi fold LOSO ngoài, chọn siêu tham số bằng `GroupKFold(4)` **theo người** trên 19 (hoặc 15) người train. Tiêu chí là macro-F1 trung bình theo người.
   - Phương án rẻ hơn: chọn một lần bằng GroupKFold theo người trên tập dev, rồi đo bằng LOSO. Phương án này phải chịu thiên lệch, và lockbox là chỗ kiểm tra lại.
   - **Không** dùng trial split để chọn.
   - Kèm ràng buộc triển khai: số SV hoặc độ trễ trên Pi.
5. **Gate G5:** gate cải tiến **và** độ trễ suy luận + đặc trưng trên Pi ≤ 50 ms (bằng bước trượt). **Dừng** nếu không cấu hình nào đạt X: giữ mô hình đơn giản nhất ngang hàng (LDA hoặc RF).
6. **Chi phí [Suy luận, ngoại suy từ thời gian đo]:**
   - SVM 15k: khoảng 22 s/fit. Lưới 12 × 4 inner × 20 outer = 960 fit ≈ 5.9 h CPU ≈ 35 phút với 10 job.
   - n_fit = 40k: chi phí SVM tăng khoảng (40/15)²…³ lần.
   - Tổng 2–6 h máy + 2 lần đầy đủ (13 phút); 4–8 ngày công.
7. **Phụ thuộc/đầu ra:**
   - Phụ thuộc 1–4 đã khóa.
   - Đầu ra: `tuning_results.csv`, model card (siêu tham số, số SV, độ trễ).
   - Sửa tiêu chí chọn production trong `train.py` (cờ `--select-by loso`, mặc định giữ hành vi cũ).
8. **Pi:** quyết định trực tiếp độ trễ. [Đo được] Production SVM 32,294 SV có `predict()` 7.54 ms trên Pi; `predict_proba` và đặc trưng chưa đo. LDA/LR chỉ cần một tích ma trận nhỏ.

#### Bước 6. Hậu xử lý

1. **Hiện làm gì:** `recognizer.vote`: đa số 3 cửa sổ có p ≥ 0.6, giữ quyết định cũ khi không đủ (`recognizer.py:11–22`).
2. **Điểm chưa hợp lý + bằng chứng:**
   - [Đo được] Trên LOSO, `strict` ≤ acc theo cửa sổ (vote không giúp). `decided − strict` = 1.1–2.9 điểm; coverage 0.959–0.984.
   - [Đo được] Trên trial split, SVM: strict 0.907, decided 0.921, coverage 0.985.
3. **Vì sao (cơ chế):**
   - [Suy luận] Lỗi ở người mới là lỗi hệ thống kéo dài cả trial (sụp lớp). Vote ngắn chỉ sửa được lỗi rời rạc.
   - Lợi ích thực tế của hậu xử lý là **ổn định** (ít nhảy nhãn) và **từ chối có kiểm soát**, chứ không phải tăng acc với người mới.
   - So sánh phải theo **cặp (acc_decided, coverage)**: tăng ngưỡng luôn làm tăng decided, nhưng đổi lại coverage giảm.
4. **Thiết kế:**
   - Dùng `proba_*.npz` đã lưu ở 0b/F, không huấn luyện lại.
   - Biến thể: vote N ∈ {3, 5, 7}; min_proba ∈ {0.4 … 0.8}; EMA α ∈ {0.3, 0.5, 0.7}; hysteresis (vào 0.7 / ra 0.5).
   - Metric: `strict`, `decided`, `coverage`, độ trễ quyết định (số cửa sổ đến quyết định đúng đầu tiên, mỗi cửa sổ thêm 50 ms), số lần đổi nhãn trong mỗi trial.
   - Hàm mới trong `recognizer.py` (không sửa `vote`); cờ `POSTPROC` trong bundle.
5. **Gate G6:** acc_decided tăng ≥ X ở **coverage ≥ 0.95**, độ trễ thêm ≤ 150 ms, số lần đổi nhãn không tăng. **Dừng** nếu đường acc–coverage của mọi biến thể nằm dưới baseline.
6. **Chi phí:** 1 lần đầy đủ với `--save-proba` (7 phút) cộng quét vài giây; 2–3 ngày công.
7. **Phụ thuộc/đầu ra:** phụ thuộc 5 (xác suất của model cuối). Đầu ra: đường acc–coverage, bảng độ trễ.
8. **Pi:** EMA/hysteresis O(1) mỗi cửa sổ. Vote N = 7 thêm khoảng 100 ms trễ quyết định [Suy luận: cần 4 thay vì 2 cửa sổ đồng thuận, mỗi cửa sổ thêm 50 ms].

#### Bước 7. Kiểm tra nhãn trong trial (đề xuất hạ xuống tùy chọn và chuyển sang QC MyoWare)

1. **Hiện làm gì:** mọi cửa sổ trong trial mang nhãn của trial (`train.features_for`).
2. **Bằng chứng** ([a03_qc_by_class.csv](analysis/out/a03_qc_by_class.csv)):
   - [Đo được] Tỉ lệ RMS 5 cửa sổ đầu/cuối so với trung vị có median 0.94–1.14 ở mọi lớp. Chỉ 1 trial (đầu) và 2 trial (cuối) < 0.5.
   - Giả thuyết "đầu/cuối biên độ thấp bất thường" **không được hỗ trợ** cho DS1 (sau khi bỏ 300 mẫu).
3. **Vì sao vẫn giữ một phần:**
   - [Suy luận] Với dữ liệu MyoWare tự thu, thời điểm bắt đầu cử chỉ phụ thuộc người làm theo hiệu lệnh, nên nhiễu nhãn ở đầu trial có thể lớn.
   - Công cụ QC (a03) nên chạy trên dữ liệu mới ngay từ thí điểm M2.
4. **Thiết kế:** 1 biến thể trên DS1: bỏ n ∈ {2, 5} cửa sổ đầu/cuối **chỉ ở train**. QC tự động cho dữ liệu MyoWare.
5. **Gate G7:** gate cải tiến. Nếu không đạt thì đóng hướng này cho DS1.
6. **Chi phí:** 3 lần sàng lọc + 1 lần đầy đủ ≈ 10 phút; 1–3 ngày công.
7. **Đầu ra:** `label_qc.csv`. Nối vào M2/M3.
8. **Pi:** không ảnh hưởng.

### 2.2. Lưu ý xuyên suốt

- **Chống rò rỉ:**
  - Augmentation, lọc ngoại lai và chuẩn hóa chỉ fit hoặc áp dụng trên người train.
  - Mọi thống kê dùng cho chuẩn hóa người test chỉ lấy từ pool hiệu chuẩn (Bước 2), không lấy từ tập chấm.
  - Đặc trưng liên kênh tính trên từng cửa sổ.
- **Cache:** đổi bộ lọc hoặc đặc trưng thì cache trong `evaluate_loso.prepare` không còn đúng. Phải tính lại, mất khoảng 2.2 s cho đặc trưng cộng vài giây lọc, không đáng kể.
- **Đổi thứ tự so với roadmap gốc:**
  - (1) thêm 0b;
  - (2) Bước 2 có nhánh theo G0;
  - (3) 4 trước 3;
  - (4) 7 hạ xuống tùy chọn.

  Bước 5 vẫn đứng sau, và có thêm bằng chứng ủng hộ vị trí đó: mô hình chỉ chiếm 1.2% phương sai.

### 2.3. Timeline

**Giả định:**
- 1 người phụ trách, agent chạy code.
- Máy 20 CPU logic giống Bước 0 (LOSO đầy đủ 6.8 phút, sàng lọc 1.1 phút), nên thời gian máy **không** là nút thắt (< 2 h/bước, trừ Bước 5).
- Thời lượng chủ yếu là công người: viết code, test tương thích, đọc kết quả, viết báo cáo.
- 5 ngày/tuần.
- Track MyoWare chạy song song và dùng chung người phụ trách. Bản bi quan đã tính phần chồng chéo này.

![Gantt](figures/fig_c_gantt.png)

**Bảng timeline** (tính bởi [a05_timeline_gantt.py](analysis/a05_timeline_gantt.py) → [a05_timeline.csv](analysis/out/a05_timeline.csv)):

| Bước | Công việc | Phụ thuộc | Ngày (lạc quan/dự kiến/bi quan) | LOSO sàng lọc / đầy đủ | Máy | Gate / quyết định | Đầu ra | Kết thúc (tuần, dự kiến) |
|---|---|---|---|---|---|---|---|---|
| 0b | Chẩn đoán + oracle + hạ tầng | – | 2/3/4 | 0 / 2 | ≈ 13 min | **G0** (nhánh Bước 2), chốt lockbox | diag, oracle, experiments.csv | T1 |
| 1 | Profile lọc theo nguồn | 0b | 2/3/4 | 4 / 2 | ≈ 18 min | **G1** không kém hơn + PSD | profile, PSD, bảng | T2 |
| 2 | Few-shot k = 0..3 | 1 | 4/5/7 | 50 / 3 | ≈ 74 min | **G2** | đường cong k | T3 |
| 4 | Liên kênh + ablation | 2 | 3/4/6 | 10 / 2 | ≈ 24 min | **G4** | ablation | T4 |
| 3 | Augmentation + ngoại lai | 4 | 3/4/6 | 10 / 2 (×3) | ≈ 73 min | **G3** | bảng aug | T4 |
| 5 | Tinh chỉnh (nested GroupKFold) | 3 | 4/5/8 | lưới / 2 | 2–6 h + 13 min | **G5** + độ trễ Pi | grid, model card | T5 |
| 6 | Hậu xử lý | 5 | 2/2/3 | 0 / 1 | ≈ 7 min | **G6** | acc–coverage | T6 |
| 7 | Nhãn (tùy chọn) | 6 | 1/1.5/3 | 3 / 1 | ≈ 10 min | G7 | QC | T6 |
| F | Lockbox 1 lần + refit + báo cáo | 7 | 2/3/4 | 0 / 1 | ≈ 7 min | **Go/No-go triển khai** | báo cáo, bundle | T7 |

**Tổng cho track pipeline:**
- Lạc quan 23 ngày (4.6 tuần), dự kiến **30.5 ngày (6.1 tuần)**, bi quan 45 ngày (9.0 tuần).
- Nếu G0 thất bại và Bước 2 rút gọn thành chỉ 2c: 19 / 25.5 / 38 ngày.

**Giả định dẫn đến khoảng ước lượng:**
- Lạc quan: mọi gate cho kết quả rõ ngay lần đầu.
- Bi quan: mỗi bước có 1 vòng sửa code hoặc chạy lại, Bước 5 cần lưới thứ hai, và track MyoWare chiếm khoảng 30–50% thời gian người.

**Điểm quyết định và nhánh dự phòng:**

| Gate | Nếu thất bại |
|---|---|
| G0 | Bỏ 2a/2b, chỉ làm 2c; nếu 0b phát hiện lỗi dữ liệu thì sửa dữ liệu trước |
| G1 | Giữ legacy cho DS1, vẫn giữ cơ chế profile (bắt buộc cho MyoWare) |
| G2 | Ghi "hiệu chuẩn không giúp", sang 4; M3 vẫn thu một phiên hiệu chuẩn ngắn (k = 3) vì chi phí thu thấp |
| G4 | Ghi nhận giới hạn của cảm biến/đặt điện cực. Hướng thay thế (ngoài phạm vi): giảm bộ cử chỉ, gộp Fist/Mid+ring, hoặc thêm kênh trên MyoWare |
| G5 | Giữ mô hình đơn giản nhất ngang hàng (LDA hoặc RF), ưu tiên độ trễ |
| F (lockbox) | Lockbox kém hơn baseline > Z₁ → dừng triển khai, xem lại các thay đổi đã tích lũy (rollback từng bước bằng cờ cấu hình) |

**Track song song: thu dữ liệu MyoWare** (mức tổng quan):

| Mốc | Nội dung | Phụ thuộc pipeline | Ngày (l/d/b) | Kết thúc (tuần, dự kiến) |
|---|---|---|---|---|
| M1 | Bench test 3 MyoWare 2.0 + Uno; firmware gói 12 byte (header, seq, 3 kênh, trạng thái, checksum); kiểm tra mất gói bằng `seq`; quy đổi ADC→V; xác định ánh xạ kênh–cơ để đặt điện cực (R4) | Không | 5/7/10 | T2 |
| M2 | Thí điểm 1–2 người; PSD xác nhận 50 Hz và hài; QC nhãn (Bước 7) | **Bước 1** (profile `myoware_vn`) | 3/5/7 | T3 |
| M3 | Thu chính thức: phiên A 100 trial, phiên B 50 trial sau dán lại điện cực; 3–4 người giữ riêng; phiên hiệu chuẩn k trial/cử chỉ | **Bước 2** (giá trị k, giao thức hiệu chuẩn) | 10/15/20 | T6 |
| M4 | Đánh giá domain shift DS1 → MyoWare (zero-shot, few-shot, train trên MyoWare) | **F** (pipeline khóa) + M3 | 3/5/8 | T8 (dự kiến 7.1 tuần; bi quan 10.6) |

Rủi ro kỹ thuật của track MyoWare:
- **[Suy luận, tính]** 12 byte × 1000 gói/s = 12,000 B/s ≈ 120,000 bit/s với khung 10 bit/byte. **Vượt 115200 baud.** Cần baud ≥ 250,000 (Uno 16 MHz chia đúng 250000/500000/1M) hoặc giảm kích thước gói.
- **[Suy luận]** MyoWare 2.0 có ngõ ra RAW và ENV. Pipeline này tính ZC/SSC/MNF/MDF/AR trên **sEMG thô**, nên phải dùng ngõ ra **RAW**. Với ENV, các đặc trưng phổ và đếm mất ý nghĩa.
- **[Suy luận]** ADC 10 bit của Uno với thang 5 V có độ phân giải khoảng 4.9 mV. Cần kiểm tra ở M1 xem Rest có còn nằm trên mức lượng tử hay không. Trong DS1, Rest có RMS cỡ 0.02–0.04 V (theo báo cáo cũ), nhưng biên độ MyoWare ở chân RAW chưa có dữ liệu.

**Cột mốc báo cáo hằng tuần (theo lịch dự kiến):**

| Tuần | Nội dung báo cáo |
|---|---|
| T1 | Kết quả 0b (oracle Δ, chẩn đoán S19/S11/S18/S20/S12), quyết định G0 + lockbox; bench test M1 bước đầu |
| T2 | Bước 1: PSD trước/sau, bảng V0–V4, G1; firmware M1 hoàn tất, baud đã kiểm |
| T3 | Bước 2: đường cong k; thí điểm M2 (PSD 50 Hz, QC nhãn) |
| T4 | G2; Bước 4 ablation, G4; bắt đầu M3 |
| T5 | Bước 3 (G3); bắt đầu Bước 5 |
| T6 | G5 + độ trễ Pi đo thật; Bước 6/7; tiến độ M3 |
| T7 | Lockbox, refit production, báo cáo cuối, Go/No-go; M4 bắt đầu |
| T8 | M4 domain shift (dự kiến); bi quan kéo dài tới T10–T11 |

### 2.4. Ma trận đối chiếu

| Điểm chưa hợp lý | Bằng chứng | Bước xử lý | Kỳ vọng cải thiện | Rủi ro |
|---|---|---|---|---|
| R1 Notch 50 Hz trên dữ liệu 60 Hz; nhiễu 60/120 Hz trong Rest | PSD a03 | 1 | Mean ≈ 0 đến nhỏ [Giả thuyết]; cục bộ Rest của S11/S12 | Phải refit production |
| R2 Band 20–450 so với analog 20–400 | 2.9–4.1% công suất | 1 (V4) | ≈ 0 [Suy luận] | — |
| R3 Lệch thang người mới | ×0.37–×2.64, ρ = 0.09 | 0b → 2 → 3 | Chưa định lượng được; oracle sẽ cho cận trên | Có thể không giúp |
| R4 Ánh xạ kênh–cơ mâu thuẫn | DS1_Dataset_Report dòng 78–88 | 4 (đặc trưng đối xứng), M1 | Không ảnh hưởng phân loại | Diễn giải sai sinh lý |
| R5 75/80% overlap, 87/81 | Đã lý giải | — (đóng) | — | — |
| R6 MLP early_stopping theo cửa sổ | `train.py:51` | 5 (validation theo người/trial) | Nhỏ [Suy luận] | — |
| R7 Chọn mô hình bằng CV trên trial split | SVM #1 CV vs #4 LOSO | 5 | Chọn đúng; acc ≤ 2–3 điểm | — |
| R8 Nhiễu chuyển động | 13/1994 trial > 5× | 3 (MAD) | ≈ 0 [Suy luận] | — |
| R9 Chia 1 lần 4 người | — | **Đã xong (Bước 0)** | — | — |
| R10 Chưa đo trên Pi | Pi_deployment_result.txt | 5 (G5), F | — | Độ trễ thực tế vượt 50 ms |
| R11 `predict()` ≠ argmax | 0.46% / 2.07% | Ngoài phạm vi pipeline: sửa `evaluate_model.py` của kit Pi dùng argmax proba | Khớp số liệu Pi/PC | — |
| R12 Model production ≠ model đã đánh giá (32,294 so với 4,882 SV) | a07 | 5, F (đo LOSO với đúng n_fit sẽ triển khai) | Báo cáo đúng mô hình chạy thật | Độ trễ Pi |
| R13 Sụp lớp theo người | a06: 9/20 | 0b, 2c, 4 | Lớn nhất nếu thành công [Giả thuyết] | Có thể là giới hạn cảm biến |
| R14 Nhãn đầu/cuối trial | a03 edge ratio | 7 → QC MyoWare | ≈ 0 trên DS1 | — |
| R15 Bước 0 chưa commit | git status | 0b | — | Mất truy vết |
| Baud UART, ENV vs RAW, độ phân giải ADC (MyoWare) | Tính toán ở 2.3 | M1 | — | Dữ liệu mới không dùng được |

---

## Phụ lục: tái tạo số liệu

Chạy từ thư mục gốc repo. Mọi script chỉ đọc; đầu ra nằm trong `emg_pipeline/reports/analysis/out/` và `emg_pipeline/reports/figures/`.

```powershell
python -m emg_pipeline.reports.analysis.a00_docx_text              # trích text docx cũ (nguồn đối chiếu)
python -m emg_pipeline.reports.analysis.a01_loso_stats             # trước/sau, người, confusion, gate, timing, hình a/b/b2/e
python -m emg_pipeline.reports.analysis.a02_calibration_shift      # lệch thang, hình f
python -m emg_pipeline.reports.analysis.a03_psd_qc                 # PSD + QC trial (khoảng 1 phút), hình d
python -m emg_pipeline.reports.analysis.a04_pi_predict_agreement   # predict vs argmax, vote trên trial split (suy luận, khoảng 20 s)
python -m emg_pipeline.reports.analysis.a05_timeline_gantt         # timeline + hình c
python -m emg_pipeline.reports.analysis.a06_class_collapse         # sụp lớp
python -m emg_pipeline.reports.analysis.a07_model_size             # số SV production vs eval
python emg_pipeline/reports/analysis/a09_gate_power.py             # power của gate
```

`a08_*` là đầu ra của `git status/diff`, kiểm tra hash so với snapshot trước Bước 0, và `unittest`. Các file này được ghi bằng lệnh shell (xem [a08_git_state.txt](analysis/out/a08_git_state.txt)).

Bản Word gộp (báo cáo + hình bổ sung + bảng truy vết + danh mục phân tích): `STATUS_AND_ROADMAP.docx`. Tạo lại bằng `python -m emg_pipeline.reports.build_docx` (cần `pip install pypandoc_binary python-docx`, chỉ dùng để dựng tài liệu).
