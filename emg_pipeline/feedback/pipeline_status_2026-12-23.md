# Rà soát trạng thái `emg_pipeline` (dữ liệu → train → inference)

Ngày rà soát: 2026-12-23 · Commit: `f90b8fe` · Chỉ đọc, không sửa code.

**Phạm vi.** Đã đọc mọi file `.py` và `README.md` ở cấp gốc `emg_pipeline/`. Không đọc thư mục con
(`reports/`). Ngoài ra đã đọc các file liên quan: `tests/*.py`, `requirements.txt`, `.gitignore`,
`1_collect_data.py`, `DS1_Research_Kit_v1.1/{features.py, pi_run.py, standalone/*.py}` và
`artifacts/emg_pipeline/*` (log, report, kết quả Pi).

**Đã chạy để kiểm chứng (không ghi vào repo):**
- `python -m unittest discover -s tests` → **26 test, OK** (25 s, Python 3.11.9 trong `.venv`).
- Nạp `gesture_model.joblib`, `train_report.json`, `dataset_raw.npz`, `trial_index.csv` bằng một script
  chỉ đọc, rồi đối chiếu với nhau và với README.

Đường dẫn `file:dòng` tính từ thư mục gốc của repo.

---

## 1. Luồng thực tế (theo code, không theo README)

```
P1..P20.tdms + Mov1..5.mat
   └─ tdms_extract.build_index ─────────► csv_data/tdms/trial_index.csv (2000 dòng: mov, trial, subject, group)
Mov1..5.mat + trial_index.csv
   └─ dataset.load_dataset ─────────────► X (1994, 3, 4500), y, subject   [cache dataset_raw.npz; bỏ 6 trial trùng]
   └─ processing.filter_emg ────────────► (1994, 3, 4200)                 [notch 50 Hz + BP 20–450 Hz, nhân quả]
   └─ train.fit_calibrations ───────────► scale P95-RMS theo từng người + scale toàn cục (trung vị)
   └─ sliding_windows + extract_features► (n_win, 33)                      [200 ms / 50 ms, 11 đặc trưng × 3 kênh]
   └─ train.evaluate (split trial) ─────► metric held-out → train_report.json (ghi TRƯỚC)
   └─ train.fit_production ─────────────► gesture_model.joblib = **SVM** fit trên 1994 trial / 161 514 cửa sổ
   └─ evaluate_loso ────────────────────► artifacts/emg_pipeline/loso/*  (chỉ đo, không ghi đè model)
bản ghi (3, T) @1 kHz (.mat / CSV)
   └─ predict.load_input → recognizer.recognize (predict_proba → vote 3 cửa sổ, ngưỡng 0,6) → 1 cử chỉ
Pi 4: chỉ chạy model.predict trên đặc trưng đã tính sẵn trên PC (X_test.csv)
MyoWare (1_collect_data.py): ghi 1 kênh số nguyên qua serial → KHÔNG nối vào pipeline
```

---

## 2. Bảng trạng thái từng giai đoạn

| # | Giai đoạn | Trạng thái | Bằng chứng (file:dòng) | Ghi chú |
|---|---|---|---|---|
| 0 | Ghép Mov ↔ TDMS, tạo `trial_index.csv` | **Xong** | `emg_pipeline/tdms_extract.py:44-76`, `:109-119`; file có 2000 dòng, số trial mỗi người 98–101 | Khớp README:97-98. File này bị gitignore (`.gitignore:3` `csv_data`), clone mới phải chạy lại bước 0 |
| 0b | Xuất TDMS → CSV (tùy chọn) | **Xong** | `emg_pipeline/tdms_extract.py:79-97`; mới chỉ có `csv_data/tdms/P3.csv` | Trial trùng nhãn được xuất không nhãn (`:81`) |
| 1 | Nạp dataset, mã người, bỏ 6 trial trùng nhãn | **Xong** | `emg_pipeline/dataset.py:24-30`, `:39-50` | Đã kiểm tra: subject trong cache khớp `trial_index.csv` (0 lệch). Rủi ro: cache không tự kiểm tra lại subject (`:41-45`). File `.mat` bị gitignore (`.gitignore:1`) |
| 2 | Lọc (DC, notch 50 Hz, BP 20–450 Hz, bỏ 300 mẫu) | **Xong** | `emg_pipeline/processing.py:9-24`; test `tests/test_plot_signals.py:45` | Hàm không giữ trạng thái giữa các lần gọi (xem #11) |
| 3a | Hiệu chuẩn biên độ cho 20 người trong dataset | **Xong** | `emg_pipeline/processing.py:39-55`, `emg_pipeline/train.py:86-92` | Bundle có 20 scale + scale toàn cục |
| 3b | Hiệu chuẩn cho **người mới** | **Chưa có** | `emg_pipeline/predict.py:143-146` chỉ chọn scale có sẵn trong bundle hoặc scale toàn cục | README:412-413 khuyên thu đoạn hiệu chuẩn, nhưng không có code tính scale từ bản ghi mới |
| 4 | Cửa sổ 200 ms / bước 50 ms | **Xong** | `emg_pipeline/processing.py:27-31`, `emg_pipeline/config.py:35-36` | |
| 5 | 33 đặc trưng (logMAV, logRMS, logWL, ZC, SSC, MNF, MDF, AR1-4) | **Xong** | `emg_pipeline/processing.py:58-88`, `emg_pipeline/config.py:42-45` | |
| 6a | Đánh giá chia theo trial (cùng người) | **Xong** | `emg_pipeline/train.py:116-183`; `train_report.json` → `evaluation` | Số liệu LDA/KNN/RF/MLP khớp README:334-337. Report có thêm **SVM** (CV F1 0,876; test acc 0,899), README thì không có |
| 6b | Chọn mô hình | **Xong, nhưng sát nút** | `emg_pipeline/train.py:256-257` | SVM thắng RF chỉ 0,001 CV F1 (std ≈ 0,018). Tiêu chí là CV cùng người, trong khi LOSO (người mới) xếp SVM sau RF và LDA |
| 6c | Model production (fit lại trên toàn bộ trial hợp lệ) | **Xong, chưa tái lập được** | `emg_pipeline/train.py:186-220`, `:358-397`; bundle: `model_name='svm'`, 1994 trial / 161 514 cửa sổ, scope `all_valid_trials` | Lệnh mặc định không có SVM (`emg_pipeline/train.py:226`), nên `python -m emg_pipeline.train` sẽ ra RF và ghi đè model đang dùng. Report không lưu argv (`:275-304`). `log_trial_split.txt` là log cũ, chọn RF |
| 6d | Đánh giá chia theo người (4 người giữ lại) | **Dở dang (lỗi thời)** | `artifacts/emg_pipeline/train_report_subject_split.json` theo định dạng phẳng cũ (khóa `lda`, `_deployed`, …), đúng như README:308 tự thừa nhận | Đã có LOSO thay thế; README §5 vẫn trích bảng này |
| 6e | LOSO (20 fold × 5 mô hình) | **Xong** | `emg_pipeline/evaluate_loso.py:116-227`, `:435-570`; `loso/loso_summary.csv` | Khớp README:365-369 (RF 0,664, LDA 0,652, MLP 0,648, SVM 0,637, KNN 0,628). Có kiểm tra rò rỉ bằng assert (`:134-138`, `:170`, `:475-480`) |
| 7a | Inference offline cho 1 bản ghi (`predict`) | **Xong** | `emg_pipeline/predict.py:121-180`, `emg_pipeline/recognizer.py:11-31`; test `tests/test_emg_production.py:189-219` | Khi nạp bundle: `InconsistentVersionWarning` (bundle sklearn 1.8.0, máy cài 1.9.1). `requirements.txt` không ghim phiên bản |
| 7b | Inference **thời gian thực / streaming** | **Chưa có** | `emg_pipeline/recognizer.py:25-31` xử lý cả bản ghi một lần; `emg_pipeline/processing.py:22-24` trừ DC bằng 300 mẫu đầu và `sosfilt` khởi động từ trạng thái 0 ở mỗi lần gọi | README:36 nói kết quả offline giống chạy luồng, nhưng chưa có code luồng (bộ đệm vòng, giữ trạng thái lọc, quyết định mỗi 50 ms) |
| 7c | Triển khai Raspberry Pi | **Dở dang** | `DS1_Research_Kit_v1.1/standalone/csv_export.py:80-81` tính đặc trưng **trên PC**; `standalone/evaluate_model.py:21-31` và `benchmark.py:29` chỉ gọi `model.predict` trên CSV; `artifacts/emg_pipeline/Pi_deployment_result.txt` | Trên Pi: SVM median 7,5 ms/lần `predict`, RSS 146 MiB; model eval-only acc 0,898 trên 32 319 cửa sổ test. Chưa chạy trên Pi: lọc, đặc trưng, `predict_proba`, bỏ phiếu (là đường mà `recognizer.py:27` thực sự dùng) |
| 8 | Thu tín hiệu MyoWare → pipeline | **Chưa có** | `1_collect_data.py:111`, `:199-208` ghi `timestamp,sample_index,raw_emg` (1 kênh, số nguyên ADC); pipeline cần 3 kênh, cột `channel_1..3`, đơn vị như dataset (`emg_pipeline/config.py:16-17`, `emg_pipeline/predict.py:23`); bản ghi duy nhất `recordings/session_20260915_104324/trial_20260915_104325.csv` chỉ có dòng tiêu đề | Pipeline chưa từng chạy trên dữ liệu từ phần cứng của dự án |
| 9 | Trực quan hóa (`plot_signals`) | **Xong** | `emg_pipeline/plot_signals.py:72-84` (kiểm tra bằng assert rằng các tầng lọc cho cùng kết quả với `filter_emg`), `:475-500` | README mô tả sai, xem mục 3 |
| 10 | Kiểm thử tự động | **Xong (chỉ dữ liệu tổng hợp)** | `tests/test_emg_production.py`, `tests/test_evaluate_loso.py`, `tests/test_plot_signals.py`; 26/26 OK | Không có test hồi quy trên dữ liệu thật (vd. so metric với `train_report.json`) |
| 11 | Tái lập môi trường / dữ liệu | **Dở dang** | `requirements.txt` (`scikit-learn>=1.0`, không ghim); `.gitignore:1,3,4` bỏ `.mat`, `csv_data` (gồm `trial_index.csv`), `*.joblib` | Clone mới không có `.mat`, nên bước 0 và bước 1 đều không chạy được |

**Hỏng:** không có giai đoạn code nào hỏng (test pass; số liệu report khớp code). Phần hỏng là **tài liệu**:
README mô tả sai model production (mục 3).

---

## 3. Chỗ README không khớp code/artifact

| README | Thực tế | Bằng chứng |
|---|---|---|
| Model production là **RF** (README:336, :378-379; ví dụ output README:171 in `Model: RF (production…)`) | **SVM** (`Pipeline(StandardScaler, SVC(C=10, probability=True))`) | `gesture_model.joblib` → `model_name='svm'`; `train_report.json` → `evaluation.selected_model='svm'`, `production.model_name='svm'`; Pi cũng nạp SVM (`Pi_deployment_result.txt`) |
| Bảng kết quả trial split chỉ có 4 mô hình (README:332-337) | Report có 5 mô hình, SVM có CV F1 cao nhất | `train_report.json` → `evaluation.models.svm` |
| `ms/window` RF 6,1 (README:336) | Report hiện tại: RF 9,76; SVM 0,46 | `train_report.json` |
| `plot_signals` chỉ đọc `Mov1.mat`, xuất 5 PNG (README:218-220, :235-241) | Có `--mov 1..5`, xuất 6 hình (thêm `06_raw_filtered_waveforms`), có `--format png/pdf/svg` và `--zoom-*` | `emg_pipeline/plot_signals.py:478-490`, `:240`; `tests/test_plot_signals.py:50` |
| Cây thư mục (README:387-403) | Thiếu `evaluate_loso.py` và `tests/test_evaluate_loso.py` | `ls emg_pipeline`, `ls tests` |
| Có thư mục `pipeline/` và `envelope_pipeline/` (README:405-406) | Không tồn tại | `ls` ở thư mục gốc |
| `predict` báo khi trial đã dùng để fit (README:156) | Chỉ báo với `--mov`; với `--csv csv_data/MovK.csv --trial N` thì không báo | `emg_pipeline/predict.py:147` |

---

## 4. Rủi ro kỹ thuật khác (nhỏ hơn)

- **Dùng tham số từ config chứ không từ bundle khi inference:** `recognizer.vote` lấy `VOTE_N`/`MIN_PROBA` từ
  `config` (`emg_pipeline/recognizer.py:11`); `predict` chỉ cảnh báo nếu lệch (`emg_pipeline/predict.py:137-140`)
  rồi vẫn chạy với config hiện tại.
- **Cache dataset có thể cũ:** nếu `dataset_raw.npz` được tạo trước `trial_index.csv`, subject sẽ theo giả định
  “20 trial/người” cho tới khi chạy `--rebuild` (`emg_pipeline/dataset.py:41-45`, `:53-57`). Hiện tại không lệch.
- **Bản ghi quá ngắn** (< 500 mẫu) sẽ ném `ValueError` thay vì in thông báo rõ ràng
  (`emg_pipeline/processing.py:29-30`, không bắt lỗi ở `emg_pipeline/predict.py:160`).
- **Lệch miền phần cứng:** DS1 lưu số thực, còn MyoWare qua `1_collect_data.py` cho số nguyên ADC 1 kênh. Ngưỡng
  ZC/SSC (`emg_pipeline/config.py:39-40`) chỉ có nghĩa sau khi hiệu chuẩn. Nếu không có scale cho người/thiết bị mới
  (#3b) thì đặc trưng sẽ lệch.
- **Đo trên Pi không đúng đường inference:** Pi đo `predict`, còn pipeline dùng `predict_proba`. Với SVC,
  `predict_proba` dùng Platt scaling nên chi phí và kết quả argmax có thể khác `predict`.

---

## 5. Năm việc nên làm tiếp (theo thứ tự ưu tiên)

1. **Chốt model production và làm cho nó tái lập được.** Quyết định SVM hay RF dựa trên tiêu chí của kịch bản
   triển khai thật (người mới → LOSO; RF 0,664 so với SVM 0,637, nhưng khác biệt không có ý nghĩa thống kê) và
   độ trễ đo trên Pi. Sau đó: lưu argv và phiên bản thư viện vào `train_report.json`, ghim `scikit-learn` theo
   phiên bản đã train (1.8.0) trong `requirements.txt`, chạy lại để tạo log mới, rồi sửa README §5, ví dụ output
   và §3.2/§6. Việc này rẻ và loại bỏ mâu thuẫn trước khi viết báo cáo hoặc bảo vệ.
2. **Nối phần cứng MyoWare vào pipeline.** Sửa `1_collect_data.py` để ghi 3 kênh ở 1 kHz với cột
   `channel_1..3` (và ghi lại tần số lấy mẫu thực tế). Thu vài phiên có nhãn, rồi chạy
   `python -m emg_pipeline.predict --csv …` để thấy sớm mức lệch miền giữa DS1 và cảm biến của dự án.
3. **Thêm hiệu chuẩn cho người mới.** Viết lệnh tính `Calibration.fit` từ một đoạn ghi ngắn (nghỉ + co tối đa
   từng cử chỉ), lưu scale theo người dùng, và cho `predict` nhận file scale đó. Định lượng lợi ích bằng
   `evaluate_loso --calibration oracle` so với `global`.
4. **Viết bộ nhận dạng streaming.** Dùng bộ đệm vòng 200 mẫu, giữ trạng thái `sosfilt` (`zi`) giữa các khối,
   thay cách trừ DC theo 300 mẫu đầu, ra quyết định mỗi 50 ms qua `vote`. Thêm test khẳng định kết quả streaming
   bằng kết quả `recognize` batch trên các trial của dataset.
5. **Đo end-to-end trên Raspberry Pi.** Chạy bộ streaming ở bước 4 trên Pi từ tín hiệu thô (lọc + đặc trưng +
   `predict_proba` + bỏ phiếu), dùng đúng phiên bản thư viện đã ghim. Đo p50/p95 cho mỗi bước 50 ms, RAM và nhiệt
   độ; xác nhận dự đoán trên Pi khớp 100 % với PC.
