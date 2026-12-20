# emg_pipeline – Nhận dạng 5 cử chỉ tay từ sEMG thô 3 kênh

Pipeline huấn luyện và nhận dạng cử chỉ trực tiếp trên dataset Kaggle **DS1_EMG_SIGNALS_AVERAGE**
(20 người, 3 kênh, 1000 Hz, 5 cử chỉ). Không dùng mô phỏng phần cứng; tín hiệu được xử lý ở dạng EMG thô.

Đầu vào: một bản ghi 3 kênh EMG thô 1 kHz (từ file `.mat`, CSV của dataset, hoặc CSV bất kỳ có cột
`channel_1, channel_2, channel_3`). Đầu ra: dòng thời gian quyết định theo từng cửa sổ 200 ms và
**một cử chỉ cuối cùng** cho cả bản ghi.

| Nhãn | Cử chỉ | File gốc |
|---|---|---|
| 0 | Fist (nắm tay) | `Mov1` |
| 1 | Thumb flexion (gập ngón cái) | `Mov2` |
| 2 | Rest (nghỉ) | `Mov3` |
| 3 | Finger extension (duỗi 5 ngón) | `Mov4` |
| 4 | Middle+ring flexion (gập ngón giữa và áp út) | `Mov5` |

---

## 1. Kiến trúc model

```mermaid
flowchart LR
    A["EMG thô<br/>3 x T @ 1 kHz"] --> B["Lọc nhân quả<br/>notch 50 Hz +<br/>Butterworth 20-450 Hz<br/>bỏ 300 mẫu đầu"]
    B --> C["Hiệu chuẩn biên độ<br/>chia cho scale<br/>từng kênh"]
    C --> D["Cửa sổ trượt<br/>200 ms, bước 50 ms"]
    D --> E["33 đặc trưng<br/>11 x 3 kênh"]
    E --> F["Bộ phân loại<br/>RF / MLP / KNN / LDA<br/>predict_proba"]
    F --> G["Hậu xử lý<br/>bỏ phiếu 3 cửa sổ,<br/>ngưỡng xác suất 0.6"]
    G --> H["Cử chỉ"]
```

### 1.1 Lọc
- Trừ DC (trung bình 300 mẫu đầu), notch IIR 50 Hz (Q = 30), Butterworth bậc 4 thông dải 20–450 Hz,
  ghép thành một chuỗi SOS.
- Lọc **nhân quả** (`sosfilt`), nên kết quả offline giống hệt khi chạy theo luồng thời gian thực.
- 300 mẫu đầu (quá độ của bộ lọc) bị bỏ: mỗi lần lặp 4500 mẫu còn 4200 mẫu.

### 1.2 Hiệu chuẩn biên độ
Biên độ EMG khác nhau nhiều giữa người và phiên đo. Với mỗi người, `scale[c]` là phân vị 95 của RMS
theo cửa sổ trên kênh `c`, tính trên **các lần lặp dùng để fit model** của người đó (mọi cử chỉ). Tín hiệu
được chia cho `scale` trước khi trích đặc trưng. Người chưa biết dùng `scale` toàn cục (trung vị qua
các người đó).

- Model đánh giá: hiệu chuẩn chỉ từ các lần lặp của **train partition**.
- Model production: hiệu chuẩn lại từ **mọi lần lặp hợp lệ** của từng người; `scale` toàn cục là trung vị
  của 20 người (xem mục 3.1).

### 1.3 Cửa sổ
`WINDOW = 200` mẫu (200 ms), `STEP = 50` mẫu (50 ms) → 81 cửa sổ cho mỗi lần lặp 4,2 s.
Mỗi 50 ms có một quyết định mới.

### 1.4 Đặc trưng (11 mỗi kênh × 3 kênh = 33)

| Đặc trưng | Ý nghĩa |
|---|---|
| `logMAV`, `logRMS` | Log biên độ trung bình tuyệt đối / căn quân phương |
| `logWL` | Log độ dài dạng sóng (tổng \|x[i+1] − x[i]\|) |
| `ZC` | Số lần qua 0 có biên độ bước ≥ 0,02 |
| `SSC` | Số lần đổi dấu độ dốc vượt ngưỡng 0,0005 |
| `MNF`, `MDF` | Tần số trung bình / trung vị của phổ công suất (đơn vị 100 Hz) |
| `AR1`–`AR4` | Hệ số tự hồi quy bậc 4 (Yule–Walker) |

Ngưỡng ZC/SSC tính trên tín hiệu đã hiệu chuẩn. Tên cột nằm trong `config.FEATURE_NAMES`.

### 1.5 Bộ phân loại

| Tên | Mô hình | Ghi chú |
|---|---|---|
| `lda` | StandardScaler + LinearDiscriminantAnalysis | Tuyến tính, nhẹ nhất |
| `knn` | StandardScaler + KNN (k = 7) | Khi đánh giá: fit trên 15.000 cửa sổ ngẫu nhiên của train partition |
| `rf` | RandomForest 150 cây, `min_samples_leaf = 2` | Khi đánh giá: fit trên toàn bộ train partition |
| `mlp` | StandardScaler + MLP (64, 32), early stopping | Khi đánh giá: fit trên 15.000 cửa sổ |
| `svm` | StandardScaler + SVC RBF (C = 10) | Tùy chọn, chậm vì phải hiệu chỉnh xác suất |

Mặc định (`--deploy best`), loại mô hình có **F1 cross-validation cao nhất** được chọn. Lựa chọn dựa trên
CV của train partition, không dựa trên tập kiểm thử. Model production (mục 3.1) dùng đúng loại mô hình và
siêu tham số này nhưng fit trên **mọi cửa sổ của mọi lần lặp hợp lệ** (kể cả KNN/MLP; không áp
giới hạn 15.000 cửa sổ trừ khi truyền `--production-max-windows`).

### 1.6 Hậu xử lý
Với mỗi cửa sổ: nhãn có xác suất lớn nhất được giữ nếu xác suất ≥ `MIN_PROBA = 0.6`, ngược lại bị coi là
"không chắc". Quyết định ổn định = nhãn chiếm đa số trong `VOTE_N = 3` cửa sổ gần nhất; nếu không có đa
số thì giữ quyết định trước. Cử chỉ của cả bản ghi = quyết định ổn định xuất hiện nhiều nhất.

Độ trễ thuật toán ≈ 200 ms (cửa sổ) + 50–100 ms (bỏ phiếu) + thời gian tính toán (cột `ms/window`).

---

## 2. Dữ liệu và vai trò của file TDMS

- `MovK.mat`: mảng `(400, 3, 4500)` – 400 lần lặp của cử chỉ K, mỗi lần 4,5 s.
- `P{k}.tdms`: bản ghi gốc của người `k`; mỗi *group* là một lần lặp ~8,1 s (gồm cả đoạn trước khi làm
  cử chỉ). Lần lặp trong `MovK` chính là đoạn `[3499, 7999)` của một group.

Ghép `MovK` với TDMS (bước 0) cho ra hai kết quả mà file `.mat` không có:
1. **Mã người chính xác** cho từng lần lặp. Giả định "20 lần lặp liên tiếp mỗi người" sai ở 24 lần lặp
   (một số người có 98, 99 hoặc 101 lần lặp).
2. **6 lần lặp trùng nhau nhưng khác nhãn** (cùng một group TDMS xuất hiện trong hai file Mov):
   Mov2 #60 = Mov3 #41, Mov1 #199 = Mov2 #181, Mov3 #400 = Mov4 #381. Các lần lặp này bị loại khi huấn
   luyện (còn 1994 lần lặp).

Bước 0 có thể xuất mỗi file TDMS thành CSV để xem, vẽ đồ thị hoặc làm đầu vào nhận dạng (gồm cả đoạn
trước cử chỉ).

---

## 3. Hướng dẫn sử dụng

Chạy mọi lệnh từ thư mục gốc của repo (thư mục chứa `emg_pipeline/`).

```powershell
python -m pip install -r requirements.txt

# Bước 0: tạo trial_index.csv (mã người cho từng lần lặp); chạy một lần
python -m emg_pipeline.tdms_extract
# (tùy chọn) xuất TDMS ra CSV: người 3, hoặc bỏ số để xuất cả 20 người (~40 MB/người)
python -m emg_pipeline.tdms_extract --export-csv 3

# Bước 1-6: đánh giá (train/test split), chọn mô hình, rồi fit model production trên 1994 lần lặp hợp lệ
python -m emg_pipeline.train                       # chia theo lần lặp (cùng người)
python -m emg_pipeline.train --split subject --report-out artifacts/emg_pipeline/train_report_subject_split.json `
    --model-out artifacts/emg_pipeline/gesture_model_subject_split.joblib   # giữ lại 4 người chưa từng thấy
python -m emg_pipeline.train --models lda rf --deploy lda
python -m emg_pipeline.train --models lda svm      # thêm SVM (chậm)
python -m emg_pipeline.train --eval-model-out artifacts/emg_pipeline/gesture_model_eval.joblib  # lưu thêm model đánh giá
python -m emg_pipeline.train --no-production       # hành vi cũ: chỉ lưu model đánh giá (fit trên train partition)

# Đánh giá Leave-One-Subject-Out (chỉ đo, không ghi đè model/report) -> artifacts/emg_pipeline/loso/
python -m emg_pipeline.evaluate_loso --smoke                       # 2 fold, LDA, dữ liệu con (vài giây)
python -m emg_pipeline.evaluate_loso --n-jobs 10                   # 20 fold x 5 mô hình (~7 phút, 20 lõi)
python -m emg_pipeline.evaluate_loso --models svm --sampling uniform --diag-predict-agreement --out-dir <dir>

# Kiểm thử tự động (dữ liệu tổng hợp, không cần file .mat)
python -m unittest discover -s tests -v

# Bước 7: nhận dạng một bản ghi
python -m emg_pipeline.predict --mov 1 --trial 97
python -m emg_pipeline.predict --csv csv_data/Mov5.csv --trial 210
python -m emg_pipeline.predict --csv csv_data/tdms/P3.csv --group "Group Name #67" --subject 3
python -m emg_pipeline.predict --csv my_recording.csv              # cần cột channel_1..3, 1 kHz
python -m emg_pipeline.predict --mov 2 --trial 1 --save-input sample.csv
```

Tham số của `predict`:

| Tham số | Ý nghĩa |
|---|---|
| `--mov K --trial N` | Lần lặp N (1–400) của `MovK.mat`; tự biết người và nhãn thật |
| `--csv FILE` | CSV có `channel_1, channel_2, channel_3` ở 1 kHz |
| `--trial N` / `--group NAME` | Chọn một bản ghi khi CSV chứa nhiều bản ghi (`MovK.csv` / `P{k}.csv`) |
| `--subject K` | Dùng hiệu chuẩn của người K. Với `--mov` hoặc `MovK.csv --trial` người được tự suy ra; còn lại mặc định dùng hiệu chuẩn toàn cục |
| `--save-input FILE` | Lưu bản ghi đã đưa vào mô hình |
| `--model FILE` | Dùng file mô hình khác |

Với `--mov K --trial N`, `predict` in ghi chú nếu lần lặp đó đã dùng để fit model đang nạp:
- Model production (mặc định): mọi lần lặp hợp lệ đều đã được dùng để fit, kể cả các lần lặp kiểm thử của
  bước đánh giá, nên kết quả trên dataset **không phải** kết quả trên dữ liệu chưa thấy. 6 lần lặp xung đột
  nhãn được báo là "excluded from training".
- Model đánh giá (`--eval-model-out` / `--no-production`) hoặc bundle cũ: các lần lặp kiểm thử (danh sách đầy
  đủ ở `evaluation.test_trials` trong `train_report.json`) không có ghi chú; lần lặp khác được báo là đã dùng
  để huấn luyện.

Ví dụ: bản ghi TDMS đầy đủ 8,1 s của người 3 (Mov4 #46 — lần lặp kiểm thử của bước đánh giá, nhưng đã nằm
trong dữ liệu fit của model production), gồm đoạn nghỉ trước cử chỉ:

```
> python -m emg_pipeline.predict --csv csv_data/tdms/P3.csv --group "Group Name #67" --subject 3
Input: 8100 samples x 3 channels at 1000 Hz (8.10 s)
Calibration: subject 3  scale [0.1143, 0.1016, 0.2164]
Model: RF (production, all_valid_trials: 1994 trials / 161514 windows; held-out estimate from trial split)  windows: 153 x 200 ms, step 50 ms, vote 3, min proba 0.6

Timeline of stable decisions:
   0.50 -  0.50 s  (uncertain)
   0.55 -  2.20 s  Rest
   2.25 -  8.10 s  Finger extension

Recognized gesture: Finger extension  (77% of decisions)
True gesture:       Finger extension  -> CORRECT
```

Thời điểm trên dòng thời gian là thời điểm kết thúc của cửa sổ (đã tính 300 ms quá độ của bộ lọc).

Mọi tham số (bộ lọc, cửa sổ, ngưỡng, tỉ lệ chia, bỏ phiếu) nằm trong `emg_pipeline/config.py`. Bundle mới lưu
các tham số này (`preprocessing`); `predict` in cảnh báo nếu chúng khác `config.py` hiện tại.

### 3.1 Model đánh giá và model production

`python -m emg_pipeline.train` chạy hai giai đoạn theo thứ tự:

1. **Đánh giá** (giống trước đây): chia train/test (`--split`), hiệu chuẩn từ train partition, chọn loại
   mô hình bằng CV trên train partition, fit trên train partition và đo trên tập test giữ lại. Các metric
   này được **ghi vào `train_report.json` trước** khi fit model production. Tập test không được dùng để chọn
   mô hình, chỉnh ngưỡng hay bất kỳ quyết định nào.
2. **Production**: lấy đúng loại mô hình và siêu tham số đã chọn, cùng bộ lọc / hiệu chuẩn / cửa sổ /
   đặc trưng / bỏ phiếu, fit lại trên **toàn bộ 1994 lần lặp hợp lệ** (2000 lần lặp gốc trừ 6 lần lặp trùng
   khác nhãn, không đưa lại vào). Hiệu chuẩn từng người và hiệu chuẩn toàn cục được tính lại trên toàn bộ dữ
   liệu đó. Model này được lưu vào `gesture_model.joblib` và dùng cho `predict` (và sau này chạy offline trên Pi).

Vì sao metric test vẫn là ước lượng độc lập: model production không còn dữ liệu nào chưa thấy trong dataset,
nên không thể đo trực tiếp nó. Metric held-out đo **quy trình huấn luyện** (cùng tiền xử lý, cùng loại mô hình,
cùng siêu tham số) trên dữ liệu mà model đánh giá chưa thấy; model production chỉ khác ở chỗ có thêm ~25 %
dữ liệu, nên metric này là ước lượng hợp lý cho nó (có thể hơi thận trọng, nhưng không đo trực tiếp được).
Report vì vậy tách riêng
`evaluation` (metric của model fit trên train partition) và `production` (metadata của model full-data,
không có metric).

Không bao giờ âm thầm bớt dữ liệu cho model production. Nếu thiếu RAM, có thể truyền
`--production-max-windows N`: khi đó `training_scope = "subsample_of_valid_trials"` và report/bundle ghi số
lần lặp và số cửa sổ thực tế được dùng. Hiệu chuẩn vẫn dùng mọi lần lặp hợp lệ.

File kết quả được ghi qua file tạm rồi thay thế, nên nếu giai đoạn production lỗi thì `gesture_model.joblib`
cũ không bị đổi (report vẫn có metric đánh giá, `production.status = "pending"`). Dùng `--model-out`,
`--report-out`, `--figure-out` để ghi ra file khác thay vì ghi đè.

### 3.2 Trực quan hóa toàn bộ luồng (`plot_signals`)

Plotter chỉ đọc **một trial từ `Mov1.mat`** và xuất 5 PNG: bốn ảnh cho các dạng tín hiệu (raw, filtered,
calibrated, windowed) và một ảnh tóm tắt các đặc trưng đã trích xuất. Chương trình không đọc `Mov2..5`,
không huấn luyện lại model và không ghi đè model/report.

```powershell
python -m emg_pipeline.plot_signals --trial 97
# Chọn global calibration nếu không có trial_index.csv hoặc muốn dùng scale toàn cục
python -m emg_pipeline.plot_signals --trial 97 --global-calibration
# Đổi model, thư mục output hoặc mở hình sau khi lưu
python -m emg_pipeline.plot_signals --trial 97 --model artifacts/emg_pipeline/gesture_model.joblib `
    --output-dir artifacts/emg_pipeline/plots/trial97 --show
```

Mặc định model bundle là `artifacts/emg_pipeline/gesture_model.joblib`; calibration theo subject cần
`csv_data/tdms/trial_index.csv` để xác định đúng người cho trial. Nếu mapping không tồn tại, chọn rõ
`--global-calibration`. Trial cần nằm trong khoảng 1–400.

| Ảnh | Nội dung |
|---|---|
| `01_raw_emg` | Ba kênh EMG nguyên bản theo thời gian |
| `02_filtered` | Tín hiệu sau chuỗi lọc DC, notch 50 Hz và band-pass 20–450 Hz; vùng transient đầu bị loại |
| `03_amplitude_calibrated` | Tín hiệu lọc trước/sau hiệu chuẩn, cùng scale từng kênh |
| `04_windowed` | Tín hiệu hiệu chuẩn, năm cửa sổ đầu được đánh dấu và timeline của mọi cửa sổ 200 ms/50 ms |
| `05_features` | Heatmap 33 đặc trưng theo từng cửa sổ, chia nhóm theo kênh |

```text
python -m emg_pipeline.plot_signals --trial N [--model FILE] [--global-calibration]
                                      [--output-dir DIR] [--dpi N] [--show]
```

Màu tín hiệu có ý nghĩa cố định: **xanh dương = kênh 1**, **cam = kênh 2**, **xanh lá = kênh 3**.
Heatmap chuẩn hóa từng đặc trưng trong phạm vi trial (z-score) chỉ để hiển thị chung các đặc trưng có đơn vị
và độ lớn khác nhau; classifier vẫn nhận giá trị feature gốc, không chuẩn hóa theo cách này. Ảnh feature giúp
quan sát xu hướng thay đổi theo thời gian, không thay thế đánh giá hiệu năng model.

---

## 4. Workflow và input/output từng bước

```mermaid
flowchart TD
    T["P1..P20.tdms"] --> S0["0. tdms_extract"]
    M["Mov1..Mov5.mat"] --> S0
    S0 --> I["trial_index.csv<br/>(+ P{k}.csv)"]
    M --> S1["1. dataset"]
    I --> S1
    S1 --> S2["2. lọc"] --> S3["3. hiệu chuẩn"] --> S4["4. cửa sổ"] --> S5["5. đặc trưng"]
    S5 --> S6["6. train"]
    S6 --> B["gesture_model.joblib<br/>train_report.json<br/>confusion_matrix.png"]
    R["bản ghi mới 3 kênh"] --> S7["7. predict"]
    B --> S7
    S7 --> G["cử chỉ"]
```

| Bước | Module | Input | Output | Vị trí |
|---|---|---|---|---|
| 0 | `tdms_extract.py` | `P1..P20.tdms`, `Mov1..5.mat` | `trial_index.csv`: `mov, trial, subject, group, start, length` (2000 dòng) | `csv_data/tdms/` |
| 0 (tùy chọn) | `tdms_extract.py --export-csv` | `P{k}.tdms` | `P{k}.csv`: `group, sample, channel_1..3, mov, trial, in_trial` (`mov = 0` nếu group không có nhãn) | `csv_data/tdms/` |
| 1 | `dataset.py` | `Mov1..5.mat`, `trial_index.csv` | `X (n, 3, 4500)`, `y`, `mov`, `trial`, `subject`; cache `dataset_raw.npz`; bỏ 6 lần lặp trùng → n = 1994 | `artifacts/emg_pipeline/` |
| 2 | `processing.filter_emg` | `(…, 3, 4500)` thô | `(…, 3, 4200)` đã lọc | bộ nhớ |
| 3 | `processing.Calibration` | Các bản ghi đã lọc của một người | `scale` 3 giá trị/người; tín hiệu đã chia `scale` | lưu trong model |
| 4 | `processing.sliding_windows` | `(3, 4200)` | `(81, 3, 200)` | bộ nhớ |
| 5 | `processing.extract_features` | `(81, 3, 200)` | `(81, 33)` | bộ nhớ |
| 6 | `train.py` | Đặc trưng + nhãn + nhóm (lần lặp/người) | `train_report.json` (metric đánh giá + metadata production), `gesture_model.joblib` (model production full-data), `confusion_matrix.png` (model đánh giá trên tập test) | `artifacts/emg_pipeline/` |
| 7 | `predict.py` + `recognizer.py` | Bản ghi `(3, T)` 1 kHz + model | Xác suất `(n_win, 5)` → quyết định `(n_win)` → 1 cử chỉ, in ra màn hình | stdout |

Nội dung `gesture_model.joblib` (dict, `format_version = 2`):

| Khóa | Ý nghĩa |
|---|---|
| `model`, `model_name` | Bộ phân loại sklearn và tên loại mô hình |
| `training_scope` | `all_valid_trials` (production), `subsample_of_valid_trials` hoặc `train_partition` (model đánh giá) |
| `training` | `n_trials`, `n_windows` thực tế dùng để fit, `n_trials_available`, `n_windows_available`, `max_windows`, `n_trials_valid`, `n_trials_excluded_conflicting` |
| `trained_trials` | `[(mov, trial), …]` dùng để fit |
| `excluded_trials` | 6 lần lặp xung đột nhãn |
| `test_trials` | Lần lặp **không** dùng để fit model này (giữ để tương thích `predict.py` cũ). Với model production: chỉ còn 6 lần lặp bị loại |
| `calibrations`, `global_calibration`, `calibration` | `{subject: [scale × 3]}`, scale toàn cục và nguồn gốc (lần lặp nào, số lần lặp mỗi người) |
| `evaluation` | Nguồn gốc đánh giá: `split`, `random_state`, số lần lặp train/test, `test_trials` của bước đánh giá, tiêu chí chọn, tên report, metric held-out **của model đánh giá** |
| `split`, `gestures`, `feature_names`, `preprocessing`, `sklearn_version` | Thông tin tương thích |

Bundle cũ (chỉ có `model … test_trials`) vẫn nạp được; khi đó `test_trials` được hiểu là lần lặp kiểm thử.

`train_report.json` (`schema_version = 2`):
- `dataset`: 2000 lần lặp gốc, 6 lần lặp xung đột bị loại, 1994 lần lặp hợp lệ.
- `evaluation`: split, số lần lặp/cửa sổ train và test, mô hình được chọn và tiêu chí, `models` (mỗi mô hình có
  `cv_f1_mean`, `cv_f1_std`, `test_accuracy`, `test_f1_macro`, `test_voted_accuracy`, `ms_per_window`,
  `n_fit_windows`, `confusion_matrix`), danh sách đầy đủ `test_trials`.
- `production`: `status`, loại mô hình, đường dẫn, `estimator`, `training` (số lần lặp/cửa sổ), `calibration`.
  Không có metric.

`train_report_subject_split.json` hiện có được tạo bởi phiên bản cũ (định dạng phẳng: metric từng mô hình,
`_deployed`, `_test_trials_example`).

### Cách chia dữ liệu
- `--split trial` (mặc định): 20 % lần lặp của mỗi cặp (người, cử chỉ) làm tập kiểm thử. Mọi người đều
  có trong tập huấn luyện → ước lượng **cùng người** (có hiệu chuẩn trước).
- `--split subject`: 4 người bị giữ lại hoàn toàn và dùng hiệu chuẩn toàn cục → ước lượng
  **người mới, không hiệu chuẩn**.
- CV 5-fold `StratifiedGroupKFold` theo lần lặp (hoặc theo người), để các cửa sổ chồng lấn của cùng một
  lần lặp không rơi vào cả train và validation.

---

## 5. Kết quả

Đây là metric của **model đánh giá** (fit trên train partition, đo trên tập test giữ lại), không phải phép đo
trực tiếp trên model production full-data (xem mục 3.1).

Đo trên 1994 lần lặp (đã bỏ 6 lần lặp trùng), 33 đặc trưng, seed 42. Accuracy/F1 tính theo cửa sổ;
"voted acc" là accuracy sau bỏ phiếu (cửa sổ "không chắc" tính là sai); `ms/window` là thời gian
`predict_proba` cho 1 cửa sổ bằng Python trên PC.

**Cùng người (`--split trial`)** – 1595 lần lặp train / 399 lần lặp test:

| Mô hình | CV F1 | Test acc | Test F1 | Voted acc | ms/window |
|---|---|---|---|---|---|
| LDA | 0,735 ± 0,019 | 0,742 | 0,743 | 0,745 | 0,25 |
| KNN | 0,853 ± 0,017 | 0,864 | 0,865 | 0,887 | 1,3 |
| **RF** (được chọn) | **0,875 ± 0,018** | **0,918** | **0,918** | **0,914** | 6,1 |
| MLP | 0,868 ± 0,015 | 0,896 | 0,896 | 0,903 | 0,14 |

Ma trận nhầm lẫn của RF (hàng = thật, cột = dự đoán, đơn vị cửa sổ):

| | Fist | Thumb | Rest | Extension | Mid+ring |
|---|---|---|---|---|---|
| Fist | 5655 | 195 | 14 | 66 | 550 |
| Thumb flexion | 141 | 5993 | 128 | 86 | 132 |
| Rest | 0 | 103 | 6279 | 17 | 0 |
| Finger extension | 149 | 303 | 15 | 6000 | 13 |
| Middle+ring flexion | 621 | 29 | 0 | 95 | 5735 |

**Người mới (`--split subject`)** – 4 người bị giữ lại, dùng hiệu chuẩn toàn cục
(`train_report_subject_split.json`):

| Mô hình | CV F1 | Test acc | Test F1 | Voted acc |
|---|---|---|---|---|
| LDA | 0,666 ± 0,094 | **0,668** | **0,666** | 0,666 |
| KNN | 0,613 ± 0,049 | 0,628 | 0,621 | 0,633 |
| RF | 0,704 ± 0,081 | 0,641 | 0,632 | 0,631 |
| MLP | 0,642 ± 0,100 | 0,649 | 0,639 | 0,646 |

**Người mới, Leave-One-Subject-Out (`evaluate_loso`)** – 20 fold, mỗi fold giữ 1 người, hiệu chuẩn toàn cục
= trung vị 19 người train; mọi bước fit nằm trong fold; nhãn = argmax `predict_proba`; không CV nội bộ.
Trung bình ± độ lệch chuẩn trên 20 người (`artifacts/emg_pipeline/loso/loso_summary.csv`):

| Mô hình | Acc | Min acc | Macro F1 | Số người acc < 0,5 |
|---|---|---|---|---|
| LDA | 0,652 ± 0,124 | 0,467 | 0,610 ± 0,138 | 2 |
| KNN | 0,628 ± 0,121 | 0,447 | 0,606 ± 0,128 | 4 |
| RF | 0,664 ± 0,103 | 0,482 | 0,626 ± 0,126 | 3 |
| MLP | 0,648 ± 0,124 | 0,412 | 0,616 ± 0,137 | 2 |
| SVM | 0,637 ± 0,119 | 0,434 | 0,607 ± 0,129 | 3 |

Không cặp mô hình nào khác biệt có ý nghĩa (Wilcoxon theo người, mọi p > 0,07, `loso_paired_tests.csv`).

Nhận xét:
- Khi đã có dữ liệu và hiệu chuẩn của người dùng, RF đạt ~92 %. Lỗi chủ yếu là Fist ↔ Middle+ring
  flexion (~9 % cửa sổ của mỗi lớp).
- Với người mới, mọi mô hình chỉ đạt 63–67 %, và LDA đơn giản tổng quát hóa tốt nhất. Khác biệt giữa người
  là vấn đề chính, không phải độ phức tạp của mô hình.
- File `artifacts/emg_pipeline/gesture_model.joblib` hiện tại là **model production RF**: loại mô hình được chọn
  bằng CV ở lần chạy `--split trial`, rồi fit lại trên 1994 lần lặp / 161.514 cửa sổ hợp lệ của 20 người.
  Metric ở bảng trên nằm trong `evaluation` của `train_report.json`. Model cũ (RF fit trên 1595 lần lặp train)
  được sao lưu ở `artifacts/emg_pipeline/backup_before_production_20261123/`.

---

## 6. Cấu trúc thư mục

```
emg_pipeline/
  config.py        đường dẫn và mọi tham số
  tdms_extract.py  bước 0: ghép Mov với TDMS, xuất CSV
  dataset.py       bước 1: nạp dữ liệu, mã người, bỏ lần lặp trùng
  processing.py    bước 2-5: lọc, hiệu chuẩn, cửa sổ, đặc trưng
  train.py         bước 6: đánh giá, chọn mô hình, fit model production, lưu model
  recognizer.py    bước 7: bỏ phiếu và nhận dạng
  predict.py       CLI nhận dạng một bản ghi
  plot_signals.py  xuất 5 ảnh các giai đoạn xử lý của một trial Mov1 (mục 3.2)
tests/test_emg_production.py   kiểm thử đánh giá / production / predict
tests/test_plot_signals.py     kiểm thử ảnh plotter và tương đương bộ lọc
csv_data/tdms/     trial_index.csv, P{k}.csv
artifacts/emg_pipeline/
  dataset_raw.npz, gesture_model.joblib, train_report.json,
  train_report_subject_split.json, confusion_matrix.png
```

Thư mục `pipeline/` là pipeline cũ (đặc trưng MAV/RMS/WL/ZC, xuất C cho vi điều khiển).
`envelope_pipeline/` là phiên bản mô phỏng KIT0012 trước đây, không còn dùng.

## 7. Hạn chế
- Mỗi lần lặp chỉ chứa một cử chỉ được giữ suốt 4,5 s, nên chưa đánh giá được việc chuyển giữa các cử chỉ.
  Các file `P{k}.csv` có thêm đoạn 3,5 s trước cử chỉ, có thể dùng để thử phần này.
- Fist và Middle+ring flexion hay bị nhầm với nhau vì có cùng nhóm cơ gấp ở cẳng tay.
- Với người mới chưa hiệu chuẩn, độ chính xác giảm mạnh (xem bảng `--split subject`). Để dùng cho người
  mới nên thu một đoạn hiệu chuẩn ngắn và tốt nhất là huấn luyện lại với dữ liệu của họ.
- `ms/window` đo bằng Python trên PC, chưa phải trên vi điều khiển hoặc Raspberry Pi.
