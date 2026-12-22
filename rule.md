# rule.md – Quy định chung của khóa luận

**Đề tài:** Nhận dạng cử chỉ tay theo thời gian thực từ 3 kênh MyoWare 2.0, thu bằng Arduino Uno R3, xử lý và suy
luận trên Raspberry Pi 4.

**Nền tảng:** Khóa luận tiếp nối đồ án môn học *"Nghiên cứu các cách xử lý tín hiệu sEMG tối ưu cho bài toán nhận
dạng cử chỉ thời gian thực dựa trên phân tích tổng hợp tài liệu"* (GVHD: TS. Phạm Quốc Hùng, ThS. Nguyễn Thành
Nhân). Đồ án đó dừng ở mức lý thuyết. Khóa luận **hiện thực hóa và kiểm chứng bằng thực nghiệm** cấu hình đã đề
xuất, trên phần cứng và dữ liệu tự thu. Gọi tắt hai tài liệu nguồn là "**báo cáo**":
`Document/23521498_DuongQuocThinh_23521516_TruongQuocThinh_Baocao.pdf` (thuyết minh) và
`Document/23521498_DuongQuocThinh_23521516_TruongQuocThinh.pdf` (slide).

File này là nguồn quy định chung cho mọi thành viên và mọi công cụ hỗ trợ (kể cả trợ lý AI) trong repo. Khi code,
README, báo cáo hay file này mâu thuẫn nhau, phải sửa cho khớp, không được lặng lẽ làm khác đi.

Ký hiệu: **PHẢI** là bắt buộc. **NÊN** là mặc định, chỉ được làm khác khi có lý do ghi lại. **[CHỐT]** là quyết
định còn mở, xem mục 12.

---

## 1. Mục tiêu

### 1.1 Mục tiêu cuối
Hệ thống nhúng độc lập: người dùng đeo 3 cảm biến MyoWare 2.0 trên cẳng tay và thực hiện một trong 5 cử chỉ.
Raspberry Pi 4 xuất ra **một chỉ số nguyên 0–5** (mục 5.1) theo thời gian thực, không cần PC.

### 1.2 Sản phẩm đầu ra
1. Phần cứng thu 3 kênh sEMG RAW, đã kiểm tra an toàn và chất lượng tín hiệu.
2. Bộ dữ liệu tự thu từ **20–40 người**, theo giao thức ở mục 5, kèm metadata.
3. **Model mới** train trên dữ liệu MyoWare, theo hướng đã đề xuất trong báo cáo (mục 7), tái lập được bằng một
   lệnh.
4. Chương trình suy luận streaming trên Pi 4, có số đo độ trễ và độ chính xác online.
5. Đối chiếu kết quả thực nghiệm với bảng hiệu năng mục tiêu tổng hợp từ tài liệu (báo cáo, mục B3.3).

### 1.3 Vai trò của phần đã làm trên dataset DS1 (Kaggle)
`emg_pipeline/` hiện tại (train trên DS1: 33 đặc trưng, bước 50 ms, StandardScaler, hiệu chuẩn P95) là
**tham chiếu và nơi phát triển phương pháp**. Nó không phải model triển khai:
- DS1 có bộ cử chỉ, vị trí kênh và cảm biến khác. Model DS1 **không** được dùng để suy luận trên dữ liệu MyoWare.
- Bài học từ DS1 vẫn áp dụng: chênh lệch giữa người rất lớn (LOSO ~0,64 so với ~0,90 khi cùng người), và hiệu
  chuẩn biên độ chỉ cải thiện ~0,03.
- Code lọc, cửa sổ, bỏ phiếu, chống rò rỉ và báo cáo của `emg_pipeline/` **NÊN** được tái sử dụng. Cấu hình DS1
  **không** được sửa, để kết quả DS1 vẫn tái lập được.

### 1.4 Ngoài phạm vi
- Không chẩn đoán y tế, không điều khiển thiết bị hỗ trợ trên người thật.
- Không yêu cầu nhận dạng chuyển tiếp liên tục giữa các cử chỉ (phần mở rộng nếu còn thời gian).

---

## 2. Kiến trúc hệ thống

```
[3 × MyoWare 2.0] --RAW analog--> [Arduino Uno R3] --USB serial (binary)--> [Raspberry Pi 4] --> chỉ số 0–5
  A0 = Ch1 (FCR)                   ADC 10 bit,                               lọc, cửa sổ 200/100 ms,
  A1 = Ch2 (EDC)                   1000 Hz/kênh,                             đặc trưng, chuẩn hóa,
  A2 = Ch3 (Brachioradialis)       đóng gói, gửi                             model, bỏ phiếu
```

| Thành phần | Trách nhiệm | Không làm |
|---|---|---|
| MyoWare 2.0 ×3 | Khuếch đại vi sai, lọc analog | |
| Arduino Uno R3 | Lấy mẫu đúng nhịp, đóng gói, gửi | Không lọc, không trích đặc trưng, không phân loại |
| Raspberry Pi 4 | Toàn bộ xử lý tín hiệu số và suy luận | Không phụ thuộc PC khi chạy |
| PC | Huấn luyện, phân tích, viết báo cáo | Không nằm trong vòng suy luận thời gian thực |

---

## 3. Phần cứng và an toàn điện

### 3.1 Cảm biến (theo báo cáo, mục 2.2.2.1)
- MyoWare 2.0 (SparkFun DEV-21265): Vcc 2,27–5,47 V, băng thông analog 20,8–498,4 Hz.
- **Tín hiệu thu: ngõ ra RAW (đã chốt).** Không dùng ENV, vì ENV làm mất thông tin tần số.
- Nguồn MyoWare và điện áp tham chiếu ADC của Uno **PHẢI** cùng mức (cấp 5 V thì dùng AREF mặc định 5 V).
- **PHẢI** ghi phiên bản phần cứng, điện áp cấp, vị trí biến trở gain (nếu có) và loại điện cực vào metadata.
- **NÊN** kiểm tra biên độ RAW so với độ phân giải ADC (5 V / 1024 ≈ 4,9 mV mỗi mức). Nếu biên độ chỉ vài mức ADC
  thì phải báo lại và xử lý trước khi thu dữ liệu chính thức.

### 3.2 Vị trí điện cực (theo báo cáo)
| Kênh | Chân Uno | Cơ | Vị trí |
|---|---|---|---|
| Ch1 | A0 | Gấp cổ tay quay (FCR) | 1/3 trên, mặt trước cẳng tay |
| Ch2 | A1 | Duỗi chung các ngón (EDC) | 1/3 trên, mặt sau cẳng tay |
| Ch3 | A2 | Cánh tay quay (Brachioradialis) | Dọc bờ ngoài cẳng tay, phía ngón cái |
| REF | – | Vùng trung tính | Mỏm trâm trụ (cổ tay) hoặc mỏm trên lồi cầu |

- Điện cực đặt dọc theo thớ cơ, hai điện cực cách nhau ~2 cm.
- **PHẢI** đo và ghi khoảng cách từ nếp khuỷu tay đến từng cảm biến (cm), ghi tay thuận, và chụp ảnh vị trí ở mỗi
  phiên.

### 3.3 An toàn
- **PHẢI** cách ly điện giữa người đeo và nguồn lưới. Khi điện cực đang dán trên người, không thiết bị nào trong
  chuỗi MyoWare → Uno → Pi được nối với adapter cắm điện lưới, trừ khi có bộ cách ly USB (loại ADuM4160 hoặc tương
  đương) giữa Pi và Uno. Mặc định: Pi chạy bằng pin dự phòng khi thu dữ liệu, PC kết nối qua mạng (SSH/Wi-Fi).
- **PHẢI** thử nghiệm trên bàn (không có người) trước lần đầu dán lên người, và sau mọi lần thay đổi đi dây.

---

## 4. Firmware Uno và giao thức serial

- Tần số lấy mẫu **PHẢI** là **1000 Hz mỗi kênh**. Dùng ngắt timer (Timer1) hoặc ADC chạy tự do, không dùng
  `delay()`. Ba lần `analogRead` mất ~0,34 ms, vừa chu kỳ 1 ms.
- Dữ liệu **PHẢI** gửi dạng **nhị phân**, không gửi ASCII. ASCII 3 kênh ở 1 kHz cần ~12 kB/s, vượt 115200 baud.
- Baud **NÊN** là 500000 (chia đúng từ thạch anh 16 MHz).
- Khung dữ liệu, 11 byte (11 kB/s):

  | Byte | Nội dung |
  |---|---|
  | 0–1 | Sync `0xA5 0x5A` |
  | 2–3 | `seq` uint16 little-endian, tăng 1 mỗi khung, quay vòng |
  | 4–9 | `ch1, ch2, ch3` uint16 LE (giá trị ADC 0–1023) |
  | 10 | Checksum: XOR của byte 2–9 |

- Phía Pi **PHẢI** kiểm tra sync, checksum và `seq`. Khung lỗi hoặc mất phải được đếm và ghi log. Mỗi phiên ghi
  báo cáo: số khung, số khung mất, tần số thực đo được.
- Phiên bản firmware và phiên bản giao thức **PHẢI** được ghi vào metadata của mỗi phiên.
- Không được tự hạ tần số lấy mẫu. Đổi `FS` bắt buộc phải sửa dải lọc và train lại model.

---

## 5. Giao thức lấy mẫu dữ liệu

### 5.1 Cử chỉ và chỉ số đầu ra
Bộ cử chỉ theo báo cáo (Bảng 1.7), cộng thêm lớp nghỉ:

| Chỉ số | Cử chỉ | Ghi chú |
|---|---|---|
| 0 | Bàn tay mở (Open Hand) | |
| 1 | Nắm tay (Fist) | |
| 2 | Chỉ ngón trỏ (Point) | |
| 3 | Chữ V (Victory) | |
| 4 | Dấu OK | |
| 5 | Nghỉ / không có cử chỉ (Rest) | Bổ sung so với báo cáo. Hệ thống thời gian thực cần lớp này; thiếu nó thì tay thả lỏng vẫn bị gán thành một trong 5 cử chỉ |

Ánh xạ này là **cố định**. Không được đổi nghĩa một chỉ số đã dùng. Cử chỉ mới (nếu có) nhận chỉ số từ 6.

### 5.2 Người tham gia
- **20–40 người.** Mỗi người có mã `S01, S02, …`.
- **PHẢI** có phiếu đồng ý tham gia. Không lưu tên trong dữ liệu hoặc tên file.
- Không thu người có thiết bị cấy ghép điện tử hoặc tổn thương da tại vị trí dán.
- Ghi tuổi theo nhóm, giới, tay thuận, chu vi cẳng tay. Không ghi thông tin định danh.

### 5.3 Cấu trúc phiên (theo báo cáo, mục 2.2.2.5)
- Mỗi người **3 phiên độc lập**. Giữa hai phiên phải tháo và dán lại điện cực. **NÊN** để ít nhất một phiên ở ngày
  khác.
- Trong mỗi phiên:
  1. Kiểm tra tín hiệu: xem trực tiếp 3 kênh, kiểm tra nhiễu 50 Hz và kênh bão hòa hoặc bằng phẳng.
  2. Ghi một đoạn nghỉ 30 s (dữ liệu cho lớp 5 và cho chuẩn hóa).
  3. Mỗi cử chỉ 0–4 lặp **20 lần**: **giữ 3 s, nghỉ 1 s**, theo tín hiệu báo trên màn hình. Thứ tự cử chỉ xáo ngẫu
     nhiên theo khối. Nghỉ dài giữa các khối để tránh mỏi cơ.
- Thời điểm báo hiệu (cue) **PHẢI** được ghi theo `seq` của gói dữ liệu. Nhãn của mẫu suy ra từ cue, không gán thủ
  công sau khi ghi. Đoạn chuyển tiếp (300 ms đầu sau mỗi cue) được đánh dấu riêng và loại khỏi dữ liệu train mặc
  định.

### 5.4 Quy mô ước tính
Mỗi phiên: 5 cử chỉ × 20 lần × 3 s × 1000 Hz = 300 000 mẫu/kênh, cộng đoạn nghỉ. Mỗi người có 3 phiên. 20–40 người
cho ra 60–120 phiên.

---

## 6. Định dạng và tổ chức dữ liệu

```
data/myoware/
  manifest.csv                       # mỗi phiên một dòng: người, phiên, ngày, SHA-256, trạng thái
  S01/sess1/
    raw.bin                          # gói serial nguyên bản, bất biến
    raw.csv                          # sample, t_host, channel_1, channel_2, channel_3 (giá trị ADC)
    cues.csv                         # seq_start, seq_end, label (0–5), rep, phase (hold/rest/transition)
    meta.json                        # người (mã), phiên, firmware, giao thức, phần cứng, vị trí điện cực, ghi chú
    photos/
```

- Dữ liệu thô là **bất biến**. Mọi dữ liệu dẫn xuất (đã cắt, lọc, đặc trưng, cache) nằm trong `artifacts/` và
  phải tạo lại được bằng script.
- Phiên hỏng (mất khung > 1 %, kênh bão hòa, sai giao thức) không xóa mà đánh dấu `excluded` kèm lý do trong
  `manifest.csv`.
- Dữ liệu người tham gia không commit lên git công khai.

---

## 7. Model mới cho MyoWare (theo hướng của báo cáo)

### 7.1 Pipeline cơ sở (baseline) – theo báo cáo, mục 2.2.2.2
| Bước | Cấu hình |
|---|---|
| Lọc | Notch IIR 50 Hz + Butterworth band-pass 20–450 Hz bậc 4, **nhân quả** (dùng được khi streaming) |
| Phân đoạn | Cửa sổ trượt 200 ms, bước 100 ms (chồng lấn 50 %) |
| Đặc trưng | Miền thời gian tinh gọn **12D**: MAV, RMS, WL, ZC × 3 kênh |
| Chuẩn hóa | Min-Max; `x_min`, `x_max` chỉ tính trên tập train, lưu trong bundle model (normalizer profile), cắt về [0, 1] khi suy luận |
| Phân loại | Bộ tuyến tính LDA / SVM (RBF, C = 10, γ = 'scale', one-vs-rest) |
| Hậu xử lý | Bỏ phiếu đa số trên các cửa sổ gần nhất, có ngưỡng tin cậy (tái sử dụng `recognizer.vote`) |

- Ngưỡng biên độ của ZC (chống đếm nhiễu) **PHẢI** được định nghĩa rõ, đặt trong config và lưu trong bundle.
- Cấu hình MyoWare **PHẢI** nằm trong một file config riêng, tách khỏi cấu hình DS1 trong
  `emg_pipeline/config.py`. Bundle model lưu toàn bộ tham số tiền xử lý; suy luận với tham số lệch bundle là **lỗi**,
  không chỉ là cảnh báo.

### 7.2 Mô hình và đặc trưng để so sánh (theo báo cáo, mục 2.2.2.3 và 2.2.2.6)
- Bộ phân loại: KNN (k = 3, 5), RF (100 cây), MLP (128-64-32, ReLU, dropout 0,3), 1D-CNN và CNN-LSTM trên tín hiệu
  đã lọc (3 × 200 mẫu).
- Không gian đặc trưng mở rộng (75D theo báo cáo): moment thống kê, SSC, MNF/MDF, năng lượng DWT db4 4 cấp,
  SampEn, HFD. Dùng để đánh giá đánh đổi giữa độ chính xác và chi phí tính toán so với 12D.
- Thí nghiệm bổ sung: chuẩn hóa theo từng người so với Min-Max toàn cục. Đặc trưng biên độ (MAV, RMS, WL) phụ
  thuộc mạnh vào từng người.
- Dropout và mạng CNN cần PyTorch (`scikit-learn` không hỗ trợ). Model học sâu **PHẢI** chạy được trên Pi
  (TorchScript hoặc ONNX Runtime) và được đo độ trễ trên Pi trước khi đưa vào bảng so sánh triển khai.

### 7.3 Chống rò rỉ dữ liệu (bắt buộc)
- **Không bao giờ chia train/val/test theo cửa sổ.** Các cửa sổ chồng lấn của cùng một lần lặp mà nằm ở hai phía
  sẽ cho kết quả ảo. Tỷ lệ 70/15/15 và K-Fold (k = 5) của báo cáo **PHẢI** được áp dụng theo **nhóm**: theo người
  (cross-subject) hoặc theo phiên (cross-session). Dùng `GroupKFold` / `StratifiedGroupKFold`.
- Chuẩn hóa, chọn đặc trưng, chọn siêu tham số và mọi thứ được fit chỉ dùng dữ liệu train (và validation lấy từ
  train). Tập test chỉ dùng một lần cho cấu hình đã khóa.
- Mỗi lần train **PHẢI** ghi vào report: lệnh đầy đủ (argv), seed, phiên bản thư viện, SHA-256 của manifest dữ liệu,
  git commit, danh sách người và phiên trong từng tập.
- Phiên bản `numpy`, `scipy`, `scikit-learn` (và `torch`/`onnxruntime` nếu dùng) **PHẢI** giống hệt giữa PC train
  và Pi, ghim trong `requirements.txt`.

---

## 8. Đánh giá

### 8.1 Các mức đánh giá (báo cáo đủ cả bốn)
| Mức | Cách chia | Ý nghĩa |
|---|---|---|
| A. Khác phiên, cùng người | Train phiên 1–2, test phiên 3 | Kịch bản dùng thật có hiệu chuẩn theo người |
| B. Người mới (cross-subject) | Chia theo người 70/15/15, hoặc leave-subject-out | Tổng quát hóa sang người chưa thấy |
| C. Người mới + vài mẫu (few-shot) | Như B, thêm k lần lặp của người test vào train (k = 1, 2, 5) | Người mới cần ghi bao nhiêu dữ liệu |
| D. Online trên Pi | Người dùng làm cử chỉ theo hiệu lệnh, Pi tự nhận dạng | Kết quả cuối của hệ thống |

### 8.2 Chỉ số (theo báo cáo, mục 2.2.2.7)
- Accuracy, Precision, Recall, F1 (macro), ma trận nhầm lẫn. Thống kê theo người: trung bình ± độ lệch chuẩn, giá
  trị nhỏ nhất.
- Đường cong huấn luyện (loss, accuracy theo epoch) cho model học sâu.
- **Độ trễ, đo tách riêng và định nghĩa rõ:**
  - (i) thời gian xử lý một cửa sổ trên Pi (lọc + đặc trưng + suy luận), báo p50 và p95;
  - (ii) độ trễ thuật toán (độ dài cửa sổ, bước, số cửa sổ bỏ phiếu);
  - (iii) độ trễ đầu-cuối, từ lúc bắt đầu cử chỉ đến khi có quyết định ổn định.

  Mức "≤ 100 ms" trong báo cáo phải được gắn với một trong ba định nghĩa này.

### 8.3 Mục tiêu định lượng – **[CHỐT với GVHD]**
Chưa chốt. Giá trị tham chiếu từ báo cáo: độ chính xác ≥ 85 %, độ trễ thuật toán ≤ 100 ms (ngưỡng sinh học
≤ 300 ms). Khi chốt, phải ghi rõ mỗi mục tiêu áp dụng cho mức đánh giá nào (A, B hay D). Ví dụ, 85 % cho cùng
người và 85 % cho người mới là hai yêu cầu rất khác nhau.

---

## 9. Suy luận streaming trên Raspberry Pi

- Bộ đệm vòng 200 mẫu × 3 kênh. Giữ trạng thái bộ lọc giữa các khối (`sosfilt` với `zi`). Ra quyết định **mỗi
  100 mẫu (100 ms)**.
- Dùng **cùng code** trích đặc trưng, chuẩn hóa và bỏ phiếu với phần offline. **PHẢI** có test khẳng định: phát lại
  một bản ghi qua chế độ streaming cho kết quả bằng chế độ batch (quyết định trùng 100 %).
- Đo độ trễ trên Pi ở đúng đường suy luận thật (gồm lọc, đặc trưng, chuẩn hóa, model, bỏ phiếu).
- **Định dạng đầu ra:** mỗi quyết định in **một số nguyên 0–5** trên một dòng ra stdout. Các hình thức khác (GPIO,
  màn hình, mạng) chưa cần ở giai đoạn này.
- **An toàn khi lỗi:** không có gói dữ liệu trong 200 ms, kênh bão hòa hoặc bằng phẳng, hoặc xác suất dưới ngưỡng
  thì xuất **5** (không có cử chỉ). Lý do được ghi vào log riêng (stderr), không trộn vào luồng chỉ số. Không được
  tiếp tục xuất cử chỉ cũ như thể vẫn còn đúng.

---

## 10. Quy ước repo

- `firmware/`: code Arduino. `tools/`: công cụ thu dữ liệu (GUI báo hiệu, bộ nhận serial). `emg_pipeline/`: xử lý
  tín hiệu, train, suy luận (DS1 và MyoWare dùng chung code, khác config). `emg_pipeline/reports/`: báo cáo.
- Mọi thay đổi code **PHẢI** giữ test pass: `python -m unittest discover -s tests`.
- Không ghi đè model đang triển khai mà không cập nhật report và README trong cùng commit. README **PHẢI** khớp
  artifact (tên model, số liệu).
- Dữ liệu lớn và model không commit vào git; theo dõi bằng `manifest.csv` + SHA-256.
- Không đưa thông tin cá nhân của người tham gia vào commit, log hay tên file.

---

## 11. Lộ trình và điều kiện hoàn thành

| Giai đoạn | Nội dung | Hoàn thành khi |
|---|---|---|
| G1. Đưa phần cứng vào hoạt động | Firmware Uno, bộ nhận trên Pi, thử trên bàn, cách ly an toàn | Ghi 10 phút liên tục: tần số đo được 1000 ± 1 Hz, mất khung < 0,1 %, không bão hòa |
| G2. Công cụ thu và phiên thử | GUI báo hiệu, ghi cue và metadata, thu thử 2–3 người | Tín hiệu RAW đủ biên độ so với ADC, phổ sạch (50 Hz đã xử lý), dữ liệu đúng định dạng mục 6 |
| G3. Pipeline MyoWare trên dữ liệu thử | Config riêng, loader, baseline 12D + LDA/SVM | Chạy hết mức A trên dữ liệu thử bằng một lệnh |
| G4. Thu dữ liệu chính thức | 20–40 người × 3 phiên | `manifest.csv` đầy đủ, phiên hỏng đã đánh dấu |
| G5. Huấn luyện và so sánh | Mục 7.1–7.2, đánh giá mức A/B/C | Report đủ ba mức, tái lập được |
| G6. Streaming trên Pi | Mục 9 | Test tương đương pass, đo được p95 thời gian xử lý |
| G7. Đánh giá online và viết khóa luận | Mức D, đối chiếu bảng mục tiêu của báo cáo | Đạt hoặc giải thích được mục tiêu đã chốt ở 8.3 |

---

## 12. Quyết định

### Đã chốt
| Nội dung | Quyết định |
|---|---|
| Tín hiệu thu | RAW, 1000 Hz, 3 kênh |
| Bộ cử chỉ | 5 cử chỉ theo báo cáo (chỉ số 0–4) + Rest (5) |
| Số người tham gia | 20–40 người, mỗi người 3 phiên |
| Hình thức xuất | Một số nguyên 0–5 mỗi quyết định, ra stdout |
| Hướng model | Theo báo cáo: 12D + Min-Max + LDA/SVM làm baseline; các mô hình còn lại để so sánh |

### Còn mở
| # | Câu hỏi | Ai chốt |
|---|---|---|
| 1 | Mục tiêu định lượng (độ chính xác, độ trễ) và mức đánh giá áp dụng | GVHD |
| 2 | Có đưa model học sâu (1D-CNN, CNN-LSTM) vào phạm vi triển khai trên Pi hay chỉ so sánh offline | Nhóm + GVHD |
| 3 | Ngưỡng ZC và tham số bỏ phiếu (số cửa sổ, ngưỡng xác suất) | Chọn trên tập validation |
| 4 | Lịch thu: các phiên cùng ngày hay khác ngày | Nhóm |
