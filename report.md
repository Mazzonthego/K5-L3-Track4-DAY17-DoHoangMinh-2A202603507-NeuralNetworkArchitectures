# Báo cáo Day 17 · K5 L3 · Track 4 — Viết và kiểm thử MLP, CNN
Họ và tên: Đỗ Hoàng Minh

MSSV: 2A202503507

Cấu hình máy: CPU (không GPU), Windows, `torch 2.15.0+cpu`. 

Mọi lượt dùng cùng `n_train = 55.000` ảnh train, 2 epoch (trừ lượt `ep4`), seed 0/1/2. 

Số đo lấy từ `results.csv` do chính mã trong repo sinh ra.

## 1. MLP và CNN: số tham số, độ chính xác, vai trò của kernel dùng chung

| Model | Config | Tham số | val_acc qua 3 seed | test_acc qua 3 seed |
|---|---|---:|---:|---:|
| raw_mlp | default | 50.890 | 95.23 ± 0.41 (%) | 95.83 ± 0.34 (%) |
| cnn | w8-flatten | 9.098 | 98.09 ± 0.16 (%) | 98.48 ± 0.10 (%) |

**Kiến trúc**

- `raw_mlp`: duỗi ảnh thành 784 số rồi nối 784 → 64 → 10, cần 50.890 tham số.
- `cnn`: hai lớp conv 3×3 (kênh 8 rồi 16) rồi flatten 16×7×7 → 10, chỉ 9.098 tham số.
  Ít hơn 5.6 lần, nhưng `val_acc` cao hơn 2.86 điểm phần trăm.

**Vai trò của kernel dùng chung**

Trong `conv2d`, mọi vị trí trên ảnh đều dùng *cùng một* ma trận trọng số: `F.unfold` cắt ảnh thành các cột ô 3×3, rồi `w.reshape(C_out, -1) @ cols`. Hệ quả:

- số tham số không phụ thuộc kích thước ảnh;
- cùng một bộ "dò tìm nét" được áp ở mọi nơi, nên mạng học được đặc trưng dịch bất biến — một nét ở góc hay ở giữa đều được nhận diện giống nhau.

MLP không có tính chất này. Mỗi vị trí pixel là một trọng số riêng, nên tổng số tham số bị kéo theo bởi kích thước ảnh, và mạng phải học lại vị trí từ đầu.

## 2. Xáo pixel ở seed 0

| Model | val_acc ảnh gốc | val_acc ảnh xáo | Chênh lệch (điểm phần trăm) | test_acc gốc | test_acc xáo |
|---|---:|---:|---:|---:|---:|
| raw_mlp | 94.82 | 95.28 | +0.46 | 95.52 | 95.86 |
| cnn | 98.20 | 94.52 | −3.68 | 98.47 | 94.92 |

Lượt `--permute` dùng **một** hoán vị pixel cố định cho cả train, val và test.

- **MLP gần như không đổi** — thậm chí cao hơn 0.46 điểm, tức nằm trong nhiễu seed.
  - MLP không giả định gì về không gian: mỗi pixel chỉ là một tọa độ vào.
  - Vì hoán vị giống nhau ở mọi tập, mạng chỉ cần học một tập trọng số khác là đủ "hoàn tác" hoán vị đó. Độ chính xác về bản chất không đổi.
- **CNN giảm 3.68 điểm** — CNN giả định cục bộ (vị trí trong ảnh).
  - Các cạnh, nét và mối cấu trúc cục bộ bị phá vỡ khi pixel bị xáo, nên đặc trưng mà conv tính được không còn khớp với nét thật.
  - CNN nhạy với *quan hệ không gian giữa các pixel*; MLP nhạy với *tập giá trị pixel*.

## 3. Các thay đổi thử riêng lẻ ở seed 0

Ngưỡng theo rubric: `val_acc` của CNN gốc ở seed 0 là 0.982, nên giữ các cấu hình có `val_acc ≥ 0.977`.

| Model | Config | val_acc | val_shift4 | params | p95_ms | train_s | Đạt ngưỡng? |
|---|---|---:|---:|---:|---:|---:|---:|
| cnn | w8-flatten (gốc) | 0.9820 | 0.6126 | 9.098 | 0.441 | 24.0 | — |
| cnn | w8-flatten-aug2 | 0.9800 | **0.9088** | 9.098 | 0.318 | 24.8 | Có |
| cnn | w8-flatten-bn | 0.9816 | 0.6386 | 9.146 | 0.440 | 27.4 | Có |
| cnn | w8-flatten-drop0.2 | 0.9814 | 0.6200 | 9.098 | 0.345 | 25.8 | Có |
| cnn | w8-flatten-ep4 | 0.9868 | 0.6164 | 9.098 | 0.433 | 47.7 | Có |
| cnn | w8-gap | 0.6622 | 0.6484 | 1.418 | 0.433 | 24.8 | Không |
| cnn | w16-flatten | 0.9870 | 0.6880 | 20.490 | 1.075 | 65.3 | Có |
| cnn_attn | default | 0.9792 | 0.8840 | 15.306 | 0.746 | 32.5 | Có |
| lstm | default | 0.9682 | 0.4762 | 24.714 | 0.960 | 13.9 | Không |
| cnn | w16-flatten-aug2 (ghép 2 thay đổi) | 0.9860 | **0.9382** | 20.490 | 0.484 | 50.9 | Có |

**Nhận xét theo từng thay đổi**

- **Augmentation (`--augment 2`) là thay đổi đáng giá nhất.**
  - Mỗi ảnh train được dịch ngẫu nhiên trong khoảng ±2 pixel, phần trống tô bằng màu nền. Mô hình thấy chữ số lệch ngay trong lúc train.
  - `val_shift4` nhảy từ 0.6126 lên 0.9088 (+29.6 điểm), trong khi `val_acc` chỉ giảm 0.2 điểm và tham số không đổi.
  - Độ dịch phải khác nhau theo ảnh. Dịch giống nhau cho cả batch chỉ tạo ra một "phiên bản" lệch; mẫu ngẫu nhiên theo ảnh thì tạo ra một họ lệch nhỏ phủ đều không gian biến dịch.
- **`head gap` rất rẻ nhưng hỏng**: lấy trung bình theo không gian xoá mất vị trí của đặc trưng. Chỉ còn 1.418 tham số, nhưng `val_acc` rơi còn 0.6622. Đây là minh hoạ rõ "rẻ mà mất thông tin vị trí".
- **BatchNorm, dropout, train lâu hơn** gần như không đổi `val_shift4` (0.62–0.64). Chúng chuẩn hoá/regularize tín hiệu nhưng không dạy mô hình chịu được dịch ảnh.
- **`w16-flatten`** tăng `val_acc` (0.9870) và `val_shift4` (0.6880), nhưng phải trả gấp đôi tham số (20.490) và gần gấp đôi thời gian train (65.3 s so với 24.0 s).
- **Kiến trúc khác CNN**:
  - `lstm` (đọc 28 hàng, trả lời sau hàng cuối): `val_acc` 0.9682, `val_shift4` 0.4762 — thấp hơn CNN gốc và dưới ngưỡng. Đổi lại là 24.714 tham số và 0.960 ms p95. Trạng thái hồi quy quên vị trí ngang nên dịch ảnh làm sai lệch trạng thái cuối.
  - `cnn_attn` (conv stem + 1 block self-attention): `val_acc` 0.9792, `val_shift4` 0.8840. Self-attention cho phép mô hình tự gom thông tin ở các vị trí xa nhau nên chịu dịch khá tốt, đổi lại 15.306 tham số và độ trễ cao hơn (p95 0.746 ms).

## 4. Cấu hình đề xuất

**Đề xuất: `cnn`, config `w16-flatten-aug2` (tức `--width 16 --augment 2`).**

- *Lý do chọn (theo tập val, seed 0):* trong các cấu hình đạt ngưỡng `val_acc ≥ 0.977`, cấu hình này có `val_shift4` cao nhất — 0.9382, so với 0.9088 của `w8-flatten-aug2`, 0.8840 của `cnn_attn` và 0.6880 của `w16-flatten`. `val_acc` = 0.9860 còn cao hơn CNN gốc.
  - Đây là lượt ghép của hai thay đổi đã đo riêng lẻ (`w16-flatten` và `w8-flatten-aug2`), đúng quy trình rubric cho phép.
- *Lựa chọn rẻ hơn:* nếu cần nhẹ hơn, `cnn w8-flatten-aug2` dùng 9.098 tham số (bằng CNN gốc), train 24.8 s. `val_shift4` trung bình 90.02 ± 0.76 (%) — chỉ kém 2.4 điểm `val_shift4` so với bản `w16`.

**Số đo qua ba seed (trung bình ± độ lệch chuẩn)**

| Cấu hình | val_acc (%) | val_shift4 (%) | test_acc (%) | shift4_acc trên test (%) | params | p95_ms | train_s |
|---|---:|---:|---:|---:|---:|---:|---:|
| cnn w8-flatten (gốc) | 98.09 ± 0.16 | 60.55 ± 1.12 | 98.48 ± 0.10 | 63.06 ± 1.25 | 9.098 | 0.385 | 24.3 |
| **cnn w16-flatten-aug2 (chọn)** | **98.63 ± 0.15** | **92.45 ± 1.54** | **98.89 ± 0.05** | **93.04 ± 1.84** | 20.490 | 0.484 | 50.3 |
| cnn w8-flatten-aug2 (rẻ hơn) | 97.91 ± 0.09 | 90.02 ± 0.76 | 98.51 ± 0.07 | 90.99 ± 0.64 | 9.098 | 0.402 | 24.4 |

**So cùng seed**

- `val_acc` của cấu hình chọn không thấp hơn CNN gốc (98.63 so với 98.09) và `val_shift4` cao hơn 31.9 điểm.
- Mức chênh lệch 31.9 điểm lớn hơn khoảng 20 lần so với độ lệch chuẩn qua ba seed của `val_shift4` (1.54 điểm).
  - Vì vậy, kết luận "chịu dịch tốt hơn" là có cơ sở chứ không chỉ là nhiễu seed.

**Đánh đổi**

| Chỉ số | CNN gốc | w16-flatten-aug2 (chọn) | Đánh đổi |
|---|---:|---:|---|
| params | 9.098 | 20.490 | tăng 2.25 lần |
| train_s | 24.3 | 50.3 | tăng 2.07 lần |
| p95_ms (trung vị qua ba seed) | 0.385 | 0.484 | độ trễ dự đoán tăng, vẫn rất nhỏ |
| p50_ms (trung vị qua ba seed) | 0.305 | 0.413 | độ trễ dự đoán tăng, vẫn rất nhỏ |

Vì độ trễ tính bằng mili giây, mô hình vẫn dùng được trên thiết bị biên.

## 5. Bonus · Diffusion (200 / 20 / 5 lần gọi mạng)

U-Net tí hon (349.633 tham số, có self-attention) được huấn luyện 3 epoch trên cùng 55.000 ảnh train, mất 1.192,5 s trên CPU. Mẫu được lấy bằng cùng một sampler DDIM (`eta = 1`) và cùng seed 0, chỉ khác số lần gọi mạng. Số đo lấy từ `diffusion.csv`:

| Lần gọi mạng | Thời gian sinh 64 ảnh (s) | ms / lần gọi | Ảnh |
|---:|---:|---:|---|
| 200 | 28,70 | 143,5 | `samples_200.png` — chữ số rõ nét, cân đối, nhiều mẫu đúng hình dạng |
| 20 | 3,23 | 161,7 | `samples_20.png` — vẫn nhận ra được chữ số nhưng nét mờ và méo hơn |
| 5 | 0,79 | 158,0 | `samples_5.png` — chỉ còn là nét tương đối, nhiều mẫu không đọc được |

**Vì sao thời gian tỉ lệ với số lần gọi mạng**

200 : 20 : 5 → 28,70 : 3,23 : 0,79 giây — giảm ~36 lần khi bỏ 180 lần gọi. Lý do: mỗi bước lấy mẫu đều tốn đúng một lượt chạy U-Net, và không có bước nào rẻ hơn bước trước.

Mỗi lần gọi tốn 143–162 ms cho cả batch 64, tức ~2,2–2,5 ms mỗi ảnh. So với CNN đề xuất chỉ 0,484 ms/ảnh, U-Net nặng hơn khoảng 5 lần. Nên giảm số bước là cách giảm độ trễ duy nhất khi đã cố định mô hình.

**Vì sao chất lượng ảnh giảm theo số bước**

Mỗi bước lấy mẫu chỉ "bôi" nhiễu một bước về phía ảnh sạch, nên 5 bước không đủ để xoá nhiễu. Ảnh sinh ra còn nhiều nét nhiễu và hình dạng méo, còn 200 bước cho chữ số rõ, cân đối.

Đây là ví dụ điển hình của đánh đổi chất lượng–độ trễ trong DDPM/DDIM: muốn ảnh tốt phải trả nhiều lần gọi mạng, và ảnh chỉ "đủ dùng" ở mức lời gọi cao.

**Rủi ro còn lại**

- **Augmentation chỉ dịch ngang.** Nó dịch ngẫu nhiên trong ±2 pixel và dùng đúng màu nền của nền đen. Mô hình có thể mới chỉ học "dịch ngang" chứ chưa học được biến dịch thật: xoay, cắt, co giãn, viết tay khác nét, hoặc chữ số bị lệch > 2 pixel.
- **`val_shift4` chỉ đo một mức dịch.** Đó là dịch cố định 4 pixel sang phải trên nền MNIST. Độ chính xác cao trên số đo này không bảo đảm độ bền trên dữ liệu ngoài phân phối (ảnh chụp tay, nét viết khác độ dày).
- **Hướng xử lý nếu triển khai thật:** kiểm định lại trên dữ liệu ngoài, và cân nhắc augmentation mạnh hơn (biến dịch hình học đầy đủ) thay vì chỉ dịch.
