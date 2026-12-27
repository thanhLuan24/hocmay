# Nhận diện Ngôn ngữ Ký hiệu Tiếng Việt (Hybrid RGB + MediaPipe AI)

Hệ thống nhận diện **100 từ/cụm từ ngôn ngữ ký hiệu tiếng Việt** theo thời gian thực qua camera laptop hoặc từ file video, nâng cấp toàn diện từ mô hình baseline `CRNN` ban đầu lên kiến trúc **Hybrid Ensemble (`ImprovedRGBNet` + `LandmarkBiLSTM` + `PoseAlignedFramer`)**.

---

## 1. Các cải tiến chính so với bản Baseline cũ

### Chẩn đoán nguyên nhân bản cũ đoán sai trên Webcam (`Chiều`, `Ăn`, `Tôi`...)
1. **Lệch tỉ lệ khung hình & khoảng cách đứng:** Video gốc trong `dataset/train` có vai người chiếm khoảng `34%` chiều ngang và nằm ở `y ≈ 53%` chiều cao khung `224×224`. Bản cắt vuông ở giữa màn hình 16:9 trước đây làm cơ thể bị phóng to ~1.5–2 lần hoặc lệch khung, khiến độ chính xác của `CRNN` cũ tụt xuống chỉ còn **15%** khi người đứng xa/thiếu sáng.
2. **Không có trạng thái nghỉ & bấm phím ngay lập tức:** Khi vừa chạm bàn phím nhấn `SPACE`, cánh tay đang vươn về phía trước nên bị ghi luôn vào nửa đầu clip (rất giống động tác `Chiều` / `Mời vào`), hoặc khi ngồi yên cũng bị ép dự đoán ra 1 trong 100 nhãn.
3. **Kiến trúc `CRNN` gốc bị overfit:** Không có Data Augmentation, chỉ lấy trạng thái ẩn cuối cùng `rnn_out[:, -1, :]` (thường là lúc hạ tay nghỉ), `LSTM(num_layers=1, dropout=0.3)` không kích hoạt dropout, và ~8% video tập train có các frame lỗi trắng/đỏ nguyên khung.

### Hệ thống mới giải quyết triệt để qua 3 tầng
1. **Căn khung thông minh & Tự động bắt nhịp tay (`webcam_demo.py`, `sign_models.py`):**
   * **`PoseAlignedFramer`:** Dùng MediaPipe Pose định vị đầu & hai vai theo thời gian thực (làm mượt EMA) để tự động căn/zoom khung `224×224` khớp đúng tỉ lệ tập train (`shoulder_w = 0.34, shoulder_y = 0.53`) dù bạn ngồi gần hay đứng xa camera.
   * **Chế độ Tự động theo tay (`[A]` - Mặc định):** Không cần chạm bàn phím — khi hai tay để nghỉ, màn hình báo *"Đang chờ bạn đưa tay lên..."* (loại bỏ hoàn toàn lỗi đoán bừa `Chiều` / `Ăn`). Ngay khi giơ tay lên vùng ký hiệu, hệ thống tự ghép thêm 4 frame đệm trước đó và ghi đến khi bạn hạ tay xuống rồi trả kết quả.
   * **Đếm ngược 2 giây khi nhấn `[SPACE]`:** Đủ thời gian thu tay từ bàn phím về tư thế chuẩn bị.
   * **Lọc frame lỗi & khử nhiễu muối tiêu (`maybe_denoise_rgb`, `read_clean_video_frames`).**
2. **Mô hình `ImprovedRGBNet` (`final/improved_rgb_model.pth`):**
   * ResNet-18 + Spatial Dropout + **2-layer Bidirectional LSTM** + **Temporal Attention & Max Pooling** (tự động tập trung vào các frame cao trào của ký hiệu thay vì chỉ nhìn frame cuối) + Label Smoothing (`0.10`).
   * Huấn luyện với Data Augmentation mô phỏng webcam (zoom xa/gần `0.68x–1.22x`, co giãn tỉ lệ khung, dịch tâm, đổi sáng/tương phản/cân bằng trắng ấm-lạnh, cắt lệch thời gian).
3. **Mô hình khung xương bất biến nền `LandmarkBiLSTM` (`final/landmark_model.pth`):**
   * Trích xuất **573 đặc trưng/frame** trên 24 frame từ MediaPipe Pose (13 khớp thân trên) + MediaPipe Hands (2 bàn tay × 21 khớp 3D), chuẩn hóa theo tâm vai và bề rộng vai/chiều cao thân, kèm hình dáng cục bộ bàn tay, vector khoảng cách tay–mặt (mũi, miệng, hai tai, ngực), tương tác hai tay và vận tốc chuyển động.
   * **Bất biến 100%** với màu tường, phông nền, màu áo, độ sáng phòng và tỉ lệ màn hình.

---

## 2. Kết quả Thực nghiệm (584 video Validation độc lập, phân tầng 100 lớp)

| Mô hình / Kịch bản | Validation Chuẩn (Acc / Macro F1) | Validation Biến đổi Webcam (Acc / Macro F1) | Stress-test Webcam 16:9 Xa & Tối | Stress-test Webcam 16:9 Gần & Đèn Vàng |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline cũ (Center-crop)** | ~82.7% F1 *(log gốc)* | Suy giảm mạnh khi đổi zoom | 15.0% (3/20) | 85.0% (17/20) |
| **`ImprovedRGBNet` (+ PoseCrop)** | **96.23%** / **92.87%** | **94.18%** / **91.09%** | **95.0%** (19/20) | **95.0%** (19/20) |
| **`LandmarkBiLSTM` (Khung xương)** | **96.58%** / **94.34%** | **96.58%** / **94.34%** | 70.0% (14/20) | 90.0% (18/20) |
| **`HYBRID ENSEMBLE` (Mặc định)** | **96.92%** / **94.79%** | **96.58%** / **94.26%** | **95.0%** (19/20) | **100.0%** (20/20) |

---

## 3. Hướng dẫn Chạy Giao tiếp bằng Camera Laptop

Mở PowerShell tại thư mục dự án (môi trường đã được cài sẵn `PyTorch 2.14.1+cu130` cho GPU **RTX 4050** và `MediaPipe 1.5.0`):

```powershell
python webcam_demo.py
```
*(Nếu lệnh `python` gọi nhầm alias Microsoft Store, chạy trực tiếp: `& "C:\Users\probu\AppData\Local\Python\pythoncore-3.14-64\python.exe" webcam_demo.py`)*

### Phím tắt trong cửa sổ Camera
| Phím | Chức năng |
| :---: | :--- |
| **`A`** | **Chế độ Tự động theo tay (Mặc định):** Ngồi/đứng cách ~0.8–1.2m, đưa tay lên làm ký hiệu rồi hạ tay xuống để máy tự nhận diện. |
| **`SPACE`** | **Đếm ngược 2 giây** rồi ghi đúng 1 động tác (~2.3 giây) và khóa kết quả trên màn hình. |
| **`R`** | **Chế độ Liên tục** (chỉ dự đoán khi phát hiện tay đang giơ lên, làm mượt xác suất bằng EMA). |
| **`1` / `2` / `3` / `4`** | Đổi model trực tiếp: `1` = **Hybrid** (mặc định), `2` = **Landmark** (thuần khung xương), `3` = **Improved RGB**, `4` = **Baseline cũ**. |
| **`M`** | Bật/tắt lật gương hình ảnh hiển thị trên màn hình (mặc định Bật cho dễ nhìn). |
| **`F`** | Bật/tắt đảo ngược trái/phải đầu vào mô hình (hữu ích nếu bạn làm ngược tay thuận so với video mẫu). |
| **`S`** | Ẩn/hiện đường vẽ khung xương bàn tay & vai. |
| **`Q` / `Esc`** | Thoát chương trình. |

### Kiểm tra nhanh trên file video bất kỳ
```powershell
python webcam_demo.py --video dataset/public_test/223088.mp4
python webcam_demo.py --self-test
```

---

## 4. Cấu trúc File trong Dự án
* `sign_models.py`: Định nghĩa chung các kiến trúc (`ImprovedRGBNet`, `LandmarkBiLSTM`, `BaselineCRNN`), `PoseAlignedFramer`, `MediaPipeExtractor` và bộ đọc/lọc nhiễu video.
* `webcam_demo.py`: Ứng dụng nhận diện qua camera thời gian thực tích hợp Hybrid AI + giao diện tiếng Việt.
* `train_improved_rgb.py`: Script huấn luyện `ImprovedRGBNet` có cache RAM tốc độ cao + đánh giá độ bền webcam.
* `train_landmark_model.py`: Script trích xuất khung xương MediaPipe và huấn luyện `LandmarkBiLSTM` + đánh giá Hybrid Ensemble.
* `improved_baseline.ipynb`: Notebook tự chứa (self-contained) sẵn sàng upload lên Google Colab hoặc Kaggle nếu cần train lại trên cloud.
* `assets/`: Chứa gói model MediaPipe offline (`hand_landmarker.task`, `pose_landmarker_lite.task`).
* `final/`:
  * `improved_rgb_model.pth`: Trọng số `ImprovedRGBNet` đã huấn luyện (`96.23% Acc`).
  * `landmark_model.pth`: Trọng số `LandmarkBiLSTM` đã huấn luyện (`96.58% Acc`).
  * `best_model.pth`: Trọng số `BaselineCRNN` cũ.
  * `split_indices.json`, `improved_rgb_metrics.json`, `landmark_and_hybrid_metrics.json`: Cấu hình chia tập phân tầng và log điểm số chi tiết.
