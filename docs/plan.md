# Kế hoạch triển khai (`plan.md`) — Bài 1: Khung thực nghiệm Tóm tắt Video

## Tổng quan lộ trình

| Giai đoạn | Mục tiêu chính | Đầu ra cụ thể | Trạng thái |
| :--- | :--- | :--- | :--- |
| **GĐ 0** | Nắm lý thuyết SumMe & TVSum | Hiểu phân đoạn, nhãn, Knapsack 15%, F1/Spearman/Kendall | `[x]` Cơ bản hoàn tất |
| **GĐ 1** | Môi trường, dữ liệu & chạy thử repo gốc | Môi trường Python chạy ổn, có file `.h5` + 1 baseline gốc chạy được | `[x]` |
| **GĐ 2** | Khởi tạo cây thư mục & CLI (Hydra) | Cấu trúc `video_summarization/`, `configs/`, `main.py` | `[x]` |
| **GĐ 3** | Data Module chuẩn hóa & 5-Fold CV | `src/data/` đọc `.h5` theo giao diện chuẩn, chia 5-fold cố định | `[x]` |
| **GĐ 4** | Tích hợp Model Baseline & Factory | `src/models/baseline.py`, `model_factory.py` đổi mô hình qua config | `[x]` |
| **GĐ 5** | Training, Knapsack 15%, Đánh giá & Xuất video | `src/training/`, `src/evaluation/` (F1, Spearman, Kendall, `.mp4`) | `[x]` |
| **GĐ 6** | Lưu trữ tự động & Tổng hợp bảng kết quả | `outputs/.../run_xxx/` đủ 5 file + script gom bảng CSV/MD | `[x]` |
| **GĐ 7** | Chạy thí nghiệm kiểm chứng & Viết `README.md` | Pass đủ 4 tiêu chí nghiệm thu, có tài liệu cài đặt & mở rộng | `[x]` |

---

## Chi tiết từng giai đoạn

### Giai đoạn 1: Chuẩn bị môi trường, dữ liệu và chạy thử Baseline gốc
*Mục tiêu: Đảm bảo chạy thông được 1 mô hình có sẵn trước khi đóng gói vào khung mới.*

1. **Thiết lập môi trường Python:**
   - Tạo môi trường ảo (`conda` hoặc `venv`, Python 3.9–3.11).
   - Cài các thư viện cốt lõi: `torch`, `numpy`, `scipy`, `h5py`, `hydra-core`, `omegaconf`, `pyyaml`, `opencv-python` (hoặc `moviepy`/`ffmpeg` để cắt ghép xuất video tóm tắt).
2. **Tải dữ liệu (làm trước 1 bộ — khuyến nghị `TVSum`):**
   - Tải file đặc trưng trích xuất sẵn `eccv16_dataset_tvsum_google_pool5.h5` (và `summe` nếu cần mở rộng sau) đặt vào `datasets/tvsum/`.
   - Tải thêm ít nhất **1–2 video gốc `.mp4`** của TVSum (từ repo `yalesong/tvsum`) để phục vụ bước kiểm tra xuất video tóm tắt đầu ra.
3. **Chọn và chạy thử 1 repo Baseline GitHub:**
   - Ưu tiên mã nguồn PyTorch gọn, ít phụ thuộc cũ: **VASNet** hoặc **DR-DSN** (`pytorch-vsumm-reinforce`).
   - Chạy thử bản gốc của repo trên TVSum để xác nhận ra được điểm F1 hợp lý.
   - *Nguyên tắc thoát hiểm:* Nếu một repo lỗi môi trường/thư viện quá cũ và mất hơn 1 buổi chưa chạy được → **đổi ngay sang repo khác**.

**Tiêu chí xong GĐ 1:** Có file `.h5`, chạy được ít nhất 1 baseline gốc và biết rõ kiến trúc mạng + hàm loss của nó.

---

### Giai đoạn 2: Khởi tạo cấu trúc dự án và CLI điều khiển (Hydra)
*Mục tiêu: Dựng bộ khung chuẩn mô-đun và đảm bảo CLI điều khiển toàn bộ cấu hình.*

1. **Tạo cây thư mục chuẩn:**
   ```text
   video_summarization/
   ├── configs/
   │   ├── default.yaml
   │   ├── dataset/ (tvsum.yaml, summe.yaml)
   │   └── model/   (baseline.yaml, ...)
   ├── datasets/    (tvsum/, summe/)
   ├── src/
   │   ├── data/        (dataset.py, preprocessing.py)
   │   ├── features/    (visual_encoder.py, text_encoder.py)
   │   ├── models/      (baseline.py, model_factory.py)
   │   ├── training/    (trainer.py, losses.py)
   │   ├── evaluation/  (metrics.py, summary.py)
   │   └── utils/       (seed.py, logger.py)
   ├── experiments/
   ├── outputs/
   ├── main.py
   ├── requirements.txt
   └── README.md
   ```
   *(Với `text_encoder.py` hoặc các module chưa dùng ở Bài 1: chỉ cần tạo file khung/placeholder để giữ chỗ mở rộng).*
2. **Viết hệ thống cấu hình YAML + Hydra:**
   - Khai báo đầy đủ tham số trong `configs/`: `dataset`, `model`, `lr`, `batch_size`, `epochs`, `seed`, `budget` (mặc định `0.15`), `num_folds` (`5`), `modality` (`video`).
3. **Viết tiện ích nền (`src/utils/`):**
   - `seed.py`: Cố định seed đồng bộ cho `random`, `numpy`, `torch` (CPU & CUDA).
   - `logger.py`: Ghi song song log ra console và file `log.txt`.

**Tiêu chí xong GĐ 2:** Chạy `python main.py dataset=tvsum model=baseline seed=42` in ra đúng cấu hình đã hợp nhất và ghi đè được tham số từ dòng lệnh (VD: `model.hidden_dim=256`).

---

### Giai đoạn 3: Xây dựng Data Module chuẩn hóa & Giao thức 5-Fold CV
*Mục tiêu: Tách biệt hoàn toàn việc đọc dữ liệu khỏi mô hình, không hard-code kích thước `(T, 1024)`.*

1. **Đọc file `.h5` (`src/data/dataset.py`):**
   - Đọc đặc trưng thị giác (`features`), nhãn người dùng (`user_summary`, `gtscore`), biên phân đoạn (`change_points`), độ dài video (`n_frames`, `picks`).
2. **Chuẩn hóa giao diện đầu ra cho mỗi mẫu video:**
   - Trả về dictionary chuẩn:
     ```python
     {
         "video_id": str,
         "visual_features": Tensor,     # [T, D_v] (không fix cứng D_v=1024)
         "text_features": None,         # Chừa sẵn cho VIDEO-TEXT sau này
         "segment_metadata": {
             "change_points": ndarray,  # Biên các shot
             "n_frames": int,
             "n_frame_per_seg": ndarray,
             "picks": ndarray,
         },
         "targets": {
             "gtscore": Tensor,
             "user_summary": ndarray,
         }
     }
     ```
3. **Cố định chia 5-Fold Cross-Validation theo video (`src/data/preprocessing.py`):**
   - Tạo hoặc dùng file `splits.json` chuẩn (chia theo video, không chia theo khung hình) gắn với `seed` cố định để mọi mô hình so sánh trên cùng một bộ fold.

**Tiêu chí xong GĐ 3:** Script kiểm tra đọc được 50 video TVSum, trả về đúng cấu trúc chuẩn và chia đủ 5 fold không trùng lặp video giữa train/val.

---

### Giai đoạn 4: Tích hợp Mô hình Baseline & Model Factory
*Mục tiêu: Đóng gói mô hình baseline để có thể thay đổi mô hình mà không sửa Data/Training/Evaluation.*

1. **Định nghĩa giao diện mô hình chung:**
   - Mọi mô hình nhận đầu vào `visual_features` (và tùy chọn `text_features=None`, `segment_metadata=None`), trả về điểm quan trọng dự đoán `scores` kích thước `[T]` trong khoảng `[0, 1]`.
   - Đọc `input_dim` động từ dữ liệu/config thay vì gán cứng `1024`.
2. **Hiện thực `src/models/baseline.py`:**
   - Đưa kiến trúc baseline đã chọn (VD: `VASNet` với Self-Attention hoặc `DR-DSN`) vào đúng chuẩn giao diện trên.
3. **Hiện thực `src/models/model_factory.py`:**
   - Hàm `build_model(cfg)` khởi tạo mô hình dựa trên `cfg.model.name`.
   - Thêm **1 mô hình đối chứng gọn nhẹ** (VD: `simple_mlp` hoặc `bilstm` 2 lớp) để trực tiếp kiểm chứng tiêu chí *"thay mô hình khác mà không sửa pipeline"*.

**Tiêu chí xong GĐ 4:** Đổi `model=baseline` sang `model=simple_mlp` qua CLI chạy qua bước forward thành công, trả về tensor `[T]` hợp lệ.

---

### Giai đoạn 5: Xây dựng Training, Knapsack 15%, Đánh giá & Xuất Video Tóm Tắt
*Mục tiêu: Hoàn thiện trọn vẹn luồng Huấn luyện → Tạo summary → Chấm điểm → Xuất video `.mp4`.*

1. **Vòng lặp huấn luyện (`src/training/trainer.py`, `losses.py`):**
   - Cài đặt hàm loss tương ứng với baseline (VD: MSE Loss cho VASNet hoặc Reward Loss cho DR-DSN).
   - Chạy huấn luyện qua 5 fold, đo thời gian huấn luyện, thời gian suy luận và đếm số lượng tham số mô hình.
   - Lưu trọng số tốt nhất vào `checkpoint.pth`.
2. **Tạo tóm tắt (`src/evaluation/summary.py`):**
   - Nội suy điểm khung hình được lấy mẫu (`picks`) về toàn bộ khung hình gốc, tính điểm trung bình cho từng phân đoạn (shot).
   - Cài đặt (hoặc kế thừa) thuật toán **0/1 Knapsack** theo ngân sách `cfg.budget` (mặc định `0.15` = 15% độ dài video) để tạo vector nhị phân `machine_summary`.
   - Viết hàm cắt ghép video gốc theo các phân đoạn được chọn để xuất ra **video tóm tắt `.mp4`** (dùng `opencv-python` hoặc `ffmpeg`).
3. **Tính độ đo đánh giá (`src/evaluation/metrics.py`):**
   - **F1-score:** So sánh `machine_summary` với `user_summary` (trung bình trên TVSum, max hoặc trung bình trên SumMe theo chuẩn bài báo).
   - **Spearman ($\rho$) và Kendall ($\tau$):** Dùng `scipy.stats.spearmanr` và `kendalltau` giữa điểm dự đoán và điểm người xem chấm.

**Tiêu chí xong GĐ 5:** Chạy xong 5 fold trên TVSum, ra đủ 3 chỉ số (`F1`, `Spearman`, `Kendall`) và xuất xem được ít nhất 1 file video tóm tắt `.mp4`.

---

### Giai đoạn 6: Quản lý lưu trữ tự động & Tổng hợp kết quả
*Mục tiêu: Tự động hóa hoàn toàn khâu lưu kết quả từng lần chạy và tổng hợp bảng so sánh.*

1. **Tự động tạo thư mục riêng cho mỗi lần chạy:**
   - Định dạng: `outputs/<dataset>/<model>/run_001/`, tự tăng `run_002`, `run_003`... (không bao giờ ghi đè lần chạy cũ).
   - Lưu đủ 5 tệp bắt buộc (kèm video tóm tắt nếu bật cờ xuất video):
     - `config.yaml`: Toàn bộ cấu hình thực nghiệm.
     - `metrics.json`: F1, Spearman, Kendall (từng fold & trung bình), thời gian train/inference, số tham số.
     - `predictions.npy`: Mảng điểm dự đoán để phân tích sau này.
     - `checkpoint.pth`: Trọng số mô hình.
     - `log.txt`: Toàn bộ nhật ký chạy.
2. **Script tổng hợp kết quả (`experiments/summarize_results.py`):**
   - Quét toàn bộ `outputs/*/*/run_*/metrics.json` và `config.yaml`.
   - Xuất tự động ra file bảng `outputs/summary_table.csv` và `outputs/summary_table.md` theo đúng cột: `Model | Dataset | F1 | Spearman | Kendall`.

**Tiêu chí xong GĐ 6:** Chạy 2 lần liên tiếp tạo ra `run_001` và `run_002` tách biệt; chạy script tổng hợp sinh ra bảng Markdown/CSV chính xác.

---

### Giai đoạn 7: Chạy thí nghiệm kiểm chứng & Hoàn thiện tài liệu
*Mục tiêu: Xác minh đạt 100% tiêu chí nghiệm thu của Bài 1.*

1. **Chạy bộ thí nghiệm kiểm chứng qua CLI (không sửa code):**
   - **Thí nghiệm 1 (Baseline chuẩn):**
     ```bash
     python main.py dataset=tvsum model=baseline seed=42
     ```
   - **Thí nghiệm 2 (Đổi siêu tham số qua CLI):**
     ```bash
     python main.py dataset=tvsum model=baseline model.hidden_dim=256 training.lr=0.0005 seed=42
     ```
   - **Thí nghiệm 3 (Thay mô hình khác qua CLI — kiểm chứng tính mô-đun):**
     ```bash
     python main.py dataset=tvsum model=simple_mlp seed=42
     ```
2. **Xuất bảng tổng hợp kết quả cuối cùng** từ 3 lần chạy trên.
3. **Hoàn thiện `requirements.txt` và `README.md`:**
   - Hướng dẫn cài đặt môi trường & tải dữ liệu.
   - Danh sách các lệnh CLI mẫu để chạy huấn luyện, đánh giá, xuất video tóm tắt và tổng hợp bảng.
   - Hướng dẫn từng bước **cách thêm một mô hình mới** (tạo file trong `src/models/`, đăng ký vào `model_factory.py`, thêm file YAML trong `configs/model/`).

---

## Checklist nghiệm thu cuối cùng
- [x] Baseline VIDEO chạy thành công trên TVSum (hoặc SumMe) và xuất được video tóm tắt `.mp4`.
- [x] Chạy được ít nhất 2 cấu hình khác nhau chỉ bằng tham số CLI, không sửa code.
- [x] Mỗi lần chạy tự tạo thư mục `run_xxx/` riêng với đủ `config.yaml`, `metrics.json`, `predictions.npy`, `checkpoint.pth`, `log.txt`.
- [x] Đổi được mô hình dự đoán điểm khác qua `model_factory.py` mà không sửa luồng Data/Evaluation.
- [x] Có bảng tổng hợp tự động (`F1`, `Spearman`, `Kendall`) và `README.md` đầy đủ.
