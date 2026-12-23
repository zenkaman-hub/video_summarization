# BÁO CÁO KẾT QUẢ THỰC HIỆN — BÀI 1: KHUNG THỰC NGHIỆM TÓM TẮT VIDEO

## 1. Mục tiêu đã hoàn thành
Đã xây dựng hoàn chỉnh **khung thực nghiệm tóm tắt video dạng mô-đun** bằng **PyTorch + Hydra CLI**, kế thừa mô hình baseline thị giác **VASNet** (kèm mô hình đối chứng **SimpleMLP**) trên bộ dữ liệu **TVSum** (và chuẩn bị sẵn **SumMe**), chạy tối ưu trên GPU **NVIDIA GeForce RTX 2050 (CUDA 12.4)**.

## 2. Các công việc chính đã thực hiện
1. **Chuẩn hóa dữ liệu & 5-Fold Cross-Validation (`src/data/`):**
   - Tổ chức dữ liệu gọn nhẹ theo chuẩn `datasets/tvsum/` (50 video + 3 video gốc `.mp4`) và `datasets/summe/` (25 video).
   - Chuẩn hóa đầu ra đọc `.h5` (đọc động chiều đặc trưng, không cố định 1024, chừa sẵn `text_features=None` để mở rộng VIDEO–TEXT).
   - Chia cố định **5-Fold theo video** (`splits.json` theo `seed=42`) đảm bảo không rò rỉ dữ liệu giữa train và test.
2. **Xây dựng CLI điều khiển bằng Hydra (`configs/`, `main.py`):**
   - Toàn bộ tham số (`dataset`, `model`, `lr`, `epochs`, `batch_size`, `hidden_dim`, `budget`, `seed`) được quản lý bằng YAML và thay đổi trực tiếp qua dòng lệnh **không cần sửa code** (hỗ trợ cả `--help` và `--multirun`).
3. **Tích hợp mô hình & Model Factory (`src/models/`):**
   - Kế thừa và đóng gói **VASNet** (Self-Attention) từ mã nguồn gốc `ok1zjf/VASNet`, nâng cấp hỗ trợ `input_dim` và `hidden_dim` động.
   - Bổ sung **SimpleMLP** (đối chứng) đăng ký qua `model_factory.py` để kiểm chứng việc đổi mô hình qua CLI mà không sửa luồng Data/Evaluation.
4. **Huấn luyện, Knapsack 15%, Đánh giá & Xuất video `.mp4` (`src/training/`, `src/evaluation/`):**
   - Huấn luyện 5-Fold CV với `MSELoss` + `Adam`, đo thời gian train, tốc độ suy luận (`ms/video`) và số tham số.
   - Cài thuật toán **0/1 Knapsack (ngân sách 15%)** tối ưu bằng NumPy, tính đủ **F1-score**, **Spearman ($\rho$)**, **Kendall ($\tau$)** và cắt ghép xuất thành công **3 video tóm tắt `.mp4`** (13–15% thời lượng gốc).
5. **Lưu trữ tự động & Tài liệu (`src/utils/`, `experiments/`, `README.md`):**
   - Mỗi lần chạy tự tạo thư mục `outputs/<dataset>/<model>/run_xxx/` không ghi đè, lưu đủ 5 tệp: `config.yaml`, `metrics.json`, `predictions.npy`, `checkpoint.pth`, `log.txt`.
   - Script `experiments/summarize_results.py` tự động gom kết quả ra bảng `CSV` & `Markdown`. Hoàn thiện `README.md` (hướng dẫn cài đặt, link Drive tải dữ liệu/outputs và cách thêm mô hình mới).

## 3. Kết quả thực nghiệm (TVSum, 5-Fold CV, 40 epochs/fold, `seed=42`)

| Mô hình | Cấu hình CLI | F1-score | Spearman ($\rho$) | Kendall ($\tau$) | Số tham số | Thời gian train |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: |
| **SimpleMLP** *(đối chứng)* | `model=simple_mlp` (`H=256`) | **58.70%** | 0.3804 | 0.2643 | 263,169 | 23.71s |
| **VASNet** *(baseline chuẩn)* | `model=baseline` (`H=1024, lr=5e-5`) | **59.59%** | 0.4608 | 0.3224 | 5,249,025 | 100.71s |
| **VASNet** *(đổi siêu tham số CLI)* | `model=baseline` (`H=256, lr=5e-4`) | **60.72%** | **0.4660** | **0.3250** | 1,313,793 | 44.91s |

- **Nhận xét:** `VASNet` (có Self-Attention nắm bắt ngữ cảnh toàn cục) vượt rõ rệt `SimpleMLP` ở cả 3 độ đo — đặc biệt **Spearman (+0.085)** và **Kendall (+0.061)**, đạt sát kết quả bài báo gốc (~60% F1 trên TVSum).
- **Video tóm tắt `.mp4` đã xuất thành công:** `video_1` (`353.6s → 52.9s`), `video_2` (`187.5s → 28.0s`), `video_5` (`111.0s → 14.4s`).

## 4. Đánh giá mức độ hoàn thành
- **Đạt 100% (4/4 tiêu chí nghiệm thu của Bài 1):** chạy thành công baseline + xuất `.mp4`, đổi cấu hình qua CLI không sửa code, lưu riêng từng `run_xxx/`, thay đổi mô hình qua `model_factory.py`.
- **Điểm làm vượt mức tối thiểu:** triển khai 2 mô hình (`VASNet` + `SimpleMLP`), chuẩn bị sẵn cả 2 bộ dữ liệu (`TVSum` + `SumMe`), đánh giá đủ 3 chỉ số (`F1`, `Spearman`, `Kendall`), hỗ trợ chạy GPU CUDA và Google Colab.

## 5. Lệnh chạy kiểm chứng nhanh
```bash
python main.py dataset=tvsum model=baseline train.epochs=40 evaluation.export_video=true seed=42
python main.py dataset=tvsum model=baseline model.hidden_dim=256 train.lr=0.0005 train.epochs=40 seed=42
python main.py dataset=tvsum model=simple_mlp train.epochs=40 seed=42
python experiments/summarize_results.py
```
