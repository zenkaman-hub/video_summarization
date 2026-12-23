# HANDOVER REPORT — VIDEO SUMMARIZATION FRAMEWORK

## 1. Tổng quan

Dự án đã hoàn thành việc xây dựng khung thực nghiệm tóm tắt video dạng mô-đun bằng **PyTorch** và **Hydra CLI** theo phạm vi **Bài 1** (`docs/project1.md`). Khung chương trình tích hợp mô hình baseline thị giác **VASNet** cùng mô hình đối chứng **SimpleMLP**, hỗ trợ **5-Fold Cross-Validation** (5-Fold CV) cố định theo video, chọn phân đoạn tóm tắt bằng thuật toán **0/1 Knapsack (15%)**, xuất video tóm tắt `.mp4`, quản lý kết quả tự động theo từng lần chạy và mở sẵn giao diện cho hướng **VIDEO-TEXT**.

- **Repository:** [zenkaman-hub/video_summarization](https://github.com/zenkaman-hub/video_summarization)
- **Hướng dẫn cài đặt, tải dữ liệu và sử dụng CLI đầy đủ:** xem [`README.md`](README.md)

---

## 2. Trạng thái thực hiện

| Hạng mục | Trạng thái | Ghi chú |
| :--- | :--- | :--- |
| Pipeline đọc & chuẩn hóa dữ liệu (`src/data/`) | Hoàn thành | Đã kiểm chứng trên cả TVSum (50 video) và SumMe (25 video) |
| Chia 5-Fold CV cố định theo video (`splits.json`) | Hoàn thành | Tự sinh/tái sử dụng theo `seed` và `evaluation.folds`, tránh rò rỉ dữ liệu |
| Giao diện cấu hình & CLI bằng Hydra (`configs/`, `main.py`) | Hoàn thành | Hỗ trợ đổi dataset, model, siêu tham số, `--help` và `--multirun` không cần sửa code |
| Tích hợp VASNet & SimpleMLP (`src/models/`) | Hoàn thành | Đăng ký qua `model_factory.py` (`@register_model`), hỗ trợ `input_dim`/`hidden_dim` động |
| Huấn luyện & đánh giá (`src/training/`, `src/evaluation/`) | Hoàn thành | `MSELoss` + `Adam`, tính `F1`, `Precision`, `Recall`, `Spearman`, `Kendall`, đo thời gian train/infer |
| Xuất video tóm tắt `.mp4` (0/1 Knapsack 15%) | Hoàn thành | Đã kiểm chứng và xuất thành công 3 video mẫu trên TVSum |
| Lưu artifacts theo từng run & tổng hợp kết quả | Hoàn thành | Lưu riêng tại `outputs/<dataset>/<model>/run_xxx/`; tổng hợp CSV & Markdown qua `experiments/summarize_results.py` |
| Thực nghiệm kiểm chứng trên SumMe | Hoàn thành | Đã chạy kiểm chứng `VASNet` (5-Fold CV, 40 epochs, `seed=42`, `F1=0.4656`, không xuất `.mp4`) |

**Đối chiếu checklist nghiệm thu Bài 1 (`docs/project1.md`):**
- [x] Chạy được baseline (`VASNet`) trên ít nhất 1 bộ dữ liệu (**TVSum**) và xuất được video tóm tắt `.mp4`.
- [x] Chạy được từ 2 cấu hình khác nhau qua tham số Hydra CLI mà không sửa mã nguồn.
- [x] Tự động tạo thư mục riêng `run_xxx/` lưu cấu hình, kết quả, dự đoán, checkpoint và log cho từng lần chạy.
- [x] Thay thế được mô hình dự đoán (`VASNet` ↔ `SimpleMLP`) qua `model_factory.py` mà không sửa luồng Data/Evaluation.

---

## 3. Tóm tắt triển khai kỹ thuật

- **Data & Splits:** `VideoSummarizationDataset` đọc đặc trưng và nhãn trực tiếp từ `.h5`, tự động xác định `feature_dim` và chừa sẵn `text_features=None` cho nhánh **VIDEO-TEXT**. `load_or_create_splits` bảo đảm các mô hình dùng chung bộ chia 5-Fold theo video khi cùng `seed`.
- **Models:** `VASNet` (kế thừa từ `ok1zjf/VASNet`, nâng cấp chiều động) đóng vai trò baseline (`configs/model/baseline.yaml`, `name: vasnet`); `SimpleMLP` đóng vai trò mô hình đối chứng (`configs/model/simple_mlp.yaml`).
- **Training & Evaluation:** Mỗi fold huấn luyện độc lập và lưu checkpoint tại epoch đạt `F1` cao nhất trên tập test của fold đó. Tóm tắt nhị phân được chọn bằng quy hoạch động **0/1 Knapsack** tối ưu trên NumPy với ngân sách `15%`.
- **Experiment Tracking:** Mỗi lần chạy tạo thư mục mới `outputs/<dataset>/<model>/run_xxx/` (không ghi đè) chứa `config.yaml`, `metrics.json`, `predictions.npy`, `checkpoint.pth`, `log.txt` và thư mục tùy chọn `summaries/*.mp4`.

---

## 4. Môi trường và kết quả đã kiểm chứng

- **Dataset báo cáo:** TVSum (50 video, GoogLeNet 1024-D, `eval_metric=avg`) và SumMe (25 video, GoogLeNet 1024-D, `eval_metric=max`).
- **Quy trình:** 5-Fold Cross-Validation cố định theo video, `40 epochs/fold`, `seed=42`, ngân sách tóm tắt `15%`.
- **Phần cứng & môi trường:** NVIDIA GeForce RTX 2050, CUDA 12.4.

### 4.1. Các cấu hình tiêu biểu

| Dataset | Model | Cấu hình (`seed=42`, 40 epochs) | F1 | Spearman ($\rho$) | Kendall ($\tau$) | Params | Train (s)* | Infer (ms/vid) |
| :--- | :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| `tvsum` | `simple_mlp` | `H=256, lr=5e-5` | **0.5870** | 0.3804 | 0.2643 | 263,169 | 23.71 | 0.742 |
| `tvsum` | `vasnet` | `H=1024, lr=5e-5` | **0.5959** | 0.4608 | 0.3224 | 5,249,025 | 100.71 | 2.926 |
| `tvsum` | `vasnet` | `H=256, lr=5e-4` | **0.6072** | **0.4660** | **0.3250** | 1,313,793 | 44.91 | 1.376 |
| `summe` | `vasnet` | `H=1024, lr=5e-5` | **0.4656** | 0.0267 | 0.0200 | 5,249,025 | 40.60 | 1.944 |

*\*`Train (s)` là tổng thời gian huấn luyện cộng dồn của cả 5 fold (`total_train_time_sec`); các chỉ số `F1`, `Spearman`, `Kendall` là giá trị trung bình trên 5 fold. Chi tiết đầy đủ xem thêm tại mục Experimental Results trong [`README.md`](README.md).*

- **Nhận xét:**
  - Trên **TVSum**, trong các cấu hình đã thử nghiệm ở bảng trên, `vasnet` (`H=1024, lr=5e-5`) ghi nhận mức cao hơn `simple_mlp` (`H=256, lr=5e-5`) ở cả 3 chỉ số: `F1` (`+0.0089`), `Spearman` (`+0.0804`) và `Kendall` (`+0.0581`). Tuy nhiên, do `hidden_dim` (và ở cấu hình thứ 3 có cả `lr`) khác nhau, đây là so sánh giữa các cấu hình thực nghiệm đã chọn, chưa cô lập riêng ảnh hưởng của kiến trúc mô hình.
  - Trên **SumMe**, pipeline chạy thông suốt 5-Fold CV (`F1=0.4656 ± 0.0377`), xác nhận khả năng chuyển đổi dataset trực tiếp qua Hydra CLI (`dataset=summe`) không cần sửa mã nguồn.

### 4.2. Minh chứng xuất video tóm tắt `.mp4`

Trên TVSum, pipeline đã xuất thành công 3 video tóm tắt từ 3 video gốc mẫu trong `datasets/tvsum/videos/` (đối chiếu từ `outputs/tvsum/vasnet/run_003/metrics.json`):
- `video_1` (`AwmHb44_ouw.mp4`): `353.59s → 52.79s` (`14.93%`)
- `video_2` (`98MoyGZKHXc.mp4`): `187.52s → 28.04s` (`14.95%`)
- `video_5` (`XzYM3PfTM4w.mp4`): `111.01s → 14.38s` (`12.95%`)

![So sánh khung hình đại diện giữa video gốc và video tóm tắt VASNet trên TVSum video_1](assets/images/handover/original-vs-summary.png)

*Hình 1: So sánh 4 khung hình đại diện trích xuất trực tiếp từ video gốc `datasets/tvsum/videos/AwmHb44_ouw.mp4` (353.6s) và video tóm tắt `.mp4` sinh bởi `VASNet` trong `outputs/tvsum/vasnet/run_003` (52.8s, 14.9% thời lượng gốc, `H=256, lr=5e-4, seed=42`).*

---

## 5. Tài nguyên bàn giao & Lưu ý kỹ thuật

### 5.1. Vị trí tài nguyên
- **Source code:** [GitHub Repository](https://github.com/zenkaman-hub/video_summarization)
- **Hướng dẫn sử dụng:** [`README.md`](README.md)
- **Dataset (`datasets/`):** [Google Drive — TVSum & SumMe](https://drive.google.com/drive/folders/1mEXReMUd9Smxoz5utSR2e_gOh04GawjM?usp=drive_link)
- **Kết quả & video tóm tắt (`outputs/`):** [Google Drive — Outputs & MP4](https://drive.google.com/drive/folders/1UCY_HcSDLjZYPZ2cgELw0xlrtwAELDUp?usp=sharing)
- **Google Drive chung của dự án:** [Thư mục dự án](https://drive.google.com/drive/folders/1gkC6bVA2Pzj6hWclJaq87SPlR8WAhgaV?usp=sharing)

### 5.2. Lưu ý và giới hạn hiện tại
- **Phạm vi dữ liệu đã chạy:** Đã chạy kiểm chứng trên cả **TVSum** (nhiều cấu hình `VASNet` và `SimpleMLP`) và **SumMe** (`VASNet` baseline).
- **Xuất video `.mp4`:** Chỉ xuất cho các video có tệp gốc tương ứng trong `video_dir` (hiện có 3 video mẫu cho TVSum; SumMe chưa kèm video gốc nên chạy với `evaluation.export_video=false`).
- **Quản lý tên cấu hình:** Khi chạy CLI dùng `model=baseline` (`configs/model/baseline.yaml`), kết quả lưu dưới tên mô hình `vasnet` (`outputs/<dataset>/vasnet/run_xxx/`).
- **Cảnh báo hyperparameter:** Khi tăng đồng thời `hidden_dim=1024` và `lr=0.0005` trên `vasnet` (ví dụ `outputs/tvsum/vasnet/run_004`), mô hình có thể rơi vào trạng thái dự đoán hằng số (`Spearman=0.0000`, `Kendall=0.0000`); script `summarize_results.py` sẽ tự động cảnh báo trường hợp này.

---

## 6. Công việc đề xuất tiếp theo

1. Mở rộng thực nghiệm đa cấu hình và chạy đối chứng `SimpleMLP` trên **SumMe** (`dataset=summe`).
2. Thực hiện so sánh đối chứng `VASNet` và `SimpleMLP` với cùng `hidden_dim` và cùng `lr` để cô lập ảnh hưởng của kiến trúc.
3. Chạy kiểm tra khả năng tái lập kết quả trên môi trường mới từ `config.yaml` và `seed=42` đã lưu.
4. Bổ sung thêm video gốc vào `datasets/tvsum/videos/` (hoặc `datasets/summe/videos/`) nếu cần đánh giá trực quan trên nhiều video hơn.
5. Mở rộng nhánh **VIDEO-TEXT** bằng cách hoàn thiện `src/features/text_encoder.py`, nạp `text_features` trong `src/data/dataset.py` và đăng ký mô hình đa phương thức qua `@register_model`.

---

## 7. Chạy lại thí nghiệm đại diện

```powershell
python main.py dataset=tvsum model=baseline model.hidden_dim=256 train.lr=0.0005 train.epochs=40 evaluation.export_video=true seed=42
python experiments/summarize_results.py
```

Xem [`README.md`](README.md) để biết hướng dẫn cài đặt môi trường, tải dữ liệu, chạy `--multirun`, chạy trên Google Colab và thêm mô hình mới.
