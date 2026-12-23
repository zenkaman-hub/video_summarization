# Video Summarization Experimental Framework

Khung thực nghiệm tóm tắt video dạng mô-đun (PyTorch + Hydra CLI), triển khai mô hình baseline thị giác (**VASNet**) cùng mô hình đối chứng (**SimpleMLP**) trên **TVSum** và **SumMe**, hỗ trợ 5-Fold Cross-Validation cố định theo video, thuật toán **0/1 Knapsack (15%)**, xuất video tóm tắt `.mp4`, quản lý kết quả tự động theo từng lần chạy (`run_xxx/`) và sẵn sàng mở rộng sang đa phương thức **VIDEO–TEXT**.

---

## 1. Cấu trúc dự án

```text
VideoSumary/
├── configs/
│   ├── default.yaml               # Cấu hình gốc Hydra (train, evaluation, seed, device)
│   ├── dataset/
│   │   ├── tvsum.yaml             # Cấu hình TVSum (eval_metric: avg)
│   │   └── summe.yaml             # Cấu hình SumMe (eval_metric: max)
│   └── model/
│       ├── baseline.yaml          # Cấu hình VASNet (Self-Attention)
│       └── simple_mlp.yaml        # Cấu hình SimpleMLP (mô hình đối chứng)
├── datasets/
│   ├── tvsum/
│   │   ├── eccv16_dataset_tvsum_google_pool5.h5
│   │   ├── ydata-tvsum50-info.tsv
│   │   ├── splits.json            # 5-fold CV cố định theo video (tự sinh theo seed)
│   │   └── videos/                # Video gốc .mp4 để xuất video tóm tắt
│   └── summe/
│       ├── eccv16_dataset_summe_google_pool5.h5
│       └── splits.json
├── src/
│   ├── data/                      # dataset.py (chuẩn hóa giao diện), preprocessing.py (5-fold CV)
│   ├── features/                  # visual_encoder.py, text_encoder.py (khung mở rộng VIDEO-TEXT)
│   ├── models/                    # baseline.py (VASNet, SimpleMLP), model_factory.py
│   ├── training/                  # trainer.py (5-fold CV), losses.py
│   ├── evaluation/                # metrics.py (F1, Spearman, Kendall), summary.py (Knapsack + MP4)
│   └── utils/                     # seed.py, logger.py, experiment.py (lưu run_xxx/)
├── experiments/
│   └── summarize_results.py       # Gom toàn bộ run_*/metrics.json thành bảng CSV & Markdown
├── outputs/
│   ├── <dataset>/<model>/run_001/ # config.yaml, metrics.json, predictions.npy, checkpoint.pth, log.txt
│   ├── summary_table.csv
│   └── summary_table.md
├── main.py                        # Cổng chạy CLI chính (Hydra)
├── requirements.txt
└── README.md
```

---

## 2. Cài đặt môi trường & Dữ liệu

### 2.1. Tạo môi trường ảo (Python 3.9–3.11)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2.2. Cài đặt thư viện
- **Có GPU NVIDIA (CUDA 12.4 — khuyến nghị):**
  ```powershell
  pip install torch --index-url https://download.pytorch.org/whl/cu124
  pip install -r requirements.txt
  ```
- **Chỉ dùng CPU:**
  ```powershell
  pip install -r requirements.txt
  ```

### 2.3. Tải & chuẩn bị dữ liệu (`datasets/`)
Vì các tệp dữ liệu `.h5` và `.mp4` có dung lượng lớn (vượt giới hạn 100 MB/tệp của GitHub), toàn bộ bộ dữ liệu chuẩn hóa được lưu trên Google Drive:

- **Link Google Drive (`datasets/`):** [Tải bộ dữ liệu TVSum & SumMe](https://drive.google.com/drive/folders/1mEXReMUd9Smxoz5utSR2e_gOh04GawjM?usp=drive_link)

**Cách 1 — Tải thủ công:**
1. Mở link Google Drive ở trên và tải thư mục `datasets/` về máy.
2. Đặt đúng vào thư mục gốc dự án sao cho khớp cấu trúc:
   - `datasets/tvsum/eccv16_dataset_tvsum_google_pool5.h5`
   - `datasets/tvsum/ydata-tvsum50-info.tsv`
   - `datasets/tvsum/videos/*.mp4` *(3 video mẫu phục vụ xuất video tóm tắt)*
   - `datasets/summe/eccv16_dataset_summe_google_pool5.h5`

**Cách 2 — Tải nhanh bằng dòng lệnh (`gdown`, tiện cho máy local & Google Colab):**
```powershell
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1mEXReMUd9Smxoz5utSR2e_gOh04GawjM" -O datasets
```

---

## 3. Hướng dẫn chạy thí nghiệm qua CLI (Hydra)

Xem toàn bộ nhóm cấu hình, tên tham số và giá trị mặc định:
```powershell
python main.py --help
```

### Các lệnh mẫu (không cần sửa code)
```powershell
# 1. Chạy baseline VASNet mặc định trên TVSum (5-fold CV)
python main.py dataset=tvsum model=baseline seed=42

# 2. Chạy VASNet trên TVSum và xuất video tóm tắt .mp4 (15% thời lượng)
python main.py dataset=tvsum model=baseline train.epochs=40 evaluation.export_video=true seed=42

# 3. Ghi đè siêu tham số trực tiếp qua CLI (đổi hidden_dim, lr, batch_size, epochs)
python main.py dataset=tvsum model=baseline model.hidden_dim=256 train.lr=0.0005 train.epochs=40 seed=42

# 4. Thay sang mô hình khác (SimpleMLP) qua CLI mà không sửa pipeline
python main.py dataset=tvsum model=simple_mlp train.epochs=40 seed=42

# 5. Đổi sang bộ dữ liệu SumMe
python main.py dataset=summe model=baseline train.epochs=40 seed=42

# 6. Chạy tự động nhiều cấu hình liên tiếp (--multirun)
python main.py --multirun dataset=tvsum model=baseline train.lr=0.00005,0.0005 model.hidden_dim=256,1024 train.epochs=40 seed=42
```

### Tổng hợp bảng kết quả tự động (CSV & Markdown)
```powershell
python experiments/summarize_results.py
```
Kết quả được xuất ra `outputs/summary_table.csv` và `outputs/summary_table.md`.

### Chạy nhanh trên Google Colab (GPU T4)
1. Tạo Notebook mới trên Google Colab → **Runtime → Change runtime type → T4 GPU**.
2. Chạy lần lượt các lệnh sau trong ô code:
```bash
# 1. Clone dự án từ GitHub
!git clone https://github.com/zenkaman-hub/video_summarization.git
%cd /content/video_summarization

# 2. Cài thêm Hydra & gdown (Colab đã có sẵn PyTorch GPU, NumPy, SciPy, h5py, OpenCV)
!pip install -q hydra-core omegaconf gdown

# 3. Tải bộ dữ liệu datasets/ từ Google Drive
!gdown --folder "https://drive.google.com/drive/folders/1mEXReMUd9Smxoz5utSR2e_gOh04GawjM" -O datasets --continue

# 4. Chạy thí nghiệm 5-fold CV + xuất video tóm tắt .mp4 & tổng hợp bảng
!python main.py dataset=tvsum model=baseline train.epochs=40 evaluation.export_video=true seed=42
!python experiments/summarize_results.py
```
3. *(Tùy chọn)* **Lưu kết quả vĩnh viễn vào Google Drive** (tránh mất khi tắt phiên Colab):
```python
from google.colab import drive
drive.mount('/content/drive')
!python main.py dataset=tvsum model=baseline train.epochs=40 evaluation.export_video=true seed=42 output.root_dir=/content/drive/MyDrive/VideoSumary_outputs
!python experiments/summarize_results.py --output-root /content/drive/MyDrive/VideoSumary_outputs
```

---

## 4. Kết quả thực nghiệm kiểm chứng (TVSum, 5-Fold CV, `seed=42`, RTX 2050)

| Model | Dataset | Run | F1 | Spearman | Kendall | Hidden Dim | LR | Epochs | Params | Train (s) | Infer (ms/vid) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `simple_mlp` | `tvsum` | `run_001` | **0.5870** | 0.3804 | 0.2643 | 256 | 5e-05 | 40 | 263,169 | 23.71 | 0.742 |
| `vasnet` | `tvsum` | `run_001` | **0.5959** | 0.4608 | 0.3224 | 1024 | 5e-05 | 40 | 5,249,025 | 100.71 | 2.926 |
| `vasnet` | `tvsum` | `run_002` | **0.6072** | 0.4660 | 0.3250 | 256 | 0.0005 | 40 | 1,313,793 | 44.91 | 1.376 |

Mỗi thư mục `outputs/<dataset>/<model>/run_xxx/` tự động lưu đủ 5 tệp bắt buộc:
- `config.yaml` — Toàn bộ cấu hình đã hợp nhất.
- `metrics.json` — Kết quả từng fold và trung bình (`F1`, `Precision`, `Recall`, `Spearman`, `Kendall`, thời gian train/inference, số tham số).
- `predictions.npy` — Điểm dự đoán mức khung hình của toàn bộ 50 video.
- `checkpoint.pth` — Trọng số mô hình của fold tốt nhất.
- `log.txt` — Toàn bộ nhật ký chạy.
- *(Tùy chọn)* `summaries/*.mp4` — Video tóm tắt cắt ghép theo thuật toán 0/1 Knapsack (15%).

### Tải & xem kết quả thực nghiệm (`outputs/` & video tóm tắt `.mp4`)
- **Link Google Drive (`outputs/`):** [Xem / Tải kết quả & video tóm tắt `.mp4`](https://drive.google.com/drive/folders/1UCY_HcSDLjZYPZ2cgELw0xlrtwAELDUp?usp=sharing)
- Bạn có thể mở trực tiếp link Drive để xem các video tóm tắt `.mp4`, log chạy và bảng kết quả, hoặc tải toàn bộ về thư mục `outputs/` bằng dòng lệnh:
  ```powershell
  pip install gdown
  gdown --folder "https://drive.google.com/drive/folders/1UCY_HcSDLjZYPZ2cgELw0xlrtwAELDUp" -O outputs
  ```

---

## 5. Hướng dẫn thêm một mô hình mới

Khung chương trình được thiết kế mô-đun hóa: để thêm mô hình mới (VD: `my_gat` hoặc mô hình VIDEO–TEXT), bạn chỉ cần **3 bước** mà **không phải sửa** `src/data/`, `src/training/` hay `src/evaluation/`:

1. **Tạo lớp mô hình mới** trong `src/models/` kế thừa `BaseVideoSummarizer` (nhận `visual_features`, `text_features=None`, `segment_metadata=None`, trả về điểm `[T]` trong `[0, 1]`):
   ```python
   # src/models/my_model.py
   from src.models.baseline import BaseVideoSummarizer

   class MySummarizer(BaseVideoSummarizer):
       def __init__(self, input_dim: int, hidden_dim: int = 256):
           super().__init__()
           ...

       def forward(self, visual_features, text_features=None, segment_metadata=None):
           # Trả về tensor shape [T] trong khoảng [0, 1]
           ...
   ```
2. **Đăng ký vào `src/models/model_factory.py`** bằng decorator `@register_model`:
   ```python
   @register_model("my_model")
   def _build_my_model(cfg, input_dim: int):
       return MySummarizer(input_dim=input_dim, hidden_dim=int(cfg.model.hidden_dim))
   ```
3. **Tạo file cấu hình YAML** `configs/model/my_model.yaml`:
   ```yaml
   name: my_model
   hidden_dim: 256
   ```
   Sau đó chạy ngay bằng CLI:
   ```powershell
   python main.py dataset=tvsum model=my_model seed=42
   ```
Drive chug của dự án: https://drive.google.com/drive/folders/1gkC6bVA2Pzj6hWclJaq87SPlR8WAhgaV?usp=sharing
