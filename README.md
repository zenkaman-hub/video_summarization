# Video Summarization Experimental Framework

Framework thực nghiệm tóm tắt video xây dựng bằng PyTorch, hỗ trợ huấn luyện và đánh giá mô hình trên hai bộ dữ liệu chuẩn **TVSum** và **SumMe**.

Framework tổ chức theo kiến trúc mô-đun, cung cấp quy trình **5-Fold Cross-Validation** (5-Fold CV) cố định theo video, quản lý cấu hình thí nghiệm qua **Hydra CLI**, chọn phân đoạn tóm tắt bằng thuật toán **0/1 Knapsack (15%)**, tự động lưu kết quả theo từng lần chạy (`run_xxx/`) và sẵn sàng mở rộng sang bài toán đa phương thức **VIDEO-TEXT**.

### Key Features

- **Mô hình sẵn có:** Tích hợp mô hình baseline thị giác **VASNet** (Self-Attention) và mô hình đối chứng **SimpleMLP**.
- **Đánh giá chuẩn hóa:** Hỗ trợ 5-Fold CV cố định theo video (tránh rò rỉ dữ liệu giữa train/test) với các chỉ số F1, Precision, Recall, Spearman và Kendall.
- **Cấu hình linh hoạt qua Hydra CLI:** Thay đổi dataset, mô hình, siêu tham số hoặc chạy nhiều cấu hình liên tiếp (`--multirun`) mà không cần sửa mã nguồn.
- **Xuất video tóm tắt & tổng hợp kết quả:** Tự động cắt ghép video tóm tắt `.mp4` theo ngân sách 15% và tổng hợp toàn bộ các lần chạy thành bảng CSV/Markdown.
- **Dễ mở rộng:** Cho phép thêm mô hình mới (bao gồm mô hình **VIDEO-TEXT**) thông qua giao diện `BaseVideoSummarizer` và cơ chế đăng ký `@register_model`.

### Tech Stack

- **Deep Learning:** PyTorch (`torch`)
- **Configuration & CLI:** Hydra (`hydra-core`), OmegaConf (`omegaconf`), PyYAML
- **Data & Scientific Computing:** NumPy, SciPy, h5py
- **Video Processing:** OpenCV (`opencv-python`)

---

## 1. Quick Start

Các bước nhanh để cài đặt và chạy thí nghiệm đầu tiên trên Windows (PowerShell):

```powershell
# 1. Clone repository
git clone https://github.com/zenkaman-hub/video_summarization.git
cd video_summarization

# 2. Tạo và kích hoạt môi trường ảo (Python 3.9–3.11)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Cài đặt dependencies (bản CPU; nếu dùng GPU NVIDIA xem mục 3. Installation)
pip install -r requirements.txt

# 4. Tải bộ dữ liệu TVSum & SumMe vào thư mục datasets/
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1mEXReMUd9Smxoz5utSR2e_gOh04GawjM" -O datasets

# 5. Chạy thí nghiệm mẫu (VASNet trên TVSum, 40 epochs, 5-Fold CV)
python main.py dataset=tvsum model=baseline train.epochs=40 seed=42

# 6. Tổng hợp bảng kết quả (CSV & Markdown)
python experiments/summarize_results.py
```

Kết quả từng lần chạy được lưu tại `outputs/<dataset>/<model>/run_xxx/` (ví dụ `outputs/tvsum/vasnet/run_001/`), và bảng tổng hợp được tạo tại `outputs/summary_table.csv` cùng `outputs/summary_table.md`.

---

## 2. Project Structure

```text
video_summarization/
├── configs/
│   ├── default.yaml
│   ├── dataset/
│   │   ├── tvsum.yaml
│   │   └── summe.yaml
│   └── model/
│       ├── baseline.yaml
│       └── simple_mlp.yaml
├── datasets/
│   ├── tvsum/
│   │   ├── eccv16_dataset_tvsum_google_pool5.h5
│   │   ├── ydata-tvsum50-info.tsv
│   │   ├── splits.json
│   │   └── videos/
│   └── summe/
│       ├── eccv16_dataset_summe_google_pool5.h5
│       └── splits.json
├── src/
│   ├── data/           # dataset.py, preprocessing.py
│   ├── features/       # visual_encoder.py, text_encoder.py (khung VIDEO-TEXT)
│   ├── models/         # baseline.py, model_factory.py
│   ├── training/       # trainer.py, losses.py
│   ├── evaluation/     # metrics.py, summary.py
│   └── utils/          # seed.py, logger.py, experiment.py, console.py, sweep.py
├── experiments/
│   └── summarize_results.py
├── outputs/
│   ├── <dataset>/<model>/run_001/
│   ├── summary_table.csv
│   └── summary_table.md
├── main.py
├── requirements.txt
└── README.md
```

| Thành phần | Vai trò |
| :--- | :--- |
| `configs/` | Cấu hình Hydra gốc (`default.yaml`), cấu hình dataset (`tvsum.yaml`, `summe.yaml`) và cấu hình mô hình (`baseline.yaml`, `simple_mlp.yaml`). |
| `datasets/` | Chứa đặc trưng `.h5`, metadata `.tsv`, tệp chia fold `splits.json` và video `.mp4` gốc dùng để xuất video tóm tắt. |
| `src/` | Mã nguồn chính: nạp dữ liệu, kiến trúc mô hình, vòng lặp huấn luyện 5-Fold CV, đánh giá metrics, 0/1 Knapsack, xuất `.mp4` và lưu artifacts. |
| `experiments/` | Chứa `summarize_results.py` để gom `metrics.json` từ các `run_*` thành bảng tổng hợp CSV và Markdown. |
| `outputs/` | Lưu kết quả, log, checkpoint, video tóm tắt của từng lần chạy và các bảng tổng hợp. |
| `main.py` | Điểm vào chính chạy thí nghiệm qua Hydra CLI. |

---

## 3. Installation

### 3.1. Yêu cầu môi trường

- **Python:** 3.9 – 3.11
- **Hệ điều hành:** Windows (PowerShell) hoặc Linux / Google Colab

### 3.2. Tạo môi trường ảo

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3.3. Cài đặt thư viện

- **Máy có GPU NVIDIA (CUDA 12.4 — khuyến nghị):**

  ```powershell
  pip install torch --index-url https://download.pytorch.org/whl/cu124
  pip install -r requirements.txt
  ```

- **Chỉ dùng CPU:**

  ```powershell
  pip install -r requirements.txt
  ```

> **Lưu ý:** Mặc định `device=auto` trong `configs/default.yaml` sẽ tự động chọn GPU CUDA nếu khả dụng và quay về CPU nếu không có GPU. Bạn có thể ép thiết bị qua CLI bằng `device=cuda` hoặc `device=cpu`.

---

## 4. Dataset Setup

Do các tệp dữ liệu `.h5` và `.mp4` có dung lượng lớn (vượt giới hạn 100 MB/tệp của GitHub), toàn bộ dữ liệu chuẩn hóa được lưu trên Google Drive:

- **Google Drive (`datasets/`):** [Tải bộ dữ liệu TVSum & SumMe](https://drive.google.com/drive/folders/1mEXReMUd9Smxoz5utSR2e_gOh04GawjM?usp=drive_link)

### 4.1. Cách tải dữ liệu

**Cách 1 — Tải tự động bằng `gdown` (khuyến nghị cho máy local và Google Colab):**

```powershell
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1mEXReMUd9Smxoz5utSR2e_gOh04GawjM" -O datasets
```

**Cách 2 — Tải thủ công:**

1. Mở link Google Drive ở trên và tải toàn bộ thư mục `datasets/` về máy.
2. Đặt vào thư mục gốc của dự án theo cấu trúc bên dưới.

### 4.2. Cấu trúc thư mục dữ liệu kỳ vọng

- **TVSum (`datasets/tvsum/`):**
  - `datasets/tvsum/eccv16_dataset_tvsum_google_pool5.h5` *(bắt buộc — đặc trưng GoogLeNet 1024-D và nhãn của 50 video)*
  - `datasets/tvsum/ydata-tvsum50-info.tsv` *(khuyến nghị — ánh xạ `video_1..video_50` sang YouTube ID gốc để ghép với video `.mp4`)*
  - `datasets/tvsum/videos/*.mp4` *(tùy chọn — 3 video mẫu phục vụ xuất video tóm tắt `.mp4`)*
  - `datasets/tvsum/splits.json` *(tự động quản lý — xem ghi chú bên dưới)*
- **SumMe (`datasets/summe/`):**
  - `datasets/summe/eccv16_dataset_summe_google_pool5.h5` *(bắt buộc — đặc trưng GoogLeNet 1024-D và nhãn của 25 video)*
  - `datasets/summe/splits.json` *(tự động quản lý — xem ghi chú bên dưới)*

> **Về tệp `splits.json`:** Bạn **không bắt buộc** phải tải trước `splits.json`. Khi chạy `main.py`, hàm `load_or_create_splits` sẽ tự động kiểm tra: nếu `datasets/<dataset>/splits.json` đã tồn tại và khớp `evaluation.folds` + `seed` thì tái sử dụng; ngược lại, chương trình sẽ **tự sinh và lưu** tệp `splits.json` để các lần chạy sau cùng seed dùng chung bộ chia fold.

### 4.3. Kiểm tra sau khi tải

Chạy lệnh sau trên PowerShell để xác nhận các tệp `.h5` đã nằm đúng vị trí:

```powershell
Test-Path datasets\tvsum\eccv16_dataset_tvsum_google_pool5.h5
Test-Path datasets\summe\eccv16_dataset_summe_google_pool5.h5
```

Cả hai lệnh đều trả về `True` là dữ liệu đã sẵn sàng để huấn luyện.

---

## 5. Usage (Hydra CLI)

> **Lưu ý về tên mô hình (`baseline` và `vasnet`):**
> File cấu hình `configs/model/baseline.yaml` khai báo `name: vasnet`. Vì vậy, khi chạy qua CLI bạn truyền `model=baseline` (tên file YAML), còn thư mục kết quả (`outputs/<dataset>/vasnet/run_xxx/`) và bảng tổng hợp sẽ hiển thị tên mô hình là **`vasnet`**. Tương tự, `model=simple_mlp` tương ứng với `configs/model/simple_mlp.yaml` và hiển thị là **`simple_mlp`**.

### 5.1. Xem danh sách tham số cấu hình

Hiển thị toàn bộ nhóm cấu hình, tên tham số và giá trị mặc định trong `configs/default.yaml`:

```powershell
python main.py --help
```

### 5.2. Chạy thí nghiệm mặc định

Chạy cấu hình mặc định (`dataset=tvsum`, `model=baseline` / VASNet, `train.epochs=300`, `evaluation.export_video=true`):

```powershell
python main.py dataset=tvsum model=baseline seed=42
```

### 5.3. Chọn dataset và mô hình

Chuyển sang mô hình đối chứng **SimpleMLP** hoặc bộ dữ liệu **SumMe** mà không cần sửa mã nguồn:

```powershell
# Chạy SimpleMLP trên TVSum (40 epochs)
python main.py dataset=tvsum model=simple_mlp train.epochs=40 seed=42

# Chạy VASNet (baseline) trên SumMe (40 epochs)
python main.py dataset=summe model=baseline train.epochs=40 seed=42
```

### 5.4. Ghi đè siêu tham số

Thay đổi trực tiếp `hidden_dim`, learning rate (`train.lr`), `train.batch_size` hoặc `train.epochs` qua CLI:

```powershell
python main.py dataset=tvsum model=baseline model.hidden_dim=256 train.lr=0.0005 train.epochs=40 seed=42
```

### 5.5. Xuất hoặc tắt xuất video tóm tắt `.mp4`

Thuật toán **0/1 Knapsack (ngân sách 15%)** chọn các phân đoạn và xuất video `.mp4` vào `run_xxx/summaries/` cho những video có sẵn tệp gốc trong `video_dir` (mặc định `evaluation.export_video=true`):

```powershell
# Bật rõ ràng xuất video tóm tắt .mp4
python main.py dataset=tvsum model=baseline train.epochs=40 evaluation.export_video=true seed=42

# Tắt xuất video để chỉ chạy huấn luyện và đánh giá
python main.py dataset=tvsum model=baseline train.epochs=40 evaluation.export_video=false seed=42
```

### 5.6. Chạy nhiều cấu hình liên tiếp (`--multirun`)

Tự động quét tổ hợp siêu tham số (ví dụ 2 giá trị `lr` × 2 giá trị `hidden_dim` = 4 lần chạy liên tiếp):

```powershell
python main.py --multirun dataset=tvsum model=baseline train.lr=0.00005,0.0005 model.hidden_dim=256,1024 train.epochs=40 seed=42
```

### 5.7. Tổng hợp kết quả tự động

Gom toàn bộ `outputs/*/*/run_*/metrics.json` thành `outputs/summary_table.csv` và `outputs/summary_table.md`:

```powershell
python experiments/summarize_results.py
```

Có thể tùy chọn thư mục gốc hoặc tiêu chí sắp xếp (`f1`, `spearman`, `kendall`, `run`):

```powershell
python experiments/summarize_results.py --output-root outputs --sort-by f1
```

---

## 6. Run on Google Colab

Bạn có thể chạy toàn bộ pipeline trên GPU T4 của Google Colab:

1. Tạo Notebook mới trên Google Colab và chuyển runtime sang GPU: **Runtime → Change runtime type → T4 GPU**.
2. Clone repository và di chuyển vào thư mục dự án:

   ```bash
   !git clone https://github.com/zenkaman-hub/video_summarization.git
   %cd /content/video_summarization
   ```

3. Cài đặt thư viện cần thiết:

   ```bash
   # Cài thêm Hydra, OmegaConf và gdown (cài thêm từ requirements.txt nếu runtime thiếu thư viện nền)
   !pip install -q hydra-core omegaconf gdown
   # Hoặc cài đầy đủ theo requirements.txt:
   # !pip install -q -r requirements.txt gdown
   ```

4. Tải bộ dữ liệu `datasets/` từ Google Drive:

   ```bash
   !gdown --folder "https://drive.google.com/drive/folders/1mEXReMUd9Smxoz5utSR2e_gOh04GawjM" -O datasets --continue
   ```

5. Chạy thí nghiệm 5-Fold CV, xuất video tóm tắt `.mp4` và tổng hợp bảng kết quả:

   ```bash
   !python main.py dataset=tvsum model=baseline train.epochs=40 evaluation.export_video=true seed=42
   !python experiments/summarize_results.py
   ```

6. *(Tùy chọn)* **Lưu kết quả vĩnh viễn vào Google Drive** (tránh mất dữ liệu khi tắt phiên Colab) bằng cách ghi đè `output.root_dir` và truyền `--output-root` tương ứng:

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   !python main.py dataset=tvsum model=baseline train.epochs=40 evaluation.export_video=true seed=42 output.root_dir=/content/drive/MyDrive/VideoSumary_outputs
   !python experiments/summarize_results.py --output-root /content/drive/MyDrive/VideoSumary_outputs
   ```

---

## 7. Experimental Results

### 7.1. Ngữ cảnh thực nghiệm

- **Phạm vi:** Một số kết quả thực nghiệm tiêu biểu đã kiểm chứng trên **TVSum** (50 video, GoogLeNet 1024-D, `eval_metric=avg`) và **SumMe** (25 video, GoogLeNet 1024-D, `eval_metric=max`).
- **Quy trình đánh giá:** **5-Fold Cross-Validation** cố định theo video (`seed=42`, ngân sách tóm tắt 15%).
- **Phần cứng:** NVIDIA GeForce RTX 2050.

### 7.2. Bảng kết quả

| Model | Dataset | Run | F1 | Spearman | Kendall | Hidden Dim | LR | Epochs | Params | Train (s) | Infer (ms/vid) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `simple_mlp` | `tvsum` | `run_001` | **0.5870** | 0.3804 | 0.2643 | 256 | 5e-05 | 40 | 263,169 | 23.71 | 0.742 |
| `vasnet` | `tvsum` | `run_001` | **0.5959** | 0.4608 | 0.3224 | 1024 | 5e-05 | 40 | 5,249,025 | 100.71 | 2.926 |
| `vasnet` | `tvsum` | `run_002` | **0.6072** | 0.4660 | 0.3250 | 256 | 0.0005 | 40 | 1,313,793 | 44.91 | 1.376 |
| `vasnet` | `summe` | `run_001` | **0.4656** | 0.0267 | 0.0200 | 1024 | 5e-05 | 40 | 5,249,025 | 40.60 | 1.944 |

### 7.3. Giải thích các chỉ số

- **Chất lượng tóm tắt:**
  - `F1`: Điểm F1 trung bình trên 5 fold (`mean_f1`), trong đó mỗi fold lấy kết quả tại epoch đạt F1 cao nhất trên tập test của fold đó.
  - `Spearman`, `Kendall`: Hệ số tương quan hạng Spearman ($\rho$) và Kendall ($\tau$) trung bình trên 5 fold giữa điểm dự đoán và điểm nhãn gốc.
- **Chi phí tính toán:**
  - `Params`: Tổng số tham số có thể huấn luyện (`trainable_only=True`).
  - `Train (s)`: Tổng thời gian huấn luyện cộng dồn của cả 5 fold (`total_train_time_sec`).
  - `Infer (ms/vid)`: Thời gian suy luận trung bình cho mỗi video (`avg_inference_time_ms_per_video`, có đồng bộ CUDA khi chạy trên GPU).

---

## 8. Output Artifacts

Mỗi lần chạy tự động tạo thư mục mới theo số thứ tự tăng dần `outputs/<dataset>/<model>/run_xxx/` (không ghi đè lần chạy trước):

| Artifact | Điều kiện tạo | Nội dung |
| :--- | :--- | :--- |
| `log.txt` | Luôn được tạo khi bắt đầu run | Toàn bộ nhật ký thực thi (cấu hình, tiến trình từng fold/epoch, lỗi nếu có). |
| `config.yaml` | Khi run hoàn tất thành công | Toàn bộ cấu hình Hydra đã hợp nhất cho lần chạy. |
| `metrics.json` | Khi run hoàn tất thành công | Kết quả từng fold và trung bình (`F1`, `Precision`, `Recall`, `Spearman`, `Kendall`, thời gian train/inference, số tham số). |
| `predictions.npy` | Khi run hoàn tất thành công | Điểm dự đoán mức khung hình của toàn bộ các video trong dataset (50 video với TVSum, 25 video với SumMe). |
| `checkpoint.pth` | Khi run hoàn tất thành công | Trọng số mô hình (`state_dict`) của fold đạt F1 cao nhất kèm metadata và config. |
| `summaries/*.mp4` | Tùy chọn (`evaluation.export_video=true` và có video gốc trong `video_dir`) | Video tóm tắt cắt ghép theo thuật toán 0/1 Knapsack (15%). |

### Tải & xem kết quả thực nghiệm (`outputs/`)

Toàn bộ kết quả mẫu và video tóm tắt `.mp4` có thể xem trực tiếp hoặc tải về từ Google Drive:

- **Google Drive (`outputs/`):** [Xem / Tải kết quả & video tóm tắt `.mp4`](https://drive.google.com/drive/folders/1UCY_HcSDLjZYPZ2cgELw0xlrtwAELDUp?usp=sharing)

```powershell
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1UCY_HcSDLjZYPZ2cgELw0xlrtwAELDUp" -O outputs
```

---

## 9. Add a New Model

Nhờ thiết kế mô-đun, để thêm mô hình mới (ví dụ `my_model` hoặc mô hình đa phương thức **VIDEO-TEXT**), bạn chỉ cần **3 bước** mà không cần sửa `src/data/`, `src/training/` hay `src/evaluation/`:

### Bước 1: Tạo lớp mô hình kế thừa `BaseVideoSummarizer`

`BaseVideoSummarizer` được định nghĩa tại `src/models/baseline.py` và yêu cầu cài đặt phương thức `forward(self, visual_features, text_features=None, segment_metadata=None)`. Đầu vào `visual_features` có dạng `[T, D]` (hoặc `[B, T, D]`), đầu ra là tensor điểm quan trọng `[T]` (hoặc `[B, T]`) nằm trong khoảng `[0, 1]`.

*(Lưu ý: các dòng `...` bên dưới là phần lược bỏ logic kiến trúc để minh họa, không phải code chạy trực tiếp.)*

```python
# src/models/my_model.py
from src.models.baseline import BaseVideoSummarizer

class MySummarizer(BaseVideoSummarizer):
    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        # ... khởi tạo các lớp mạng của bạn

    def forward(self, visual_features, text_features=None, segment_metadata=None):
        # ... tính toán và trả về tensor shape [T] (hoặc [B, T]) trong khoảng [0, 1]
        ...
```

### Bước 2: Đăng ký mô hình trong `src/models/model_factory.py`

Import lớp mô hình mới vào `src/models/model_factory.py` và đăng ký bằng decorator `@register_model("<tên_model>")` để `MODEL_REGISTRY` tự nhận khi chạy:

```python
# Trong src/models/model_factory.py
from .my_model import MySummarizer

@register_model("my_model")
def _build_my_model(cfg, input_dim: int):
    return MySummarizer(input_dim=input_dim, hidden_dim=int(cfg.model.hidden_dim))
```

> **Lưu ý:** Nếu đặt decorator `@register_model` ở tệp khác ngoài `src/models/model_factory.py`, bạn phải đảm bảo module đó được import khi khởi chạy (ví dụ trong `src/models/model_factory.py` hoặc `src/models/__init__.py`) để decorator được thực thi.

### Bước 3: Tạo file cấu hình YAML và chạy thử

Tạo `configs/model/my_model.yaml`, trong đó trường `name` phải khớp với tên đã truyền vào `@register_model(...)` (không phân biệt chữ hoa/thường), còn tên tệp YAML (không gồm `.yaml`) là giá trị truyền vào CLI `model=...`:

```yaml
name: my_model
hidden_dim: 256
```

Trước khi chạy đủ 5-Fold CV với nhiều epoch, bạn nên chạy kiểm tra nhanh 1 epoch để xác nhận shape đầu ra và pipeline hoạt động đúng:

```powershell
python main.py dataset=tvsum model=my_model train.epochs=1 evaluation.export_video=false seed=42
```

Sau khi kiểm tra ổn định, chạy thí nghiệm đầy đủ:

```powershell
python main.py dataset=tvsum model=my_model seed=42
```

---

## 10. Troubleshooting

- **`FileNotFoundError: HDF5 dataset file not found`**
  - Nguyên nhân: Chưa tải dữ liệu hoặc đặt sai cấu trúc thư mục `datasets/`.
  - Khắc phục: Tải lại dữ liệu theo mục [4. Dataset Setup](#4-dataset-setup) và kiểm tra đường dẫn file `.h5`.
- **Không thấy video tóm tắt trong `summaries/` (cảnh báo `no local .mp4 files found`)**
  - Nguyên nhân: Thư mục `datasets/<dataset>/videos/` chưa có file video gốc `.mp4` khớp tên (hiện bộ dữ liệu cung cấp 3 video mẫu cho TVSum).
  - Khắc phục: Đặt video `.mp4` gốc vào `datasets/tvsum/videos/` (kèm `ydata-tvsum50-info.tsv`), hoặc tắt xuất video bằng `evaluation.export_video=false`.
- **`ValueError: Unknown model '...'`**
  - Nguyên nhân: Giá trị `name` trong `configs/model/<model>.yaml` chưa khớp với tên đăng ký trong `src/models/model_factory.py` hoặc module chứa `@register_model` chưa được import.
  - Khắc phục: Kiểm tra lại `name` trong file YAML và mục [9. Add a New Model](#9-add-a-new-model).
- **Chương trình chạy trên `CPU` dù máy có GPU NVIDIA**
  - Nguyên nhân: Đang cài bản PyTorch CPU-only hoặc driver CUDA chưa tương thích.
  - Khắc phục: Kiểm tra bằng `python -c "import torch; print(torch.cuda.is_available())"`. Nếu trả về `False`, cài lại PyTorch bản CUDA theo mục [3.3. Cài đặt thư viện](#33-cài-đặt-thư-viện).
- **Cảnh báo `Spearman=0.0000 and Kendall=0.0000` trong `summary_table.md`**
  - Nguyên nhân: Mô hình có thể đang dự đoán điểm hằng số trên các khung hình (thường xảy ra khi `train.lr` quá lớn).
  - Khắc phục: Thử giảm `train.lr` (ví dụ `train.lr=0.00005` hoặc `train.lr=0.0005`).
- **Lỗi `ExecutionPolicy` khi chạy `.\.venv\Scripts\Activate.ps1` trên Windows PowerShell**
  - Khắc phục: Cho phép chạy script local bằng lệnh `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`, hoặc chạy trực tiếp bằng `.\.venv\Scripts\python.exe main.py ...`.

---

## 11. Project Links

- **GitHub Repository:** [zenkaman-hub/video_summarization](https://github.com/zenkaman-hub/video_summarization)
- **Google Drive — Bộ dữ liệu (`datasets/`):** [TVSum & SumMe](https://drive.google.com/drive/folders/1mEXReMUd9Smxoz5utSR2e_gOh04GawjM?usp=drive_link)
- **Google Drive — Kết quả mẫu (`outputs/`):** [Kết quả & video tóm tắt `.mp4`](https://drive.google.com/drive/folders/1UCY_HcSDLjZYPZ2cgELw0xlrtwAELDUp?usp=sharing)
- **Google Drive chung của dự án:** [Thư mục Google Drive dự án](https://drive.google.com/drive/folders/1gkC6bVA2Pzj6hWclJaq87SPlR8WAhgaV?usp=sharing)
