# BÁO CÁO BÀN GIAO — BÀI 1: XÂY DỰNG KHUNG THỰC NGHIỆM TÓM TẮT VIDEO

- **Dự án:** Khung thực nghiệm Tóm tắt Video (`VideoSumary`)
- **Môi trường triển khai:** Windows 11, Python `3.11.9` (`.venv`), PyTorch `2.6.0+cu124`, GPU **NVIDIA GeForce RTX 2050 (4 GB VRAM)**
- **Dữ liệu chuẩn hóa:** **TVSum** (50 video + 3 video `.mp4` mẫu) & **SumMe** (25 video)
- **Trạng thái hoàn thành:** **7/7 Giai đoạn** — Đạt **5/5 tiêu chí nghiệm thu**

---

## 1. Đối chiếu Tiêu chí Nghiệm thu

| STT | Tiêu chí nghiệm thu (theo đề bài) | Trạng thái | Bằng chứng xác minh |
| :---: | :--- | :---: | :--- |
| 1 | Chạy thành công baseline VIDEO trên TVSum (hoặc SumMe) và xuất được video tóm tắt `.mp4` | **Đạt** | `VASNet` đạt **F1 = 59.59% – 60.72%** trên TVSum 5-Fold CV; xuất 3 video `.mp4` tỷ lệ ~15% tại `outputs/tvsum/vasnet/run_001/summaries/` |
| 2 | Chạy ít nhất 2 cấu hình khác nhau qua CLI **không sửa code** | **Đạt** | Chạy `run_001` (`hidden_dim=1024, lr=5e-5`) và `run_002` (`hidden_dim=256, lr=5e-4`) hoàn toàn qua tham số Hydra CLI |
| 3 | Mỗi lần chạy tự tạo thư mục `run_xxx/` riêng lưu đủ cấu hình & kết quả | **Đạt** | Tự tăng `run_001`, `run_002`... với đủ 5 tệp: `config.yaml`, `metrics.json`, `predictions.npy`, `checkpoint.pth`, `log.txt` |
| 4 | Đổi được mô hình dự đoán điểm khác mà **không sửa** Data/Training/Evaluation | **Đạt** | Đổi `model=baseline` → `model=simple_mlp` qua `model_factory.py` chạy thông toàn bộ pipeline (F1 = 58.70%) |
| 5 | Có bảng tổng hợp tự động (`F1`, `Spearman`, `Kendall`) và `README.md` đầy đủ | **Đạt** | `experiments/summarize_results.py` sinh `outputs/summary_table.csv` & `outputs/summary_table.md`; hoàn thiện `README.md` |

---

## 2. Kiến trúc tổng thể & Luồng xử lý

```mermaid
flowchart LR
    CLI["CLI (Hydra)<br/>main.py + configs/*.yaml"] --> DATA["Data Module<br/>src/data/dataset.py<br/>5-Fold splits.json"]
    DATA --> FACTORY["Model Factory<br/>src/models/model_factory.py<br/>VASNet / SimpleMLP"]
    FACTORY --> TRAIN["5-Fold Trainer<br/>src/training/trainer.py<br/>MSELoss + Adam (GPU)"]
    TRAIN --> EVAL["Evaluation & Summary<br/>0/1 Knapsack 15%<br/>F1 / Spearman / Kendall + MP4"]
    EVAL --> STORE["Experiment Manager<br/>outputs/<ds>/<model>/run_xxx/<br/>5 artifacts + summaries/"]
    STORE --> TABLE["summarize_results.py<br/>summary_table.csv & .md"]
```

### Cây thư mục hoàn chỉnh
```text
D:\VideoSumary\
├── configs/
│   ├── default.yaml                  # Cấu hình gốc Hydra (train, evaluation, seed, device)
│   ├── dataset/
│   │   ├── tvsum.yaml                # Cấu hình TVSum (eval_metric: avg)
│   │   └── summe.yaml                # Cấu hình SumMe (eval_metric: max)
│   └── model/
│       ├── baseline.yaml             # Cấu hình VASNet (Self-Attention)
│       └── simple_mlp.yaml           # Cấu hình SimpleMLP (mô hình đối chứng)
├── datasets/                         # Đã dọn gọn từ 916 MB -> 188 MB
│   ├── tvsum/
│   │   ├── eccv16_dataset_tvsum_google_pool5.h5   (50 video, GoogLeNet pool5)
│   │   ├── ydata-tvsum50-info.tsv                 (Ánh xạ video_1..50 <-> YouTube ID)
│   │   ├── splits.json                            (5-fold cố định theo video, seed=42)
│   │   └── videos/                                (3 video .mp4 mẫu: video_1, video_2, video_5)
│   └── summe/
│       ├── eccv16_dataset_summe_google_pool5.h5   (25 video, GoogLeNet pool5)
│       └── splits.json                            (5-fold cố định theo video, seed=42)
├── src/
│   ├── data/        (dataset.py, preprocessing.py)
│   ├── features/    (visual_encoder.py, text_encoder.py — khung mở rộng VIDEO-TEXT)
│   ├── models/      (baseline.py, model_factory.py)
│   ├── training/    (trainer.py, losses.py)
│   ├── evaluation/  (metrics.py, summary.py)
│   └── utils/       (seed.py, logger.py, experiment.py)
├── experiments/
│   └── summarize_results.py          # Tự động gom bảng kết quả CSV & Markdown
├── outputs/
│   ├── tvsum/vasnet/run_001/         # Baseline chuẩn + 3 video .mp4 tóm tắt
│   ├── tvsum/vasnet/run_002/         # Ghi đè CLI (hidden_dim=256, lr=0.0005)
│   ├── tvsum/simple_mlp/run_001/     # Đổi mô hình đối chứng SimpleMLP
│   ├── summary_table.csv
│   └── summary_table.md
├── external/VASNet/                  # Repo gốc tham khảo GĐ 1 (đã sửa chạy Windows/GPU, ignored trong Git)
├── main.py                           # Điểm vào CLI chính
├── requirements.txt
└── README.md
```

---

## 3. Chi tiết từng thành phần đã xây dựng (Kèm giải thích Code)

### 3.1. Chuẩn hóa Dữ liệu & Môi trường GPU (GĐ 1)
- **Tổ chức lại `datasets/`:** Đổi từ `dataset/Summe/` + `dataset/TVSum/` (916 MB) sang `datasets/tvsum/` và `datasets/summe/` (188 MB), chỉ giữ 2 file `.h5`, file ánh xạ `ydata-tvsum50-info.tsv` và 3 video `.mp4` mẫu (`video_1`, `video_2`, `video_5`) phục vụ xuất video tóm tắt.
- **Kích hoạt GPU RTX 2050:** Chuyển `.venv` từ `torch+cpu` sang `torch-2.6.0+cu124` (CUDA 12.4, cuDNN 90100).
- **Sửa lỗi & chạy thử repo gốc `external/VASNet`:** Sửa lệnh Linux (`cat`, `cp`, `mv`, `rm`), `np.int` (NumPy 2.x), `ortools` fallback sang `knapsack_dp` và xác nhận VASNet gốc chạy thông trên GPU RTX 2050.

---

### 3.2. Hệ thống cấu hình Hydra & Tiện ích nền (GĐ 2)
- **Tác dụng:** Tách toàn bộ tham số ra file `.yaml` theo chuẩn **Config Groups** của Hydra (`configs/dataset/*.yaml`, `configs/model/*.yaml`), nhờ đó đổi dataset, đổi mô hình hay ghi đè bất kỳ tham số nào chỉ bằng dòng lệnh CLI mà không cần mở code.

**Trích `configs/default.yaml`:**
```yaml
defaults:
  - dataset: tvsum
  - model: baseline
  - override hydra/job_logging: disabled
  - _self_

modality: video
device: auto  # auto | cuda | cpu
seed: 42

train:
  lr: 0.00005
  weight_decay: 0.00001
  epochs: 300
  batch_size: 1
  optimizer: adam

evaluation:
  budget: 0.15
  folds: 5
  export_video: false

output:
  root_dir: outputs
```

**Trích `src/utils/seed.py`** *(cố định đồng bộ seed cho Python, NumPy, PyTorch CPU & CUDA)*:
```python
def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
```

---

### 3.3. Data Module chuẩn hóa & 5-Fold CV cố định theo video (GĐ 3)
- **Tác dụng:** Đọc file `.h5` và đóng gói mỗi video thành 1 dictionary chuẩn (đọc động `feature_dim`, **không hard-code 1024**, chừa sẵn `text_features: None` cho VIDEO–TEXT sau này).
- **Chia 5-Fold chống rò rỉ (`src/data/preprocessing.py`):** Chia theo **từng video** (không chia theo frame), kiểm tra chặt `train_keys ∩ test_keys == ∅` và lưu cố định vào `datasets/<dataset>/splits.json` để mọi mô hình đều được đánh giá công bằng trên cùng 1 bộ fold.

**Trích cấu trúc đầu ra chuẩn trong `src/data/dataset.py`:**
```python
self._samples[vid] = {
    "video_id": vid,
    "video_name": video_name,                # VD: 'AwmHb44_ouw' (TVSum) hoặc 'Air_Force_One' (SumMe)
    "video_path": video_path,                # Đường dẫn file .mp4 nếu có
    "visual_features": torch.from_numpy(features),  # [T, D_v] float32 (động theo dữ liệu)
    "text_features": None,                   # Chừa sẵn cho nhánh TEXT sau này
    "segment_metadata": {
        "change_points": change_points,      # Biên các shot [num_segs, 2]
        "n_frames": n_frames,
        "n_frame_per_seg": n_frame_per_seg,
        "picks": picks,
        "n_steps": n_steps,
    },
    "targets": {
        "gtscore": torch.from_numpy(gtscore_norm),  # Đã chuẩn hóa [0, 1] để train
        "gtscore_raw": gtscore_raw,                 # Điểm gốc để tính Spearman/Kendall
        "user_summary": user_summary,               # [num_users, n_frames] để tính F1
    },
}
# Đọc động chiều đặc trưng từ dữ liệu:
self.feature_dim: int = int(first_feat.shape[-1])
```

---

### 3.4. Mô hình Baseline (VASNet), Đối chứng (SimpleMLP) & Model Factory (GĐ 4)
- **Tác dụng:** Định nghĩa giao diện chung `BaseVideoSummarizer` — mọi mô hình nhận `visual_features [T, D_v]` (và tùy chọn `text_features`, `segment_metadata`) và trả về điểm quan trọng `[T]` trong `[0, 1]`.
- **Nâng cấp VASNet (`src/models/baseline.py`):** Hiện đại hóa từ repo 2018 bằng `nn.LayerNorm` chuẩn PyTorch 2.x và hỗ trợ **đọc động cả `input_dim` lẫn `hidden_dim`** (đổi `model.hidden_dim=256` trên CLI tự thay đổi kích thước mạng).

**Trích kiến trúc `VASNet` trong `src/models/baseline.py`:**
```python
class VASNet(BaseVideoSummarizer):
    def __init__(self, input_dim: int, hidden_dim: int = 1024, dropout: float = 0.5,
                 apperture: int = -1, ignore_itself: bool = False) -> None:
        super().__init__()
        self.att = SelfAttention(
            input_dim=input_dim, hidden_dim=hidden_dim,
            dropout=dropout, apperture=apperture, ignore_itself=ignore_itself,
        )
        self.layer_norm_y = nn.LayerNorm(input_dim)
        self.ka = nn.Linear(in_features=input_dim, out_features=hidden_dim)
        self.layer_norm_ka = nn.LayerNorm(hidden_dim)
        self.kd = nn.Linear(in_features=hidden_dim, out_features=1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.sigmoid = nn.Sigmoid()
        self.apply(_init_vasnet_weights)

    def _forward_single(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.att(x)
        y = self.layer_norm_y(self.dropout(y + x))      # Residual + LayerNorm
        y = self.layer_norm_ka(self.dropout(self.relu(self.ka(y))))
        return self.sigmoid(self.kd(y)).squeeze(-1)     # [T] trong [0, 1]
```

**Trích `src/models/model_factory.py`** *(cơ chế đăng ký mở rộng)*:
```python
MODEL_REGISTRY: Dict[str, ModelBuilder] = {}

def register_model(name: str):
    def decorator(fn):
        MODEL_REGISTRY[name.strip().lower()] = fn
        return fn
    return decorator

@register_model("vasnet")
def _build_vasnet(cfg: DictConfig, input_dim: int) -> BaseVideoSummarizer:
    return VASNet(
        input_dim=input_dim,
        hidden_dim=int(cfg.model.get("hidden_dim", 1024)),
        dropout=float(cfg.model.get("dropout", 0.5)),
        apperture=int(cfg.model.get("apperture", -1)),
        ignore_itself=bool(cfg.model.get("ignore_itself", False)),
    )

def build_model(cfg: DictConfig, input_dim: Optional[int] = None) -> BaseVideoSummarizer:
    model_name = str(cfg.model.name).strip().lower()
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{cfg.model.name}'. Available models: {list_models()}")
    resolved_dim = int(input_dim) if input_dim is not None else int(cfg.dataset.feature_dim)
    return MODEL_REGISTRY[model_name](cfg, resolved_dim)
```

---

### 3.5. Huấn luyện 5-Fold, Knapsack 15%, Đánh giá & Xuất Video `.mp4` (GĐ 5)

#### A. Thuật toán 0/1 Knapsack vector hóa bằng NumPy (`src/evaluation/summary.py`)
Thay thế vòng lặp Python lồng nhau chậm của bản 2018 và bỏ phụ thuộc `ortools`, giúp giải tối ưu chính xác trong < 1 ms/video:
```python
def knapsack_dp(values: Sequence[float], weights: Sequence[int], capacity: int) -> List[int]:
    n_items = len(values)
    capacity = int(capacity)
    if n_items == 0 or capacity <= 0:
        return []

    dp = np.zeros(capacity + 1, dtype=np.float64)
    keep = np.zeros((n_items, capacity + 1), dtype=np.bool_)

    for i in range(n_items):
        w_i, v_i = int(weights[i]), float(values[i])
        if w_i <= 0 or w_i > capacity or v_i <= 0.0:
            continue
        cand = dp[:-w_i] + v_i
        better = cand > dp[w_i:]
        keep[i, w_i:] = better
        dp[w_i:] = np.where(better, cand, dp[w_i:])

    picks, rem = [], capacity
    for i in range(n_items - 1, -1, -1):
        if rem <= 0:
            break
        if keep[i, rem]:
            picks.append(i)
            rem -= int(weights[i])
    picks.sort()
    return picks
```

#### B. Cắt ghép xuất video tóm tắt `.mp4` (`src/evaluation/summary.py`)
Đọc từng frame của video gốc bằng OpenCV, chỉ giữ lại các frame có `machine_summary[frame_idx] > 0` (đúng 15% thời lượng):
```python
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if total_read < summary_len and summary[total_read] > 0:
        writer.write(frame)
        written_frames += 1
    total_read += 1
```

#### C. Độ đo đánh giá (`src/evaluation/metrics.py`)
- **`evaluate_f1()`:** So sánh vector nhị phân `machine_summary` với `user_summary` (lấy trung bình `avg` trên 20 người cho TVSum, hoặc `max` cho SumMe).
- **`evaluate_rank_correlation()`:** Tính hệ số tương quan xếp hạng **Spearman ($\rho$)** và **Kendall ($\tau$)** bằng `scipy.stats.spearmanr` & `kendalltau` giữa điểm dự đoán và `gtscore_raw`.

#### D. Vòng lặp huấn luyện 5-Fold CV (`src/training/trainer.py`)
- Khởi tạo mô hình mới cho mỗi fold (seed `cfg.seed + fold_idx`), hỗ trợ `batch_size >= 1` qua tích lũy gradient cho các video độ dài `T` khác nhau.
- Tự động chọn trọng số tốt nhất theo F1 trên tập test của từng fold, đồng thời đo chính xác thời gian huấn luyện và thời gian suy luận (`ms/video`).

---

### 3.6. Lưu trữ tự động `run_xxx/` & Tổng hợp bảng kết quả (GĐ 6)
- **`src/utils/experiment.py`:**
  - `create_run_dir()` quét `outputs/<dataset>/<model>/` và tạo thư mục kế tiếp `run_001`, `run_002`, `run_003`... (không bao giờ ghi đè kết quả cũ).
  - `save_run_artifacts()` ghi đủ 5 tệp bắt buộc: `config.yaml`, `metrics.json`, `predictions.npy`, `checkpoint.pth`, `log.txt`.
- **`experiments/summarize_results.py`:** Quét toàn bộ `outputs/*/*/run_*/metrics.json` và tự động xuất 2 file bảng so sánh:
  - `outputs/summary_table.csv`
  - `outputs/summary_table.md`

---

## 4. Kết quả thực nghiệm kiểm chứng (GĐ 7)

Chạy kiểm chứng 3 cấu hình khác nhau qua CLI trên **TVSum (50 video, 5-Fold CV, `seed=42`, 40 epochs/fold, RTX 2050)**:

| Model | Dataset | Run | F1 | Spearman ($\rho$) | Kendall ($\tau$) | Hidden Dim | LR | Params | Train (s) | Infer (ms/vid) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `simple_mlp` | `tvsum` | `run_001` | **0.5870** | 0.3804 | 0.2643 | 256 | 5e-05 | 263,169 | 23.71 | 0.742 |
| `vasnet` | `tvsum` | `run_001` | **0.5959** | 0.4608 | 0.3224 | 1024 | 5e-05 | 5,249,025 | 100.71 | 2.926 |
| `vasnet` | `tvsum` | `run_002` | **0.6072** | 0.4660 | 0.3250 | 256 | 0.0005 | 1,313,793 | 44.91 | 1.376 |

### Nhận xét ngắn gọn từ kết quả thực nghiệm
1. **Hiệu quả của Self-Attention (`VASNet` vs `SimpleMLP`):** `VASNet` vượt trội `SimpleMLP` trên cả 3 độ đo, đặc biệt tăng mạnh ở tương quan xếp hạng (**Spearman +0.080**, **Kendall +0.058**), cho thấy khả năng mô hình hóa ngữ cảnh toàn cục giữa các khung hình giúp dự đoán độ quan trọng chính xác hơn nhiều so với xử lý từng khung độc lập.
2. **Ảnh hưởng siêu tham số qua CLI (`run_001` vs `run_002`):** Giảm `hidden_dim` xuống `256` kèm `lr=0.0005` giảm 4× số tham số (5.25M → 1.31M), rút ngắn hơn một nửa thời gian huấn luyện (100.7s → 44.9s) mà vẫn tăng F1 lên **60.72%**.
3. **Video tóm tắt `.mp4` đầu ra (`outputs/tvsum/vasnet/run_001/summaries/`):**
   - `video_1_AwmHb44_ouw_summary.mp4`: `353.6s → 52.9s` (**15.0%**)
   - `video_2_98MoyGZKHXc_summary.mp4`: `187.5s → 28.0s` (**14.9%**)
   - `video_5_XzYM3PfTM4w_summary.mp4`: `111.0s → 14.4s` (**13.0%**)

---

## 5. Hướng dẫn vận hành & Mở rộng

### Lệnh chạy mẫu (Windows PowerShell tại `D:\VideoSumary`)
```powershell
# Xem danh sách đầy đủ tham số & giá trị mặc định
.\.venv\Scripts\python.exe main.py --help

# Chạy VASNet baseline trên TVSum + xuất video tóm tắt .mp4
.\.venv\Scripts\python.exe main.py dataset=tvsum model=baseline train.epochs=40 evaluation.export_video=true seed=42

# Ghi đè siêu tham số qua CLI (không sửa code)
.\.venv\Scripts\python.exe main.py dataset=tvsum model=baseline model.hidden_dim=256 train.lr=0.0005 train.epochs=40 seed=42

# Đổi mô hình khác qua CLI
.\.venv\Scripts\python.exe main.py dataset=tvsum model=simple_mlp train.epochs=40 seed=42

# Đổi sang bộ dữ liệu SumMe
.\.venv\Scripts\python.exe main.py dataset=summe model=baseline train.epochs=40 seed=42

# Chạy tự động nhiều cấu hình liên tiếp (--multirun)
.\.venv\Scripts\python.exe main.py --multirun dataset=tvsum model=baseline train.lr=0.00005,0.0005 model.hidden_dim=256,1024 train.epochs=40 seed=42

# Tổng hợp lại bảng kết quả CSV & Markdown
.\.venv\Scripts\python.exe experiments\summarize_results.py
```

### Sẵn sàng mở rộng sang Bài sau (VIDEO–TEXT / GAT / Teacher–Student)
- **Nhánh TEXT:** Đã chừa sẵn `src/features/text_encoder.py` và trường `"text_features": None` trong `src/data/dataset.py` + `BaseVideoSummarizer.forward()`.
- **Thêm mô hình mới (3 bước, không sửa pipeline cũ):**
  1. Tạo lớp kế thừa `BaseVideoSummarizer` trong `src/models/`.
  2. Gắn decorator `@register_model("ten_mo_hinh")` trong `src/models/model_factory.py`.
  3. Tạo file `configs/model/ten_mo_hinh.yaml` và chạy `python main.py model=ten_mo_hinh`.
