# Tóm gọn yêu cầu — Bài 1: Xây dựng Khung thực nghiệm Tóm tắt Video

## 1. Mục tiêu
- Tìm hiểu và triển khai một mô hình tóm tắt video cơ bản sử dụng thông tin thị giác (**VIDEO**) trên **SumMe** và/hoặc **TVSum**.
- Xây dựng khung chương trình dạng mô-đun, cho phép cấu hình và chạy thí nghiệm qua dòng lệnh (**CLI**), sẵn sàng mở rộng sang đa phương thức **VIDEO–TEXT**.

## 2. Nội dung cần thực hiện
- **Nghiên cứu 2 bài báo gốc:**
  - **SumMe** (ECCV 2014): `https://link.springer.com/chapter/10.1007/978-3-319-10584-0_33`
  - **TVSum** (CVPR 2015): `https://ieeexplore.ieee.org/document/7299154`
  - Nắm rõ cấu trúc dữ liệu, cách phân đoạn video (KTS / superframes / change-point), nhãn đánh giá của người xem, cách tạo summary tham chiếu (Knapsack 15%) và các độ đo đánh giá.
- **Nắm vững quy trình chuẩn:**
  `Input (SumMe/TVSum)` → `Trích xuất đặc trưng thị giác` → `Phân đoạn video` → `Dự đoán độ quan trọng` → `Chọn phân đoạn & tạo video tóm tắt` → `Đánh giá (F1-score, Spearman, Kendall,...)`.
- **Chạy thử baseline có sẵn:** Tìm, chọn và chạy lại mã nguồn một phương pháp đã công bố trên SumMe hoặc TVSum (VD: `VASNet`, `DR-DSN`, `SUM-GAN`, ...).
- **Thiết kế mô-đun hóa:** Tách biệt các thành phần đọc dữ liệu, trích xuất đặc trưng, mô hình, huấn luyện, tạo summary và đánh giá để có thể thay/thêm mô hình mà không viết lại luồng xử lý dữ liệu và đánh giá.
- **Xây dựng CLI:** Truyền và ghi đè tham số thực nghiệm (`dataset`, `model`, `learning rate`, `batch size`, `epochs`, `seed`, `budget`, `modality`, ...). Ưu tiên **Hydra** (hoặc `argparse` + `YAML`).
- **Quản lý thí nghiệm tự động:** Lưu riêng cấu hình, kết quả, dự đoán, checkpoint và log cho từng lần chạy để dễ so sánh và tổng hợp.

## 3. Sản phẩm cần hoàn thành
- Mã nguồn khung thực nghiệm có cấu trúc mô-đun.
- Ít nhất **01 mô hình baseline VIDEO** chạy thành công trên SumMe hoặc TVSum (xuất được video tóm tắt từ video đầu vào).
- Kết quả đánh giá cơ bản (`F1-score` nếu mã nguồn hỗ trợ; khuyến nghị thêm `Spearman`, `Kendall`).
- Giao diện **CLI** cho phép thay đổi tham số và chạy nhiều cấu hình không cần sửa code.
- Cơ chế lưu trữ và tổng hợp kết quả thực nghiệm tự động (bảng CSV/Markdown).
- Tài liệu (`README.md`) hướng dẫn cài đặt, chạy chương trình và cách bổ sung mô hình mới.

## 4. Tiêu chí kiểm tra (Checklist nghiệm thu)
- [ ] Chạy được baseline trên ít nhất **1** bộ dữ liệu (SumMe hoặc TVSum).
- [ ] Chạy được **2** cấu hình khác nhau chỉ bằng cách thay đổi tham số CLI, **không sửa code**.
- [ ] Mỗi lần chạy tự động tạo thư mục riêng lưu cấu hình và kết quả.
- [ ] Thay thế được mô hình dự đoán điểm bằng mô hình khác mà **không phải sửa** luồng đọc dữ liệu và đánh giá.

## 5. Cấu trúc thư mục đề xuất
```text
video_summarization/
├── configs/            # default.yaml, summe.yaml, tvsum.yaml
├── datasets/           # summe/, tvsum/ (video gốc hoặc file đặc trưng .h5)
├── src/
│   ├── data/           # dataset.py, preprocessing.py
│   ├── features/       # visual_encoder.py, text_encoder.py (chờ mở rộng)
│   ├── models/         # baseline.py, model_factory.py
│   ├── training/       # trainer.py, losses.py
│   ├── evaluation/     # metrics.py, summary.py
│   └── utils/          # seed.py, logger.py
├── experiments/        # Kịch bản chạy thử nghiệm
├── outputs/            # Kết quả từng lần chạy
├── main.py
├── requirements.txt
└── README.md
```
> Chưa cần hiện thực hết mọi module ngay — chỉ tạo cấu trúc sẵn và hoàn thiện phần cần cho baseline VIDEO.

## 6. Chuẩn hóa giao diện đầu vào & CLI
- **Không hard-code** kích thước đầu vào cố định kiểu `(T, 1024)`.
- Chuẩn hóa đầu ra của Data Module gồm:
  - `visual_features`: Đặc trưng thị giác (GoogLeNet / I3D / ...).
  - `text_features`: Đặc trưng văn bản (có thể để trống ở Bài 1, sẵn sàng cho VIDEO–TEXT sau này).
  - `segment_metadata`: Thông tin phân đoạn (biên shot, độ dài) phục vụ Knapsack và đánh giá.
- **Ví dụ gọi lệnh CLI (Hydra):**
  ```bash
  python main.py dataset=tvsum model=baseline seed=42
  python main.py dataset=tvsum model=baseline model.hidden_dim=256 seed=42
  ```
- CLI phải điều khiển toàn bộ pipeline: dữ liệu, mô hình, huấn luyện, đánh giá và lưu kết quả.

## 7. Lưu trữ kết quả & Giao thức đánh giá
- **Cấu trúc lưu trữ mỗi lần chạy:**
  ```text
  outputs/<dataset>/<model>/run_001/
  ├── config.yaml       # Dataset & version, model, seed, fold, lr, batch size, epochs, budget
  ├── metrics.json      # F1, Spearman, Kendall, thời gian train/inference, số tham số
  ├── predictions.npy   # Điểm dự đoán mức khung hình để phân tích / chạy lại Knapsack
  ├── checkpoint.pth    # Trọng số mô hình
  └── log.txt           # Nhật ký huấn luyện & đánh giá
  ```
- **Giao thức đánh giá công bằng:** Dùng **5-fold cross-validation theo video**, cố định chung fold và seed khi so sánh các mô hình.
- **Bảng tổng hợp tự động:** Gom kết quả từ `outputs/` thành bảng gồm: `Model | Dataset | F1 | Spearman | Kendall`.

## 8. Lưu ý quan trọng
- **Ưu tiên kế thừa** mã nguồn GitHub có sẵn và có hướng dẫn chạy rõ ràng; **không tự viết mô hình từ đầu**.
- Chưa yêu cầu đề xuất phương pháp mới hay tích hợp văn bản (TEXT) ở Bài 1.
- Chỉ cần chạy trước trên **1 bộ dữ liệu** để thông luồng.
- Nếu một repo quá cũ hoặc lỗi môi trường phức tạp, **chuyển sang phương pháp khác**, không mất quá nhiều thời gian sửa lỗi cài đặt.
