"""Khung chờ sẵn (placeholder) cho bộ trích xuất đặc trưng văn bản (RoBERTa/CLIP) khi mở rộng VIDEO-TEXT."""


class TextEncoder:
    """Giao diện chuẩn cho nhánh văn bản (chưa dùng ở Bài 1, giữ chỗ cho bài sau)."""

    def __init__(self, model_name: str = "roberta-base"):
        """Khởi tạo tên mô hình ngôn ngữ sẽ dùng cho nhánh TEXT."""
        self.model_name = model_name

    def encode(self, texts):
        """Mã hóa câu mô tả/phụ đề thành vector đặc trưng văn bản."""
        raise NotImplementedError(
            "TextEncoder is reserved for future VIDEO-TEXT multimodal experiments."
        )
