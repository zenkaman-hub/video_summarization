"""Khung chờ sẵn (placeholder) cho bộ trích xuất đặc trưng thị giác từ video gốc (GoogLeNet/I3D/CLIP)."""


class VisualEncoder:
    """Giao diện chuẩn cho bộ trích xuất đặc trưng hình ảnh (Bài 1 dùng sẵn file .h5)."""

    def __init__(self, feature_type: str = "googlenet", feature_dim: int = 1024):
        """Khởi tạo cấu hình loại backbone và số chiều đặc trưng đầu ra."""
        self.feature_type = feature_type
        self.feature_dim = feature_dim

    def encode(self, frames):
        """Trích xuất vector đặc trưng từ chuỗi khung hình (cài đặt khi xử lý video thô)."""
        raise NotImplementedError(
            "Pre-extracted .h5 features are used in Phase 1. "
            "Implement VisualEncoder.encode() when extracting from raw videos."
        )
