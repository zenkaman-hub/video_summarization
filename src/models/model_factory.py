"""Model Factory: đăng ký và khởi tạo mô hình động từ tên cấu hình Hydra (dễ thêm mô hình mới)."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

from omegaconf import DictConfig

from .baseline import BaseVideoSummarizer, SimpleMLP, VASNet

ModelBuilder = Callable[[DictConfig, int], BaseVideoSummarizer]
MODEL_REGISTRY: Dict[str, ModelBuilder] = {}


def register_model(name: str) -> Callable[[ModelBuilder], ModelBuilder]:
    """Decorator đăng ký hàm khởi tạo mô hình vào MODEL_REGISTRY theo tên chữ thường."""
    key = name.strip().lower()

    def decorator(fn: ModelBuilder) -> ModelBuilder:
        MODEL_REGISTRY[key] = fn
        return fn

    return decorator


@register_model("vasnet")
def _build_vasnet(cfg: DictConfig, input_dim: int) -> BaseVideoSummarizer:
    """Khởi tạo VASNet từ nhóm tham số cfg.model và input_dim động."""
    return VASNet(
        input_dim=input_dim,
        hidden_dim=int(cfg.model.get("hidden_dim", 1024)),
        dropout=float(cfg.model.get("dropout", 0.5)),
        apperture=int(cfg.model.get("apperture", -1)),
        ignore_itself=bool(cfg.model.get("ignore_itself", False)),
    )


@register_model("simple_mlp")
def _build_simple_mlp(cfg: DictConfig, input_dim: int) -> BaseVideoSummarizer:
    """Khởi tạo SimpleMLP đối chứng từ nhóm tham số cfg.model và input_dim động."""
    return SimpleMLP(
        input_dim=input_dim,
        hidden_dim=int(cfg.model.get("hidden_dim", 256)),
        dropout=float(cfg.model.get("dropout", 0.3)),
    )


def list_models() -> List[str]:
    """Trả về danh sách tên các mô hình đã đăng ký trong hệ thống."""
    return sorted(MODEL_REGISTRY.keys())


def build_model(cfg: DictConfig, input_dim: Optional[int] = None) -> BaseVideoSummarizer:
    """Khởi tạo mô hình theo cfg.model.name, ưu tiên dùng input_dim đọc động từ dataset."""
    model_name = str(cfg.model.name).strip().lower()
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{cfg.model.name}'. Available models: {list_models()}"
        )

    # Lưu ý: ưu tiên input_dim lấy trực tiếp từ dataset.feature_dim để tránh hard-code 1024
    resolved_dim = int(input_dim) if input_dim is not None else int(cfg.dataset.feature_dim)
    return MODEL_REGISTRY[model_name](cfg, resolved_dim)
