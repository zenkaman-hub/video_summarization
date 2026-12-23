"""Khởi tạo hàm mất mát (Loss) cho bài toán hồi quy điểm quan trọng khung hình."""

from __future__ import annotations

import torch.nn as nn
from omegaconf import DictConfig


def build_loss(cfg: DictConfig) -> nn.Module:
    """Trả về hàm loss theo cấu hình cfg.train.loss (mặc định MSELoss cho VASNet)."""
    loss_name = str(cfg.train.get("loss", "mse")).strip().lower()
    if loss_name == "mse":
        return nn.MSELoss()
    if loss_name in ("l1", "mae"):
        return nn.L1Loss()
    if loss_name in ("huber", "smooth_l1"):
        return nn.SmoothL1Loss()
    raise ValueError(f"Unsupported loss '{loss_name}'. Choose from: mse, l1, huber.")
