"""Định nghĩa giao diện mô hình chuẩn (BaseVideoSummarizer) cùng VASNet baseline và SimpleMLP đối chứng."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseVideoSummarizer(nn.Module, ABC):
    """Lớp cơ sở trừu tượng bắt buộc mọi mô hình tuân theo chung 1 giao diện đầu vào/đầu ra."""

    @abstractmethod
    def forward(
        self,
        visual_features: torch.Tensor,
        text_features: Optional[torch.Tensor] = None,
        segment_metadata: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """Dự đoán điểm quan trọng mức khung hình trong [0, 1] (nhận [T, D] hoặc [B, T, D])."""

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Đếm tổng số lượng tham số (mặc định chỉ tính tham số có huấn luyện)."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


def _init_vasnet_weights(module: nn.Module) -> None:
    """Khởi tạo trọng số Xavier uniform và bias=0.1 cho các lớp Linear theo đúng bài báo VASNet."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight, gain=math.sqrt(2.0))
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.1)


class SelfAttention(nn.Module):
    """Khối Self-Attention của VASNet, nâng cấp hỗ trợ input_dim và hidden_dim động."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float = 0.5,
        apperture: int = -1,
        ignore_itself: bool = False,
    ) -> None:
        """Khởi tạo các phép chiếu Q, K, V và lớp chiếu ngược về input_dim để cộng residual."""
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.apperture = apperture
        self.ignore_itself = ignore_itself

        self.K = nn.Linear(in_features=input_dim, out_features=hidden_dim, bias=False)
        self.Q = nn.Linear(in_features=input_dim, out_features=hidden_dim, bias=False)
        self.V = nn.Linear(in_features=input_dim, out_features=hidden_dim, bias=False)
        # Lưu ý: output_linear chiếu hidden_dim -> input_dim giúp residual (y + x) luôn khớp kích thước
        self.output_linear = nn.Linear(in_features=hidden_dim, out_features=input_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Tính attention toàn cục giữa tất cả T khung hình của 1 video [T, D_v]."""
        seq_len = x.shape[0]
        device = x.device

        K = self.K(x)         # [T, H]
        Q = self.Q(x) * 0.06  # Lưu ý: hệ số scale 0.06 giữ đúng thiết kế gốc của VASNet
        V = self.V(x)         # [T, H]

        logits = torch.matmul(Q, K.transpose(1, 0))  # [T, T]

        if self.ignore_itself:
            # Che đường chéo chính nếu không muốn khung hình tự chú ý vào chính nó
            diag_mask = torch.eye(seq_len, dtype=torch.bool, device=device)
            logits = logits.masked_fill(diag_mask, float("-inf"))

        if self.apperture > 0:
            # Giới hạn cửa sổ attention trong phạm vi +/- apperture khung lân cận
            ones = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
            outside_window = torch.tril(ones, -self.apperture) | torch.triu(ones, self.apperture)
            logits = logits.masked_fill(outside_window, float("-inf"))

        att_weights = F.softmax(logits, dim=-1)
        weights = self.dropout(att_weights)
        y = torch.matmul(weights, V)  # [T, H]
        y = self.output_linear(y)     # [T, D_v]

        return y, att_weights


class VASNet(BaseVideoSummarizer):
    """Mô hình baseline VASNet (Self-Attention + Residual + LayerNorm + 2-layer MLP + Sigmoid)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 1024,
        dropout: float = 0.5,
        apperture: int = -1,
        ignore_itself: bool = False,
    ) -> None:
        """Khởi tạo kiến trúc VASNet động theo input_dim và hidden_dim (không fix cứng 1024)."""
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.att = SelfAttention(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            apperture=apperture,
            ignore_itself=ignore_itself,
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
        """Lan truyền xuôi cho 1 video [T, D_v] -> vector điểm quan trọng [T] trong [0, 1]."""
        y, _ = self.att(x)
        y = y + x  # Kết nối tắt (Residual connection)
        y = self.dropout(y)
        y = self.layer_norm_y(y)

        # Bộ hồi quy điểm quan trọng 2 lớp tuyến tính
        y = self.ka(y)
        y = self.relu(y)
        y = self.dropout(y)
        y = self.layer_norm_ka(y)

        y = self.kd(y)
        scores = self.sigmoid(y).squeeze(-1)  # [T]
        return scores

    def forward(
        self,
        visual_features: torch.Tensor,
        text_features: Optional[torch.Tensor] = None,
        segment_metadata: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """Hỗ trợ cả đầu vào 1 video [T, D_v] lẫn batch video [B, T, D_v]."""
        if visual_features.ndim == 2:
            return self._forward_single(visual_features)
        if visual_features.ndim == 3:
            return torch.stack(
                [self._forward_single(visual_features[b]) for b in range(visual_features.shape[0])],
                dim=0,
            )
        raise ValueError(
            f"Expected visual_features with 2 or 3 dims ([T, D] or [B, T, D]), got {visual_features.shape}"
        )


class SimpleMLP(BaseVideoSummarizer):
    """Mô hình MLP 2 lớp gọn nhẹ dùng đối chứng để kiểm chứng khả năng đổi mô hình qua CLI."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        """Khởi tạo mạng MLP 2 lớp (Linear -> LayerNorm -> ReLU -> Dropout -> Linear -> Sigmoid)."""
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.apply(_init_vasnet_weights)

    def forward(
        self,
        visual_features: torch.Tensor,
        text_features: Optional[torch.Tensor] = None,
        segment_metadata: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """Dự đoán độc lập điểm quan trọng cho từng khung hình [T] (hoặc [B, T])."""
        if visual_features.ndim not in (2, 3):
            raise ValueError(
                f"Expected visual_features with 2 or 3 dims ([T, D] or [B, T, D]), got {visual_features.shape}"
            )
        return self.net(visual_features).squeeze(-1)
