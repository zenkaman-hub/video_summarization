"""Tiện ích cố định seed ngẫu nhiên giúp tái lập kết quả thực nghiệm (reproducibility)."""

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Cố định đồng bộ seed cho Python, NumPy và PyTorch (cả CPU lẫn GPU CUDA)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Lưu ý: bật deterministic giúp kết quả giữa các lần chạy ổn định hơn (tắt benchmark của cuDNN)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
