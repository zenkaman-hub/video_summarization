"""Tiền xử lý điểm nhãn và chia 5-Fold Cross-Validation cố định theo video (chống rò rỉ dữ liệu)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Union

import numpy as np


def normalize_scores(scores: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Chuẩn hóa min-max mảng điểm 1D về đoạn [0, 1] (tránh chia 0 nếu mảng hằng số)."""
    arr = np.asarray(scores, dtype=np.float32)
    min_val = float(arr.min())
    max_val = float(arr.max())
    denom = max_val - min_val
    if denom < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - min_val) / denom).astype(np.float32)


def create_k_fold_splits(
    video_ids: Sequence[str],
    num_folds: int = 5,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Chia K-Fold theo từng video (không chia theo frame) gắn với seed cố định."""
    unique_ids = list(dict.fromkeys(video_ids))
    n_videos = len(unique_ids)
    if num_folds < 2 or num_folds > n_videos:
        raise ValueError(f"num_folds ({num_folds}) must be in [2, {n_videos}].")

    shuffled = unique_ids[:]
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    # Phân đều các video vào từng tập test của K fold
    fold_bins: List[List[str]] = [[] for _ in range(num_folds)]
    for idx, vid in enumerate(shuffled):
        fold_bins[idx % num_folds].append(vid)

    splits: List[Dict[str, object]] = []
    for fold_idx in range(num_folds):
        test_keys = sorted(fold_bins[fold_idx])
        test_set = set(test_keys)
        train_keys = sorted(v for v in unique_ids if v not in test_set)
        splits.append(
            {
                "fold": fold_idx,
                "train_keys": train_keys,
                "test_keys": test_keys,
            }
        )

    validate_splits(splits, unique_ids)
    return splits


def validate_splits(
    splits: Sequence[Dict[str, object]],
    all_video_ids: Sequence[str],
) -> None:
    """Kiểm tra chặt chẽ bộ chia fold: train và test không trùng lặp và phủ đủ 100% video."""
    expected_set = set(all_video_ids)
    seen_test: List[str] = []

    for i, split in enumerate(splits):
        train_keys = list(split["train_keys"])
        test_keys = list(split["test_keys"])
        train_set = set(train_keys)
        test_set = set(test_keys)

        # Lưu ý: chặn tuyệt đối rò rỉ dữ liệu (cùng 1 video xuất hiện ở cả train và test)
        overlap = train_set & test_set
        if overlap:
            raise ValueError(f"Fold {i} has train/test video leakage: {overlap}")
        if train_set | test_set != expected_set:
            raise ValueError(f"Fold {i} train U test does not match full dataset.")
        seen_test.extend(test_keys)

    if len(seen_test) != len(expected_set) or set(seen_test) != expected_set:
        raise ValueError("Test folds do not form an exact disjoint partition of all videos.")


def load_or_create_splits(
    video_ids: Sequence[str],
    splits_path: Union[str, Path],
    num_folds: int = 5,
    seed: int = 42,
    force_recreate: bool = False,
) -> List[Dict[str, object]]:
    """Đọc lại splits.json nếu đã có (khớp seed & num_folds), ngược lại tự tạo và lưu cố định."""
    path = Path(splits_path)

    # Lưu ý: tái sử dụng chung 1 file splits.json giúp mọi mô hình so sánh công bằng trên cùng bộ fold
    if path.is_file() and not force_recreate:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        if isinstance(payload, dict) and "splits" in payload:
            stored_folds = int(payload.get("num_folds", len(payload["splits"])))
            stored_seed = payload.get("seed")
            splits = payload["splits"]
            if stored_folds == num_folds and stored_seed == seed:
                validate_splits(splits, video_ids)
                return splits
        elif isinstance(payload, list) and len(payload) == num_folds:
            validate_splits(payload, video_ids)
            return payload

    splits = create_k_fold_splits(video_ids=video_ids, num_folds=num_folds, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "num_folds": num_folds,
        "seed": seed,
        "num_videos": len(video_ids),
        "splits": splits,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return splits
