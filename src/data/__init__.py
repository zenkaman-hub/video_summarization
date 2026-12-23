"""Data loading and 5-fold cross-validation utilities."""

from .dataset import VideoSummarizationDataset, video_collate_fn
from .preprocessing import (
    create_k_fold_splits,
    load_or_create_splits,
    normalize_scores,
    validate_splits,
)

__all__ = [
    "VideoSummarizationDataset",
    "video_collate_fn",
    "create_k_fold_splits",
    "load_or_create_splits",
    "normalize_scores",
    "validate_splits",
]
