"""Data Module chuẩn hóa: đọc đặc trưng & nhãn từ file .h5 (TVSum/SumMe) theo giao diện đa phương thức."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocessing import normalize_scores


def _natural_sort_key(video_id: str) -> tuple:
    """Sắp xếp tên video theo thứ tự số tự nhiên (video_1, video_2, ..., video_10)."""
    parts = re.split(r"(\d+)", video_id)
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)


def _load_tvsum_info(info_path: Optional[Union[str, Path]]) -> Dict[str, str]:
    """Đọc file ydata-tvsum50-info.tsv để ánh xạ video_1..video_50 sang YouTube ID gốc."""
    if info_path is None:
        return {}
    path = Path(info_path)
    if not path.is_file():
        return {}

    mapping: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for idx, row in enumerate(reader, start=1):
            yt_id = row.get("video_id", "").strip()
            if yt_id:
                mapping[f"video_{idx}"] = yt_id
    return mapping


def _decode_h5_string(value: Any) -> str:
    """Giải mã an toàn chuỗi bytes/ndarray lưu trong file HDF5 thành str Python."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    if isinstance(value, np.ndarray):
        item = value.item() if value.ndim == 0 else value[0]
        return item.decode("utf-8", errors="ignore") if isinstance(item, bytes) else str(item)
    return str(value)


class VideoSummarizationDataset(Dataset):
    """Dataset PyTorch chuẩn hóa cho SumMe/TVSum, đọc động feature_dim và chừa sẵn text_features=None."""

    def __init__(
        self,
        h5_path: Union[str, Path],
        video_ids: Optional[Sequence[str]] = None,
        info_path: Optional[Union[str, Path]] = None,
        video_dir: Optional[Union[str, Path]] = None,
        normalize_gtscore: bool = True,
    ) -> None:
        """Nạp toàn bộ mẫu video từ file .h5 vào RAM (gọn ~37-125 MB) để train 5-fold nhanh."""
        self.h5_path = Path(h5_path)
        if not self.h5_path.is_file():
            raise FileNotFoundError(f"HDF5 dataset file not found: {self.h5_path}")

        self.video_dir = Path(video_dir) if video_dir is not None else None
        self.normalize_gtscore = normalize_gtscore
        self._info_map = _load_tvsum_info(info_path)

        self._samples: Dict[str, Dict[str, Any]] = {}
        with h5py.File(self.h5_path, "r") as h5f:
            all_keys = sorted(list(h5f.keys()), key=_natural_sort_key)
            selected_keys = list(video_ids) if video_ids is not None else all_keys

            for vid in selected_keys:
                if vid not in h5f:
                    raise KeyError(f"Video key '{vid}' not found in {self.h5_path}")
                grp = h5f[vid]

                features = np.asarray(grp["features"][...], dtype=np.float32)
                gtscore_raw = np.asarray(grp["gtscore"][...], dtype=np.float32)
                # Lưu ý: chuẩn hóa gtscore về [0, 1] cho hàm loss MSE, vẫn giữ gtscore_raw cho Spearman/Kendall
                gtscore_norm = (
                    normalize_scores(gtscore_raw) if self.normalize_gtscore else gtscore_raw.copy()
                )
                user_summary = np.asarray(grp["user_summary"][...], dtype=np.float32)
                change_points = np.asarray(grp["change_points"][...], dtype=np.int64)
                n_frame_per_seg = np.asarray(grp["n_frame_per_seg"][...], dtype=np.int64)
                picks = np.asarray(grp["picks"][...], dtype=np.int64)
                n_frames = int(grp["n_frames"][()])
                n_steps = int(grp["n_steps"][()]) if "n_steps" in grp else int(features.shape[0])

                # Ghép tên video gốc (TVSum lấy từ .tsv, SumMe lấy từ trường video_name trong .h5)
                if vid in self._info_map:
                    video_name = self._info_map[vid]
                elif "video_name" in grp:
                    video_name = _decode_h5_string(grp["video_name"][()])
                else:
                    video_name = vid

                video_path = self._resolve_video_path(video_name, vid)

                self._samples[vid] = {
                    "video_id": vid,
                    "video_name": video_name,
                    "video_path": video_path,
                    "visual_features": torch.from_numpy(features),
                    "text_features": None,  # Chừa sẵn cho nhánh VIDEO-TEXT sau này
                    "segment_metadata": {
                        "change_points": change_points,
                        "n_frames": n_frames,
                        "n_frame_per_seg": n_frame_per_seg,
                        "picks": picks,
                        "n_steps": n_steps,
                    },
                    "targets": {
                        "gtscore": torch.from_numpy(gtscore_norm),
                        "gtscore_raw": gtscore_raw,
                        "user_summary": user_summary,
                    },
                }

        self.video_ids: List[str] = list(self._samples.keys())
        if not self.video_ids:
            raise ValueError(f"No videos loaded from {self.h5_path}")

        # Lưu ý: đọc động feature_dim từ dữ liệu thực tế, không hard-code 1024
        first_feat = self._samples[self.video_ids[0]]["visual_features"]
        self.feature_dim: int = int(first_feat.shape[-1])

    def _resolve_video_path(self, video_name: str, video_id: str) -> Optional[str]:
        """Tìm file video gốc (.mp4/.avi) tương ứng trong video_dir nếu có để xuất video tóm tắt."""
        if self.video_dir is None or not self.video_dir.is_dir():
            return None
        for stem in (video_name, video_id):
            for ext in (".mp4", ".avi", ".webm", ".mkv"):
                candidate = self.video_dir / f"{stem}{ext}"
                if candidate.is_file():
                    return str(candidate)
        return None

    def __len__(self) -> int:
        """Trả về tổng số video trong bộ dữ liệu."""
        return len(self.video_ids)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Lấy mẫu video theo chỉ số index."""
        return self._samples[self.video_ids[index]]

    def get_by_id(self, video_id: str) -> Dict[str, Any]:
        """Lấy mẫu video trực tiếp theo mã video_id (VD: 'video_1')."""
        return self._samples[video_id]

    def subset(self, video_ids: Sequence[str]) -> "VideoSummarizationSubset":
        """Tạo tập con (train hoặc test fold) tham chiếu tới bộ dữ liệu gốc."""
        return VideoSummarizationSubset(self, video_ids)

    def count_available_videos(self) -> int:
        """Đếm số lượng video có sẵn file .mp4 gốc trên đĩa."""
        return sum(1 for s in self._samples.values() if s["video_path"] is not None)


class VideoSummarizationSubset(Dataset):
    """Lớp bọc nhẹ đại diện cho tập con train/test của 1 fold mà không nhân đôi bộ nhớ."""

    def __init__(self, parent: VideoSummarizationDataset, video_ids: Sequence[str]) -> None:
        """Lưu tham chiếu dataset cha và danh sách video_ids thuộc tập con."""
        self.parent = parent
        self.video_ids = list(video_ids)
        self.feature_dim = parent.feature_dim

    def __len__(self) -> int:
        """Trả về số video trong tập con."""
        return len(self.video_ids)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Lấy mẫu video thứ index từ dataset cha."""
        return self.parent.get_by_id(self.video_ids[index])


def video_collate_fn(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Giữ nguyên batch dạng list dict vì mỗi video có độ dài khung hình T khác nhau."""
    return batch
