"""Tạo bản tóm tắt video bằng thuật toán 0/1 Knapsack (ngân sách 15%) và cắt ghép xuất file .mp4."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Sequence, Union

import cv2
import numpy as np


def knapsack_dp(
    values: Sequence[float],
    weights: Sequence[int],
    capacity: int,
) -> List[int]:
    """Giải chính xác bài toán cái túi 0/1 Knapsack bằng quy hoạch động vector hóa (NumPy)."""
    n_items = len(values)
    capacity = int(capacity)
    if n_items == 0 or capacity <= 0:
        return []

    # Lưu ý: cập nhật cả hàng capacity bằng phép cắt mảng NumPy giúp nhanh hơn ~20x vòng lặp Python thuần
    dp = np.zeros(capacity + 1, dtype=np.float64)
    keep = np.zeros((n_items, capacity + 1), dtype=np.bool_)

    for i in range(n_items):
        w_i = int(weights[i])
        v_i = float(values[i])
        if w_i <= 0 or w_i > capacity or v_i <= 0.0:
            continue
        cand = dp[:-w_i] + v_i
        better = cand > dp[w_i:]
        keep[i, w_i:] = better
        dp[w_i:] = np.where(better, cand, dp[w_i:])

    # Truy vết ngược để lấy danh sách chỉ số các shot được chọn
    picks: List[int] = []
    rem = capacity
    for i in range(n_items - 1, -1, -1):
        if rem <= 0:
            break
        if keep[i, rem]:
            picks.append(i)
            rem -= int(weights[i])

    picks.sort()
    return picks


def upsample_frame_scores(
    ypred: np.ndarray,
    picks: np.ndarray,
    n_frames: int,
) -> np.ndarray:
    """Nội suy điểm dự đoán ở T khung lấy mẫu (picks) về đầy đủ n_frames khung hình gốc."""
    ypred = np.asarray(ypred, dtype=np.float32).reshape(-1)
    positions = np.asarray(picks, dtype=np.int32).reshape(-1)

    frame_scores = np.zeros(int(n_frames), dtype=np.float32)
    if len(positions) == 0:
        return frame_scores

    if positions[-1] != n_frames:
        positions = np.concatenate([positions, [int(n_frames)]])

    for i in range(len(positions) - 1):
        pos_left, pos_right = int(positions[i]), int(positions[i + 1])
        if i < len(ypred):
            frame_scores[pos_left:pos_right] = ypred[i]
        else:
            frame_scores[pos_left:pos_right] = 0.0

    return frame_scores


def generate_summary(
    ypred: np.ndarray,
    change_points: np.ndarray,
    n_frames: int,
    n_frame_per_seg: Sequence[int],
    picks: np.ndarray,
    budget: float = 0.15,
    method: str = "knapsack",
) -> np.ndarray:
    """Tính điểm trung bình từng shot, chọn shot theo ngân sách (mặc định 15%) -> vector nhị phân 0/1."""
    n_frames = int(n_frames)
    cps = np.asarray(change_points, dtype=np.int64)
    nfps = [int(x) for x in n_frame_per_seg]
    n_segs = int(cps.shape[0])

    frame_scores = upsample_frame_scores(ypred, picks, n_frames)

    seg_scores: List[float] = []
    for seg_idx in range(n_segs):
        start = int(cps[seg_idx, 0])
        end = int(cps[seg_idx, 1]) + 1
        seg_slice = frame_scores[start:end]
        seg_scores.append(float(seg_slice.mean()) if len(seg_slice) > 0 else 0.0)

    capacity = int(math.floor(n_frames * float(budget)))

    if method == "knapsack":
        selected_segs = set(knapsack_dp(seg_scores, nfps, capacity))
    elif method == "rank":
        order = np.argsort(seg_scores)[::-1].tolist()
        selected_segs = set()
        total_len = 0
        for idx in order:
            if total_len + nfps[idx] <= capacity:
                selected_segs.add(idx)
                total_len += nfps[idx]
    else:
        raise ValueError(f"Unknown summary selection method: '{method}'")

    segments: List[np.ndarray] = []
    for seg_idx in range(n_segs):
        nf = nfps[seg_idx]
        if seg_idx in selected_segs:
            segments.append(np.ones(nf, dtype=np.float32))
        else:
            segments.append(np.zeros(nf, dtype=np.float32))

    summary = np.concatenate(segments) if segments else np.zeros(n_frames, dtype=np.float32)

    # Căn chỉnh độ dài chính xác bằng n_frames để khớp với user_summary khi tính F1
    if len(summary) > n_frames:
        summary = summary[:n_frames]
    elif len(summary) < n_frames:
        summary = np.concatenate([summary, np.zeros(n_frames - len(summary), dtype=np.float32)])

    return summary


def export_summary_video(
    video_path: Union[str, Path],
    machine_summary: np.ndarray,
    output_path: Union[str, Path],
) -> Dict[str, object]:
    """Cắt và ghép các khung hình được chọn (machine_summary > 0) từ video gốc ra file .mp4 mới."""
    src_path = Path(video_path)
    dst_path = Path(output_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source video not found: {src_path}")

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video with OpenCV: {src_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    # Lưu ý: dùng codec mp4v của OpenCV (tương thích sẵn trên Windows, không cần cài thêm ffmpeg)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dst_path), fourcc, fps, (width, height))

    summary = np.asarray(machine_summary).reshape(-1)
    summary_len = len(summary)
    total_read = 0
    written_frames = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if total_read < summary_len and summary[total_read] > 0:
                writer.write(frame)
                written_frames += 1
            total_read += 1
    finally:
        cap.release()
        writer.release()

    return {
        "source_video": str(src_path),
        "output_video": str(dst_path),
        "fps": round(float(fps), 2),
        "original_frames": total_read,
        "summary_frames": written_frames,
        "compression_ratio": round(written_frames / max(total_read, 1), 4),
        "original_duration_sec": round(total_read / max(fps, 1e-6), 2),
        "summary_duration_sec": round(written_frames / max(fps, 1e-6), 2),
    }
