"""Các độ đo đánh giá chất lượng tóm tắt video: F1-score (keyshot), Spearman rho và Kendall tau."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.stats import kendalltau, spearmanr

from .summary import generate_summary


def evaluate_f1(
    machine_summary: np.ndarray,
    user_summary: np.ndarray,
    eval_metric: str = "avg",
) -> Tuple[float, float, float]:
    """Tính F1, Precision, Recall giữa tóm tắt máy và nhiều người chấm ('avg' cho TVSum, 'max' cho SumMe)."""
    pred = np.asarray(machine_summary, dtype=np.float32).copy().reshape(-1)
    users = np.asarray(user_summary, dtype=np.float32).copy()
    n_users, n_frames = users.shape

    pred = (pred > 0).astype(np.float32)
    users = (users > 0).astype(np.float32)

    if len(pred) > n_frames:
        pred = pred[:n_frames]
    elif len(pred) < n_frames:
        pred = np.concatenate([pred, np.zeros(n_frames - len(pred), dtype=np.float32)])

    f_scores = []
    precisions = []
    recalls = []

    pred_sum = float(pred.sum())
    for u in range(n_users):
        gt = users[u]
        overlap = float((pred * gt).sum())
        prec = overlap / (pred_sum + 1e-8)
        rec = overlap / (float(gt.sum()) + 1e-8)
        f1 = 0.0 if (prec + rec) == 0.0 else (2.0 * prec * rec) / (prec + rec)
        f_scores.append(f1)
        precisions.append(prec)
        recalls.append(rec)

    # Lưu ý: chuẩn bài báo TVSum lấy trung bình (avg) qua 20 người, còn SumMe lấy lớn nhất (max)
    if eval_metric == "avg":
        return float(np.mean(f_scores)), float(np.mean(precisions)), float(np.mean(recalls))
    if eval_metric == "max":
        best_idx = int(np.argmax(f_scores))
        return float(f_scores[best_idx]), float(precisions[best_idx]), float(recalls[best_idx])

    raise ValueError(f"Unsupported eval_metric '{eval_metric}'. Expected 'avg' or 'max'.")


def evaluate_rank_correlation(
    pred_scores: np.ndarray,
    gt_scores: np.ndarray,
) -> Tuple[float, float]:
    """Tính tương quan xếp hạng Spearman (rho) và Kendall (tau) giữa điểm dự đoán và điểm gốc."""
    pred = np.asarray(pred_scores, dtype=np.float64).reshape(-1)
    gt = np.asarray(gt_scores, dtype=np.float64).reshape(-1)
    min_len = min(len(pred), len(gt))
    pred, gt = pred[:min_len], gt[:min_len]

    # Lưu ý: trả về 0.0 thay vì NaN nếu mô hình dự đoán ra mảng hằng số (std == 0)
    if min_len < 2 or np.std(pred) < 1e-12 or np.std(gt) < 1e-12:
        return 0.0, 0.0

    rho_res = spearmanr(pred, gt)
    tau_res = kendalltau(pred, gt)
    rho = 0.0 if np.isnan(rho_res.statistic) else float(rho_res.statistic)
    tau = 0.0 if np.isnan(tau_res.statistic) else float(tau_res.statistic)
    return rho, tau


def evaluate_predictions(
    predictions: Dict[str, np.ndarray],
    dataset: Any,
    eval_metric: str = "avg",
    budget: float = 0.15,
) -> Dict[str, Any]:
    """Chấm điểm trọn bộ các video dự đoán: tạo Knapsack summary -> tính F1, Spearman, Kendall."""
    f1_list, prec_list, rec_list = [], [], []
    spearman_list, kendall_list = [], []
    per_video: Dict[str, Dict[str, Any]] = {}

    for vid, pred_scores in predictions.items():
        sample = dataset.get_by_id(vid)
        meta = sample["segment_metadata"]
        targets = sample["targets"]

        machine_summary = generate_summary(
            ypred=pred_scores,
            change_points=meta["change_points"],
            n_frames=meta["n_frames"],
            n_frame_per_seg=meta["n_frame_per_seg"],
            picks=meta["picks"],
            budget=budget,
        )
        f1, prec, rec = evaluate_f1(
            machine_summary=machine_summary,
            user_summary=targets["user_summary"],
            eval_metric=eval_metric,
        )
        rho, tau = evaluate_rank_correlation(
            pred_scores=pred_scores,
            gt_scores=targets["gtscore_raw"],
        )

        f1_list.append(f1)
        prec_list.append(prec)
        rec_list.append(rec)
        spearman_list.append(rho)
        kendall_list.append(tau)

        per_video[vid] = {
            "video_name": sample["video_name"],
            "f1": f1,
            "precision": prec,
            "recall": rec,
            "spearman": rho,
            "kendall": tau,
            "machine_summary": machine_summary,
        }

    return {
        "f1": float(np.mean(f1_list)) if f1_list else 0.0,
        "precision": float(np.mean(prec_list)) if prec_list else 0.0,
        "recall": float(np.mean(rec_list)) if rec_list else 0.0,
        "spearman": float(np.mean(spearman_list)) if spearman_list else 0.0,
        "kendall": float(np.mean(kendall_list)) if kendall_list else 0.0,
        "per_video": per_video,
    }
