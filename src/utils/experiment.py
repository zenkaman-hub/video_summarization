"""Quản lý thư mục thí nghiệm tự tăng outputs/<dataset>/<model>/run_xxx/ và lưu 5 tệp kết quả bắt buộc."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf


def create_run_dir(
    root_dir: Union[str, Path],
    dataset_name: str,
    model_name: str,
) -> Path:
    """Tự động tạo thư mục run_001, run_002... tiếp theo, tuyệt đối không ghi đè lần chạy cũ."""
    base_dir = Path(root_dir) / str(dataset_name).lower() / str(model_name).lower()
    base_dir.mkdir(parents=True, exist_ok=True)

    pattern = re.compile(r"^run_(\d+)$")
    existing_nums = []
    for child in base_dir.iterdir():
        if child.is_dir():
            match = pattern.match(child.name)
            if match:
                existing_nums.append(int(match.group(1)))

    next_idx = (max(existing_nums) + 1) if existing_nums else 1
    run_dir = base_dir / f"run_{next_idx:03d}"
    # Lưu ý: exist_ok=False đảm bảo an toàn không bao giờ ghi đè thư mục đã tồn tại
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def save_run_artifacts(
    run_dir: Path,
    cfg: DictConfig,
    results: Dict[str, Any],
    exported_videos: list[Dict[str, Any]] | None = None,
) -> Dict[str, str]:
    """Lưu đủ các tệp kết quả của 1 lần chạy: config.yaml, metrics.json, predictions.npy, checkpoint.pth."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Lưu toàn bộ cấu hình đã hợp nhất
    config_path = run_dir / "config.yaml"
    config_path.write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")

    # 2. Lưu các chỉ số đánh giá (từng fold & trung bình) cùng thời gian, số tham số
    metrics_payload = {
        "status": "SUCCESS",
        "run_dir": str(run_dir),
        "dataset": str(cfg.dataset.name),
        "dataset_version": str(cfg.dataset.get("version", "")),
        "model": str(cfg.model.name),
        "hidden_dim": int(cfg.model.get("hidden_dim", 0)),
        "modality": str(cfg.get("modality", "video")),
        "seed": int(cfg.seed),
        "lr": float(cfg.train.lr),
        "batch_size": int(cfg.train.batch_size),
        "epochs": int(cfg.train.epochs),
        "budget": float(cfg.evaluation.budget),
        "num_folds": int(cfg.evaluation.folds),
        "mean_f1": float(results["mean_f1"]),
        "std_f1": float(results.get("std_f1", 0.0)),
        "mean_precision": float(results["mean_precision"]),
        "std_precision": float(results.get("std_precision", 0.0)),
        "mean_recall": float(results["mean_recall"]),
        "std_recall": float(results.get("std_recall", 0.0)),
        "mean_spearman": float(results["mean_spearman"]),
        "std_spearman": float(results.get("std_spearman", 0.0)),
        "mean_kendall": float(results["mean_kendall"]),
        "std_kendall": float(results.get("std_kendall", 0.0)),
        "total_train_time_sec": float(results["total_train_time_sec"]),
        "total_inference_time_sec": float(results["total_inference_time_sec"]),
        "avg_inference_time_ms_per_video": float(results["avg_inference_time_ms_per_video"]),
        "num_params": int(results["num_params"]),
        "best_fold": int(results["best_fold"]),
        "best_fold_f1": float(results.get("best_fold_f1", results["mean_f1"])),
        "folds": results["folds"],
        "exported_videos": exported_videos or [],
    }
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 3. Lưu điểm dự đoán mức khung hình (phục vụ phân tích hoặc chạy lại Knapsack sau này)
    predictions_path = run_dir / "predictions.npy"
    np.save(predictions_path, results["predictions"], allow_pickle=True)

    # 4. Lưu trọng số mô hình tốt nhất kèm siêu dữ liệu
    checkpoint_path = run_dir / "checkpoint.pth"
    torch.save(
        {
            "model_name": str(cfg.model.name),
            "dataset_name": str(cfg.dataset.name),
            "best_fold": int(results["best_fold"]),
            "mean_f1": float(results["mean_f1"]),
            "state_dict": results["best_state_dict"],
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
        checkpoint_path,
    )

    return {
        "config": str(config_path),
        "metrics": str(metrics_path),
        "predictions": str(predictions_path),
        "checkpoint": str(checkpoint_path),
        "log": str(run_dir / "log.txt"),
    }
