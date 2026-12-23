"""Vòng lặp huấn luyện & đánh giá 5-Fold Cross-Validation, đo thời gian và lưu checkpoint tốt nhất."""

from __future__ import annotations

import copy
import logging
import random
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig

from src.data import VideoSummarizationDataset
from src.evaluation import evaluate_predictions
from src.models import build_model
from src.utils import ConsoleReporter, get_module_logger, set_seed

from .losses import build_loss


def build_optimizer(model: nn.Module, cfg: DictConfig) -> torch.optim.Optimizer:
    """Khởi tạo bộ tối ưu (Adam / AdamW / SGD) theo cfg.train."""
    opt_name = str(cfg.train.get("optimizer", "adam")).strip().lower()
    lr = float(cfg.train.lr)
    weight_decay = float(cfg.train.get("weight_decay", 1e-5))
    params = [p for p in model.parameters() if p.requires_grad]

    if opt_name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if opt_name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if opt_name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{opt_name}'. Choose from: adam, adamw, sgd.")


class Trainer:
    """Quản lý toàn bộ quy trình huấn luyện, suy luận và tổng hợp chỉ số qua K-fold CV."""

    def __init__(
        self,
        cfg: DictConfig,
        device: torch.device,
        logger: Optional[logging.Logger] = None,
        console: Optional[ConsoleReporter] = None,
    ) -> None:
        """Lưu cấu hình, thiết bị chạy (CUDA/CPU), logger, console presenter và khởi tạo hàm loss."""
        self.cfg = cfg
        self.device = device
        self.logger = logger or get_module_logger("training")
        self.console = console
        self.criterion = build_loss(cfg).to(device)

    @torch.no_grad()
    def predict_videos(
        self,
        model: nn.Module,
        dataset: VideoSummarizationDataset,
        video_ids: Sequence[str],
    ) -> tuple[Dict[str, np.ndarray], float]:
        """Chạy suy luận trên danh sách video và đo chính xác tổng thời gian suy luận (giây)."""
        model.eval()
        preds: Dict[str, np.ndarray] = {}

        # Lưu ý: đồng bộ CUDA trước/sau khi đo thời gian để kết quả ms/video chính xác trên GPU
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        for vid in video_ids:
            sample = dataset.get_by_id(vid)
            visual = sample["visual_features"].to(self.device)
            scores = model(
                visual_features=visual,
                text_features=sample["text_features"],
                segment_metadata=sample["segment_metadata"],
            )
            preds[vid] = scores.detach().cpu().numpy().astype(np.float32)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        infer_sec = time.perf_counter() - t0
        return preds, infer_sec

    def train_fold(
        self,
        fold_idx: int,
        dataset: VideoSummarizationDataset,
        train_keys: Sequence[str],
        test_keys: Sequence[str],
        total_folds: int = 5,
        announce_model: bool = False,
    ) -> Dict[str, Any]:
        """Huấn luyện mới hoàn toàn 1 mô hình trên 1 fold và giữ lại checkpoint đạt F1 cao nhất."""
        # Lưu ý: đặt lại seed theo từng fold để tái lập độc lập và công bằng giữa các mô hình
        set_seed(int(self.cfg.seed) + fold_idx)

        model = build_model(self.cfg, input_dim=dataset.feature_dim).to(self.device)
        optimizer = build_optimizer(model, self.cfg)
        num_params = model.count_parameters(trainable_only=True)

        if announce_model:
            self.logger.info(
                "Model initialized: %s (trainable_params=%d, input_dim=%d)",
                self.cfg.model.name,
                num_params,
                dataset.feature_dim,
            )
            if self.console is not None:
                self.console.print_model_ready(str(self.cfg.model.name), num_params)

        fold_num = fold_idx + 1
        self.logger.info(
            "Fold %d/%d started (train=%d, test=%d)",
            fold_num,
            total_folds,
            len(train_keys),
            len(test_keys),
        )
        if self.console is not None:
            self.console.print_fold_start(
                fold_num=fold_num,
                total_folds=total_folds,
                n_train=len(train_keys),
                n_test=len(test_keys),
            )

        epochs = int(self.cfg.train.epochs)
        batch_size = max(1, int(self.cfg.train.batch_size))
        eval_metric = str(self.cfg.dataset.eval_metric)
        budget = float(self.cfg.evaluation.budget)

        best_f1 = -1.0
        best_epoch = 0
        best_eval: Dict[str, Any] = {}
        best_preds: Dict[str, np.ndarray] = {}
        best_state_dict: Optional[Dict[str, torch.Tensor]] = None
        best_infer_sec = 0.0

        log_interval = max(1, epochs // 5)
        train_order = list(train_keys)

        t_train_start = time.perf_counter()
        for epoch in range(1, epochs + 1):
            model.train()
            random.shuffle(train_order)
            epoch_losses: List[float] = []

            optimizer.zero_grad()
            for idx, vid in enumerate(train_order, start=1):
                sample = dataset.get_by_id(vid)
                visual = sample["visual_features"].to(self.device)
                target = sample["targets"]["gtscore"].to(self.device)

                scores = model(
                    visual_features=visual,
                    text_features=sample["text_features"],
                    segment_metadata=sample["segment_metadata"],
                )
                loss = self.criterion(scores, target)
                epoch_losses.append(float(loss.item()))

                # Lưu ý: tích lũy gradient giúp hỗ trợ batch_size >= 1 dù các video có độ dài T khác nhau
                scaled_loss = loss / batch_size
                scaled_loss.backward()

                if idx % batch_size == 0 or idx == len(train_order):
                    optimizer.step()
                    optimizer.zero_grad()

            # Đánh giá trên tập test của fold sau mỗi epoch
            preds, infer_sec = self.predict_videos(model, dataset, test_keys)
            eval_res = evaluate_predictions(
                predictions=preds,
                dataset=dataset,
                eval_metric=eval_metric,
                budget=budget,
            )

            is_best = eval_res["f1"] > best_f1
            if is_best:
                best_f1 = eval_res["f1"]
                best_epoch = epoch
                best_eval = eval_res
                best_preds = {k: v.copy() for k, v in preds.items()}
                best_state_dict = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                best_infer_sec = infer_sec

            mean_loss = float(np.mean(epoch_losses))
            should_report = (
                epoch == 1
                or epoch == epochs
                or epoch % log_interval == 0
                or is_best
            )
            if should_report:
                fold_elapsed = time.perf_counter() - t_train_start
                fold_eta = (
                    (fold_elapsed / epoch) * (epochs - epoch)
                    if epoch < epochs
                    else None
                )
                self.logger.info(
                    "Fold %d/%d | Epoch %d/%d completed | loss=%.5f | f1=%.4f | best_f1=%.4f (ep=%d) | rho=%.4f | tau=%.4f",
                    fold_num,
                    total_folds,
                    epoch,
                    epochs,
                    mean_loss,
                    eval_res["f1"],
                    best_f1,
                    best_epoch,
                    eval_res["spearman"],
                    eval_res["kendall"],
                )
                if self.console is not None:
                    self.console.print_epoch_progress(
                        epoch=epoch,
                        total_epochs=epochs,
                        loss=mean_loss,
                        f1=eval_res["f1"],
                        best_f1=best_f1,
                        best_epoch=best_epoch,
                        spearman=eval_res["spearman"],
                        kendall=eval_res["kendall"],
                        fold_elapsed_sec=fold_elapsed,
                        fold_eta_sec=fold_eta,
                        is_best=is_best,
                    )

        train_time_sec = time.perf_counter() - t_train_start
        self.logger.info(
            "Fold %d/%d completed in %.2fs | best_f1=%.4f (ep=%d) | precision=%.4f | recall=%.4f | rho=%.4f | tau=%.4f",
            fold_num,
            total_folds,
            train_time_sec,
            float(best_eval["f1"]),
            best_epoch,
            float(best_eval["precision"]),
            float(best_eval["recall"]),
            float(best_eval["spearman"]),
            float(best_eval["kendall"]),
        )
        return {
            "fold": fold_idx,
            "best_epoch": best_epoch,
            "f1": float(best_eval["f1"]),
            "precision": float(best_eval["precision"]),
            "recall": float(best_eval["recall"]),
            "spearman": float(best_eval["spearman"]),
            "kendall": float(best_eval["kendall"]),
            "train_time_sec": round(train_time_sec, 3),
            "inference_time_sec": round(best_infer_sec, 4),
            "num_params": num_params,
            "predictions": best_preds,
            "per_video": best_eval["per_video"],
            "state_dict": best_state_dict,
        }

    def run_cross_validation(
        self,
        dataset: VideoSummarizationDataset,
        splits: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Chạy đủ 5 fold CV, gom dự đoán của toàn bộ video và tính trung bình các độ đo."""
        fold_summaries: List[Dict[str, Any]] = []
        all_predictions: Dict[str, np.ndarray] = {}
        all_per_video: Dict[str, Dict[str, Any]] = {}

        best_overall_f1 = -1.0
        best_fold_idx = 0
        best_state_dict: Optional[Dict[str, torch.Tensor]] = None
        num_params = 0

        total_folds = len(splits)
        t_cv_start = time.perf_counter()

        for completed_idx, split in enumerate(splits, start=1):
            fold_idx = int(split["fold"])
            train_keys = split["train_keys"]
            test_keys = split["test_keys"]

            fold_res = self.train_fold(
                fold_idx=fold_idx,
                dataset=dataset,
                train_keys=train_keys,
                test_keys=test_keys,
                total_folds=total_folds,
                announce_model=(completed_idx == 1),
            )

            num_params = fold_res["num_params"]
            all_predictions.update(fold_res["predictions"])
            all_per_video.update(fold_res["per_video"])

            if fold_res["f1"] > best_overall_f1:
                best_overall_f1 = fold_res["f1"]
                best_fold_idx = fold_idx
                best_state_dict = fold_res["state_dict"]

            cv_elapsed = time.perf_counter() - t_cv_start
            cv_eta = (
                (cv_elapsed / completed_idx) * (total_folds - completed_idx)
                if completed_idx < total_folds
                else None
            )
            if self.console is not None:
                self.console.print_fold_summary(
                    fold_num=fold_idx + 1,
                    total_folds=total_folds,
                    best_f1=fold_res["f1"],
                    best_epoch=fold_res["best_epoch"],
                    precision=fold_res["precision"],
                    recall=fold_res["recall"],
                    spearman=fold_res["spearman"],
                    kendall=fold_res["kendall"],
                    fold_time_sec=fold_res["train_time_sec"],
                    cv_elapsed_sec=cv_elapsed,
                    cv_eta_sec=cv_eta,
                )

            fold_summaries.append(
                {
                    "fold": fold_idx,
                    "best_epoch": fold_res["best_epoch"],
                    "f1": round(fold_res["f1"], 6),
                    "precision": round(fold_res["precision"], 6),
                    "recall": round(fold_res["recall"], 6),
                    "spearman": round(fold_res["spearman"], 6),
                    "kendall": round(fold_res["kendall"], 6),
                    "train_time_sec": fold_res["train_time_sec"],
                    "inference_time_sec": fold_res["inference_time_sec"],
                }
            )

        f1_vals = [f["f1"] for f in fold_summaries]
        prec_vals = [f["precision"] for f in fold_summaries]
        rec_vals = [f["recall"] for f in fold_summaries]
        spearman_vals = [f["spearman"] for f in fold_summaries]
        kendall_vals = [f["kendall"] for f in fold_summaries]

        mean_f1 = float(np.mean(f1_vals))
        std_f1 = float(np.std(f1_vals))
        mean_prec = float(np.mean(prec_vals))
        std_prec = float(np.std(prec_vals))
        mean_rec = float(np.mean(rec_vals))
        std_rec = float(np.std(rec_vals))
        mean_spearman = float(np.mean(spearman_vals))
        std_spearman = float(np.std(spearman_vals))
        mean_kendall = float(np.mean(kendall_vals))
        std_kendall = float(np.std(kendall_vals))
        total_train_time = float(sum(f["train_time_sec"] for f in fold_summaries))
        total_infer_time = float(sum(f["inference_time_sec"] for f in fold_summaries))

        return {
            "mean_f1": round(mean_f1, 6),
            "std_f1": round(std_f1, 6),
            "mean_precision": round(mean_prec, 6),
            "std_precision": round(std_prec, 6),
            "mean_recall": round(mean_rec, 6),
            "std_recall": round(std_rec, 6),
            "mean_spearman": round(mean_spearman, 6),
            "std_spearman": round(std_spearman, 6),
            "mean_kendall": round(mean_kendall, 6),
            "std_kendall": round(std_kendall, 6),
            "total_train_time_sec": round(total_train_time, 3),
            "total_inference_time_sec": round(total_infer_time, 4),
            "avg_inference_time_ms_per_video": round(
                (total_infer_time / max(len(all_predictions), 1)) * 1000.0, 3
            ),
            "num_params": num_params,
            "best_fold": best_fold_idx,
            "best_fold_f1": round(float(best_overall_f1), 6),
            "folds": fold_summaries,
            "predictions": all_predictions,
            "per_video": all_per_video,
            "best_state_dict": best_state_dict,
        }
