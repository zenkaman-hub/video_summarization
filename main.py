"""Điểm vào CLI chính (Hydra) điều khiển toàn bộ pipeline: nạp dữ liệu -> 5-fold CV -> xuất video -> lưu kết quả."""

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from src.data import VideoSummarizationDataset, load_or_create_splits
from src.evaluation import export_summary_video
from src.training import Trainer
from src.utils import create_run_dir, save_run_artifacts, set_seed, setup_logger


def resolve_device(device_cfg: str) -> torch.device:
    """Chọn thiết bị chạy ('auto' tự ưu tiên GPU CUDA nếu có, không thì về CPU)."""
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_cfg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_cfg)


@hydra.main(version_base=None, config_path="configs", config_name="default")
def main(cfg: DictConfig) -> None:
    """Chạy trọn vẹn 1 thí nghiệm theo cấu hình Hydra truyền từ dòng lệnh."""
    set_seed(int(cfg.seed))
    device = resolve_device(str(cfg.device))

    # Lưu ý: tạo thư mục run_xxx trước để logger ghi trực tiếp log.txt vào đúng lần chạy này
    run_dir = create_run_dir(
        root_dir=cfg.output.root_dir,
        dataset_name=cfg.dataset.name,
        model_name=cfg.model.name,
    )
    logger = setup_logger(name="video_summarization", log_file=run_dir / "log.txt")

    logger.info("=" * 65)
    logger.info("Video Summarization Framework — Experiment Run")
    logger.info("=" * 65)
    logger.info("Run directory   : %s", run_dir)
    logger.info(
        "Device          : %s%s",
        device,
        f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "",
    )
    logger.info("Configuration   :\n%s", OmegaConf.to_yaml(cfg, resolve=True).strip())

    # 1. Nạp dữ liệu chuẩn hóa và bộ chia 5-fold cố định theo video
    dataset = VideoSummarizationDataset(
        h5_path=cfg.dataset.h5_path,
        info_path=cfg.dataset.get("info_path", None),
        video_dir=cfg.dataset.get("video_dir", None),
    )
    splits = load_or_create_splits(
        video_ids=dataset.video_ids,
        splits_path=cfg.dataset.splits_path,
        num_folds=int(cfg.evaluation.folds),
        seed=int(cfg.seed),
    )
    logger.info(
        "Dataset loaded  : %s | %d videos | feature_dim=%d | %d folds (%d local .mp4)",
        cfg.dataset.name,
        len(dataset),
        dataset.feature_dim,
        len(splits),
        dataset.count_available_videos(),
    )

    # 2. Huấn luyện và đánh giá 5-fold CV (F1, Spearman, Kendall)
    trainer = Trainer(cfg=cfg, device=device, logger=logger)
    results = trainer.run_cross_validation(dataset=dataset, splits=splits)

    logger.info("=" * 65)
    logger.info("5-FOLD CROSS-VALIDATION SUMMARY (%s | %s)", cfg.dataset.name, cfg.model.name)
    logger.info("=" * 65)
    logger.info("  Mean F1-score  : %.4f (%.2f%%)", results["mean_f1"], results["mean_f1"] * 100.0)
    logger.info("  Mean Precision : %.4f", results["mean_precision"])
    logger.info("  Mean Recall    : %.4f", results["mean_recall"])
    logger.info("  Mean Spearman  : %.4f", results["mean_spearman"])
    logger.info("  Mean Kendall   : %.4f", results["mean_kendall"])
    logger.info("  Parameters     : %s", f"{results['num_params']:,}")
    logger.info("  Train time     : %.2fs", results["total_train_time_sec"])
    logger.info("  Inference time : %.3f ms/video", results["avg_inference_time_ms_per_video"])

    # 3. Xuất video tóm tắt .mp4 (chỉ chạy khi bật evaluation.export_video=true)
    exported_videos = []
    if bool(cfg.evaluation.get("export_video", False)):
        summary_dir = run_dir / "summaries"
        for vid, vinfo in results["per_video"].items():
            sample = dataset.get_by_id(vid)
            if sample["video_path"] is None:
                continue
            out_mp4 = summary_dir / f"{vid}_{sample['video_name']}_summary.mp4"
            stats = export_summary_video(
                video_path=sample["video_path"],
                machine_summary=vinfo["machine_summary"],
                output_path=out_mp4,
            )
            exported_videos.append(stats)
            logger.info(
                "  Exported MP4   : %s (%.1fs -> %.1fs, ratio=%.1f%%)",
                stats["output_video"],
                stats["original_duration_sec"],
                stats["summary_duration_sec"],
                stats["compression_ratio"] * 100.0,
            )
        if not exported_videos:
            logger.warning("export_video=true but no local .mp4 files found in %s", cfg.dataset.video_dir)

    # 4. Lưu đủ 5 tệp bắt buộc (config.yaml, metrics.json, predictions.npy, checkpoint.pth, log.txt)
    saved = save_run_artifacts(
        run_dir=run_dir,
        cfg=cfg,
        results=results,
        exported_videos=exported_videos,
    )
    logger.info("Saved run artifacts to %s: %s", run_dir, ", ".join(saved.keys()))


if __name__ == "__main__":
    main()
