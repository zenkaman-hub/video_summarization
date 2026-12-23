"""Main Hydra CLI entry point orchestrating data loading, 5-fold CV, video export, and artifact storage."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from src.data import VideoSummarizationDataset, load_or_create_splits
from src.evaluation import export_summary_video
from src.training import Trainer
from src.utils import (
    SWEEP_TRACKER,
    ConsoleReporter,
    create_run_dir,
    get_module_logger,
    save_run_artifacts,
    set_seed,
    setup_run_logging,
    teardown_run_logging,
)


def resolve_device(device_cfg: str) -> torch.device:
    """Resolve runtime device ('auto' prefers CUDA GPU when available, otherwise CPU)."""
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_cfg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_cfg)


def describe_device(device: torch.device) -> str:
    """Return a concise human-readable device description."""
    if device.type == "cuda":
        return f"CUDA - {torch.cuda.get_device_name(0)}"
    return "CPU"


@hydra.main(version_base=None, config_path="configs", config_name="default")
def main(cfg: DictConfig) -> None:
    """Execute one complete video summarization experiment run via Hydra CLI."""
    console = ConsoleReporter()
    job_num, total_jobs = SWEEP_TRACKER.begin_job(cfg=cfg, console=console)

    stage = "initialization"
    run_dir: Optional[Path] = None
    log_path: Optional[Path] = None
    runner_logger = get_module_logger("runner")

    try:
        set_seed(int(cfg.seed))
        device = resolve_device(str(cfg.device))
        device_desc = describe_device(device)

        # Create run_xxx directory first so rotating log.txt records all run events
        run_dir = create_run_dir(
            root_dir=cfg.output.root_dir,
            dataset_name=cfg.dataset.name,
            model_name=cfg.model.name,
        )
        log_path = run_dir / "log.txt"
        setup_run_logging(log_file=log_path)

        runner_logger = get_module_logger("runner")
        dataset_logger = get_module_logger("dataset")
        training_logger = get_module_logger("training")
        export_logger = get_module_logger("export")

        runner_logger.info("Training run started | run_id=%s | run_dir=%s", run_dir.name, run_dir)
        runner_logger.info("Runtime device: %s", device_desc)
        runner_logger.info("Resolved configuration:\n%s", OmegaConf.to_yaml(cfg, resolve=True).strip())

        console.print_run_header(
            run_id=run_dir.name,
            run_dir=run_dir,
            cfg=cfg,
            device_desc=device_desc,
            job_index=job_num,
            total_jobs=total_jobs,
        )

        # 1. Load standardized dataset and fixed K-fold splits
        stage = "dataset_loading"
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
        n_local_videos = dataset.count_available_videos()
        dataset_logger.info(
            "Dataset loaded: name=%s | videos=%d | feature_dim=%d | folds=%d | local_mp4=%d",
            cfg.dataset.name,
            len(dataset),
            dataset.feature_dim,
            len(splits),
            n_local_videos,
        )
        console.print_dataset_validated(
            dataset_name=str(cfg.dataset.name),
            n_videos=len(dataset),
            feature_dim=dataset.feature_dim,
            num_folds=len(splits),
            n_local_videos=n_local_videos,
        )

        # 2. Train and evaluate K-fold cross-validation
        stage = "training"
        trainer = Trainer(cfg=cfg, device=device, logger=training_logger, console=console)
        results = trainer.run_cross_validation(dataset=dataset, splits=splits)

        runner_logger.info(
            "Cross-validation completed | mean_f1=%.4f (std=%.4f) | precision=%.4f | recall=%.4f | "
            "spearman=%.4f | kendall=%.4f | best_fold=%d | params=%d | train_sec=%.2f | infer_ms=%.3f",
            results["mean_f1"],
            results["std_f1"],
            results["mean_precision"],
            results["mean_recall"],
            results["mean_spearman"],
            results["mean_kendall"],
            int(results["best_fold"]) + 1,
            results["num_params"],
            results["total_train_time_sec"],
            results["avg_inference_time_ms_per_video"],
        )
        console.print_cv_summary(cfg=cfg, results=results, num_folds=len(splits))

        # 3. Export summary .mp4 videos when enabled
        exported_videos: List[Dict[str, Any]] = []
        if bool(cfg.evaluation.get("export_video", False)):
            stage = "export"
            console.print_export_start(n_local_videos=n_local_videos, n_total_videos=len(dataset))
            if n_local_videos == 0:
                export_logger.warning(
                    "export_video=true but no local .mp4 files found in %s",
                    cfg.dataset.video_dir,
                )
            else:
                summary_dir = run_dir / "summaries"
                attempted = 0
                for vid, vinfo in results["per_video"].items():
                    sample = dataset.get_by_id(vid)
                    if sample["video_path"] is None:
                        continue
                    attempted += 1
                    out_mp4 = summary_dir / f"{vid}_{sample['video_name']}_summary.mp4"
                    try:
                        stats = export_summary_video(
                            video_path=sample["video_path"],
                            machine_summary=vinfo["machine_summary"],
                            output_path=out_mp4,
                        )
                        exported_videos.append(stats)
                        export_logger.info(
                            "Exported summary video: %s (%.1fs -> %.1fs, ratio=%.1f%%)",
                            stats["output_video"],
                            stats["original_duration_sec"],
                            stats["summary_duration_sec"],
                            stats["compression_ratio"] * 100.0,
                        )
                        console.print_export_success(
                            video_id=vid,
                            video_name=sample["video_name"],
                            stats=stats,
                        )
                    except Exception as export_exc:
                        export_logger.exception(
                            "Failed to export summary video for %s (%s)",
                            vid,
                            sample["video_name"],
                        )
                        console.print_export_failure(
                            video_id=vid,
                            video_name=sample["video_name"],
                            reason=str(export_exc),
                        )
                console.print_export_summary(succeeded=len(exported_videos), attempted=attempted)

        # 4. Persist run artifacts (config.yaml, metrics.json, predictions.npy, checkpoint.pth, log.txt)
        stage = "saving_artifacts"
        saved = save_run_artifacts(
            run_dir=run_dir,
            cfg=cfg,
            results=results,
            exported_videos=exported_videos,
        )
        runner_logger.info("Saved run artifacts to %s: %s", run_dir, ", ".join(saved.keys()))
        runner_logger.info("Training run completed | status=SUCCESS | run_id=%s", run_dir.name)

        console.print_run_completion(
            status="SUCCESS",
            run_id=run_dir.name,
            run_dir=run_dir,
            cfg=cfg,
            results=results,
            saved_artifacts=saved,
            exported_videos=exported_videos,
        )
        SWEEP_TRACKER.record_job(
            job_num=job_num,
            run_id=run_dir.name,
            cfg=cfg,
            status="SUCCESS",
            results=results,
        )

    except Exception as exc:
        run_id = run_dir.name if run_dir is not None else "uninitialized"
        runner_logger.exception("Run failed during stage=%s | run_id=%s", stage, run_id)
        console.print_error(
            stage=stage,
            target=f"run={run_id} (dataset={cfg.dataset.name}, model={cfg.model.name})",
            message=str(exc),
            log_path=log_path,
            will_continue=False,
        )
        SWEEP_TRACKER.record_job(
            job_num=job_num,
            run_id=run_dir.name if run_dir is not None else None,
            cfg=cfg,
            status="FAILED",
            results=None,
            error=f"[{stage}] {exc}",
        )
        raise
    finally:
        teardown_run_logging()


if __name__ == "__main__":
    main()
