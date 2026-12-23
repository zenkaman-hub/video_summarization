"""In-process Hydra --multirun sweep tracker (presentation only; Hydra still orchestrates jobs)."""

from __future__ import annotations

import atexit
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from omegaconf import DictConfig

from .console import ConsoleReporter


def _parse_overrides(overrides: List[str]) -> Dict[str, str]:
    """Parse Hydra task overrides ['a=1', 'b=2'] into an ordered dict."""
    parsed: Dict[str, str] = {}
    for item in overrides:
        if "=" in item:
            k, v = item.split("=", 1)
            parsed[k.strip()] = v.strip()
    return parsed


def _extract_varying_params_from_hydra(hydra_cfg: Any) -> tuple[Optional[int], Dict[str, List[str]]]:
    """Infer sweep parameter lists and total job count from Hydra sweeper config if available."""
    varying: Dict[str, List[str]] = {}
    try:
        sweeper_params = hydra_cfg.sweeper.params
        if sweeper_params:
            for k, v in sweeper_params.items():
                parts = [p.strip() for p in str(v).split(",") if p.strip()]
                if len(parts) > 1:
                    varying[str(k)] = parts
    except Exception:
        pass

    # Fallback: inspect original CLI overrides for comma-separated sweep values
    if not varying:
        try:
            for item in hydra_cfg.overrides.task:
                if "=" in item:
                    k, v = item.split("=", 1)
                    if "," in v:
                        parts = [p.strip() for p in v.split(",") if p.strip()]
                        if len(parts) > 1:
                            varying[k.strip()] = parts
        except Exception:
            pass

    if varying:
        total = 1
        for vals in varying.values():
            total *= len(vals)
        return total, varying
    return None, varying


class SweepTracker:
    """Tracks Hydra --multirun jobs in the current process and prints a summary on exit."""

    def __init__(self) -> None:
        self.active: bool = False
        self.started_at: float = 0.0
        self.total_jobs: Optional[int] = None
        self.varying_params: Dict[str, List[str]] = {}
        self.records: List[Dict[str, Any]] = []
        self.output_root: Path = Path("outputs")
        self._atexit_registered: bool = False
        self._console: Optional[ConsoleReporter] = None

    def begin_job(self, cfg: DictConfig, console: ConsoleReporter) -> tuple[Optional[int], Optional[int]]:
        """Detect Hydra multirun mode and print sweep header / job banner. Returns (job_num, total_jobs)."""
        try:
            from hydra.core.hydra_config import HydraConfig
            from hydra.types import RunMode

            hydra_cfg = HydraConfig.get()
            is_multirun = hydra_cfg.mode == RunMode.MULTIRUN
        except Exception:
            return None, None

        if not is_multirun:
            return None, None

        self._console = console
        self.output_root = Path(cfg.output.root_dir)
        job_num = int(hydra_cfg.job.num) + 1
        task_overrides = list(hydra_cfg.overrides.task)

        if not self.active:
            self.active = True
            self.started_at = time.perf_counter()
            self.total_jobs, self.varying_params = _extract_varying_params_from_hydra(hydra_cfg)
            console.print_sweep_header(
                total_jobs=self.total_jobs,
                dataset_name=str(cfg.dataset.name),
                model_name=str(cfg.model.name),
                varying_params=self.varying_params,
            )
            if not self._atexit_registered:
                atexit.register(self.finalize)
                self._atexit_registered = True

        override_summary = " | ".join(task_overrides) if task_overrides else "default config"
        console.print_sweep_job_start(
            job_num=job_num,
            total_jobs=self.total_jobs,
            overrides_summary=override_summary,
        )
        return job_num, self.total_jobs

    def record_job(
        self,
        job_num: Optional[int],
        run_id: Optional[str],
        cfg: DictConfig,
        status: str,
        results: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        """Record completion status and metrics for the current multirun job."""
        if not self.active or job_num is None:
            return

        overrides_dict: Dict[str, str] = {}
        try:
            from hydra.core.hydra_config import HydraConfig

            overrides_dict = _parse_overrides(list(HydraConfig.get().overrides.task))
        except Exception:
            pass

        self.records.append(
            {
                "job_num": job_num,
                "run_id": run_id,
                "dataset": str(cfg.dataset.name),
                "model": str(cfg.model.name),
                "overrides": overrides_dict,
                "f1": float(results["mean_f1"]) if results is not None else None,
                "spearman": float(results["mean_spearman"]) if results is not None else None,
                "kendall": float(results["mean_kendall"]) if results is not None else None,
                "train_time_sec": float(results["total_train_time_sec"]) if results is not None else None,
                "status": status,
                "error": error,
            }
        )

    def finalize(self) -> None:
        """Print consolidated sweep summary table when all Hydra multirun jobs exit."""
        if not self.active or not self.records or self._console is None:
            return
        total_elapsed = time.perf_counter() - self.started_at
        self._console.print_sweep_summary(
            records=self.records,
            total_elapsed_sec=total_elapsed,
            output_root=self.output_root,
        )
        self.active = False


SWEEP_TRACKER = SweepTracker()
