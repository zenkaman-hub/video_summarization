"""Console output presenter separated from core training, evaluation, and export logic."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from omegaconf import DictConfig


def format_duration(seconds: Optional[float]) -> str:
    """Format elapsed or ETA seconds as HH:MM:SS or MM:SS."""
    if seconds is None or seconds < 0:
        return "--:--"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_rel_path(path: Path | str, base: Optional[Path] = None) -> str:
    """Return a clean relative path from project root when possible."""
    p = Path(path)
    root = base or Path.cwd()
    try:
        return str(p.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(p)


class _Style:
    """Minimal ANSI color helper that disables styling automatically on non-TTY or NO_COLOR."""

    def __init__(self, stream: Any = None, force_color: Optional[bool] = None) -> None:
        self.stream = stream or sys.stdout
        if force_color is not None:
            self.enabled = force_color
        else:
            is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
            no_color = bool(os.environ.get("NO_COLOR"))
            self.enabled = is_tty and not no_color

    def wrap(self, text: str, code: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self.wrap(text, "1")

    def dim(self, text: str) -> str:
        return self.wrap(text, "2")

    def cyan(self, text: str) -> str:
        return self.wrap(text, "36")

    def bold_cyan(self, text: str) -> str:
        return self.wrap(text, "1;36")

    def green(self, text: str) -> str:
        return self.wrap(text, "32")

    def bold_green(self, text: str) -> str:
        return self.wrap(text, "1;32")

    def yellow(self, text: str) -> str:
        return self.wrap(text, "33")

    def red(self, text: str) -> str:
        return self.wrap(text, "31")

    def bold_red(self, text: str) -> str:
        return self.wrap(text, "1;31")


class ConsoleReporter:
    """Structured, human-readable CLI output for single runs and Hydra sweeps."""

    WIDTH = 68

    def __init__(self, stream: Any = None, force_color: Optional[bool] = None) -> None:
        self.stream = stream or sys.stdout
        self.style = _Style(stream=self.stream, force_color=force_color)

    def _write(self, text: str = "") -> None:
        print(text, file=self.stream, flush=True)

    def _rule(self, char: str = "-") -> None:
        self._write(self.style.dim(char * self.WIDTH))

    def _section(self, title: str) -> None:
        self._write("")
        self._rule("=")
        self._write(self.style.bold_cyan(title))
        self._rule("=")

    def _ok(self, message: str) -> None:
        self._write(f"{self.style.green('[OK]')} {message}")

    def _warn(self, message: str) -> None:
        self._write(f"{self.style.yellow('[WARN]')} {message}")

    def _fail(self, message: str) -> None:
        self._write(f"{self.style.bold_red('[FAIL]')} {message}")

    # ------------------------------------------------------------------
    # 1. Run start & configuration summary
    # ------------------------------------------------------------------
    def print_run_header(
        self,
        run_id: str,
        run_dir: Path,
        cfg: DictConfig,
        device_desc: str,
        job_index: Optional[int] = None,
        total_jobs: Optional[int] = None,
    ) -> None:
        title = "VIDEO SUMMARIZATION | TRAINING"
        if job_index is not None:
            suffix = f" ({job_index}/{total_jobs})" if total_jobs else f" (Job {job_index})"
            title += suffix

        self._section(title)

        rows: List[tuple[str, str]] = [
            ("Run", f"{run_id} ({format_rel_path(run_dir)})"),
            ("Dataset", str(cfg.dataset.name)),
            ("Model", str(cfg.model.name)),
            ("Device", device_desc),
            ("Cross-val", f"{int(cfg.evaluation.folds)} Folds"),
            ("Epochs", str(int(cfg.train.epochs))),
            ("Batch size", str(int(cfg.train.batch_size))),
            ("Learning rate", f"{float(cfg.train.lr):g}"),
        ]
        optimizer = cfg.train.get("optimizer", None)
        if optimizer is not None:
            rows.append(("Optimizer", str(optimizer)))
        hidden_dim = cfg.model.get("hidden_dim", None)
        if hidden_dim is not None:
            rows.append(("Hidden dim", str(int(hidden_dim))))
        rows.append(("Seed", str(int(cfg.seed))))
        rows.append(("Export video", "enabled" if bool(cfg.evaluation.get("export_video", False)) else "disabled"))

        for label, value in rows:
            self._write(f"  {label:<14}: {value}")

        self._write("")
        self._ok("Configuration loaded (full YAML saved to run config & log file)")

    def print_dataset_validated(
        self,
        dataset_name: str,
        n_videos: int,
        feature_dim: int,
        num_folds: int,
        n_local_videos: int,
    ) -> None:
        self._ok(
            f"Dataset validated: {dataset_name} "
            f"({n_videos} videos, feature_dim={feature_dim}, {num_folds} folds, {n_local_videos} local .mp4)"
        )

    def print_model_ready(self, model_name: str, num_params: int) -> None:
        self._ok(f"Model initialized: {model_name} ({num_params:,} trainable params)")

    # ------------------------------------------------------------------
    # 2. Cross-validation & Epoch progress
    # ------------------------------------------------------------------
    def print_fold_start(self, fold_num: int, total_folds: int, n_train: int, n_test: int) -> None:
        self._write("")
        self._rule("-")
        header = f"FOLD {fold_num}/{total_folds}  |  Train: {n_train}  |  Test: {n_test}"
        self._write(self.style.bold(header))
        self._rule("-")

    def print_epoch_progress(
        self,
        epoch: int,
        total_epochs: int,
        loss: float,
        f1: float,
        best_f1: float,
        best_epoch: int,
        spearman: float,
        kendall: float,
        fold_elapsed_sec: float,
        fold_eta_sec: Optional[float],
        is_best: bool = False,
    ) -> None:
        pct = int(round((epoch / max(total_epochs, 1)) * 100))
        best_tag = self.style.green(" [BEST]") if is_best else ""
        eta_str = f" | ETA {format_duration(fold_eta_sec)}" if fold_eta_sec is not None else ""
        self._write(
            f"  Epoch {epoch:>{len(str(total_epochs))}}/{total_epochs} ({pct:3d}%){best_tag} | "
            f"Loss {loss:.5f} | F1 {f1:.4f} (best {best_f1:.4f} @ ep {best_epoch}) | "
            f"rho {spearman:.4f} | tau {kendall:.4f} | "
            f"Elapsed {format_duration(fold_elapsed_sec)}{eta_str}"
        )

    def print_fold_summary(
        self,
        fold_num: int,
        total_folds: int,
        best_f1: float,
        best_epoch: int,
        precision: float,
        recall: float,
        spearman: float,
        kendall: float,
        fold_time_sec: float,
        cv_elapsed_sec: float,
        cv_eta_sec: Optional[float],
    ) -> None:
        eta_part = f" | CV ETA: {format_duration(cv_eta_sec)}" if cv_eta_sec is not None else ""
        self._write(
            f"  {self.style.green('->')} Fold {fold_num}/{total_folds} done in {fold_time_sec:.2f}s | "
            f"Best F1: {self.style.bold(f'{best_f1:.4f}')} (ep {best_epoch}) | "
            f"P/R: {precision:.4f}/{recall:.4f} | rho: {spearman:.4f} | tau: {kendall:.4f} | "
            f"CV Elapsed: {format_duration(cv_elapsed_sec)}{eta_part}"
        )

    # ------------------------------------------------------------------
    # 3. Cross-validation summary
    # ------------------------------------------------------------------
    def print_cv_summary(
        self,
        cfg: DictConfig,
        results: Dict[str, Any],
        num_folds: int,
    ) -> None:
        self._section("CROSS-VALIDATION COMPLETED")
        self._write(
            f"  Dataset: {cfg.dataset.name} | Model: {cfg.model.name} | "
            f"Folds: {num_folds} | Selection metric: F1-score (maximize)"
        )

        self._write("")
        self._write(self.style.bold(f"  Overall Metrics (mean ± std across {num_folds} folds)"))
        f1_line = (
            f"{results['mean_f1']:.4f} ± {results['std_f1']:.4f} "
            f"({results['mean_f1'] * 100.0:.2f}%)"
        )
        self._write(f"    F1-score       : {self.style.bold_green(f1_line)}")
        self._write(f"    Precision      : {results['mean_precision']:.4f} ± {results['std_precision']:.4f}")
        self._write(f"    Recall         : {results['mean_recall']:.4f} ± {results['std_recall']:.4f}")
        self._write(f"    Spearman (rho) : {results['mean_spearman']:.4f} ± {results['std_spearman']:.4f}")
        self._write(f"    Kendall  (tau) : {results['mean_kendall']:.4f} ± {results['std_kendall']:.4f}")

        # Warn if rank correlations collapsed to 0 while F1 > 0
        if (
            results["mean_f1"] > 0.0
            and abs(results["mean_spearman"]) < 1e-12
            and abs(results["mean_kendall"]) < 1e-12
        ):
            self._write("")
            self._warn(
                "Mean Spearman and Kendall are both 0.0000 (model predictions may be constant on test videos)."
            )

        self._write("")
        self._write(self.style.bold("  Per-Fold Results"))
        self._write("    Fold   Best Ep   F1-score   Spearman   Kendall   Time (s)")
        self._write("    ----   -------   --------   --------   -------   --------")
        best_fold = int(results["best_fold"])
        for fold_info in results["folds"]:
            f_idx = int(fold_info["fold"])
            marker = " *" if f_idx == best_fold else ""
            self._write(
                f"    {f_idx + 1:<4}   {int(fold_info['best_epoch']):<7}   "
                f"{fold_info['f1']:<8.4f}   {fold_info['spearman']:<8.4f}   "
                f"{fold_info['kendall']:<7.4f}   {fold_info['train_time_sec']:<8.2f}{marker}"
            )

        self._write("")
        self._write(self.style.bold("  Performance"))
        self._write(
            f"    Best Fold      : Fold {best_fold + 1}/{num_folds} "
            f"(F1={results['best_fold_f1']:.4f}, saved to checkpoint.pth)"
        )
        self._write(f"    Parameters     : {results['num_params']:,}")
        self._write(f"    Training time  : {results['total_train_time_sec']:.2f} s")
        self._write(f"    Inference time : {results['avg_inference_time_ms_per_video']:.3f} ms/video")

    # ------------------------------------------------------------------
    # 4. Video Summary Export
    # ------------------------------------------------------------------
    def print_export_start(self, n_local_videos: int, n_total_videos: int) -> None:
        self._section("VIDEO SUMMARY EXPORT")
        if n_local_videos == 0:
            self._warn(f"No local source videos (.mp4) found (0/{n_total_videos}). Skipping export.")
        else:
            self._write(f"  Exporting summary videos for {n_local_videos}/{n_total_videos} available local videos...")

    def print_export_success(self, video_id: str, video_name: str, stats: Dict[str, Any]) -> None:
        self._write("")
        self._ok(f"{video_id}_{video_name}")
        self._write(f"     Original duration : {stats['original_duration_sec']:.1f} s")
        self._write(f"     Summary duration  : {stats['summary_duration_sec']:.1f} s")
        self._write(f"     Retained ratio    : {stats['compression_ratio'] * 100.0:.1f}%")
        self._write(f"     Output            : {format_rel_path(stats['output_video'])}")

    def print_export_failure(self, video_id: str, video_name: str, reason: str) -> None:
        self._write("")
        self._fail(f"{video_id}_{video_name}: {reason}")

    def print_export_summary(self, succeeded: int, attempted: int) -> None:
        if attempted <= 0:
            return
        self._write("")
        if succeeded == attempted:
            self._ok(f"Export completed: {succeeded}/{attempted} videos")
        else:
            self._warn(f"Export completed with errors: {succeeded}/{attempted} videos succeeded")

    # ------------------------------------------------------------------
    # 5. Run completion & artifacts
    # ------------------------------------------------------------------
    def print_run_completion(
        self,
        status: str,
        run_id: str,
        run_dir: Path,
        cfg: DictConfig,
        results: Optional[Dict[str, Any]],
        saved_artifacts: Dict[str, str],
        exported_videos: Sequence[Dict[str, Any]],
    ) -> None:
        self._section("RUN COMPLETED")
        status_styled = (
            self.style.bold_green(status) if status == "SUCCESS" else self.style.bold_red(status)
        )
        self._write(f"  Status       : {status_styled}")
        self._write(f"  Run ID       : {run_id}")
        self._write(f"  Dataset      : {cfg.dataset.name}")
        self._write(f"  Model        : {cfg.model.name}")
        if results is not None:
            self._write(f"  Mean F1      : {results['mean_f1']:.4f} ± {results['std_f1']:.4f}")
            self._write(f"  Train time   : {results['total_train_time_sec']:.2f} s")
            self._write(f"  Infer time   : {results['avg_inference_time_ms_per_video']:.3f} ms/video")

        self._write("")
        self._write(self.style.bold("  Saved artifacts"))
        label_map = [
            ("config", "Configuration"),
            ("metrics", "Metrics"),
            ("predictions", "Predictions"),
            ("checkpoint", "Best checkpoint"),
            ("log", "Log file"),
        ]
        for key, label in label_map:
            raw_path = saved_artifacts.get(key)
            if not raw_path:
                continue
            p = Path(raw_path)
            if p.exists():
                self._write(f"    {label:<16}: {format_rel_path(p)}")
            else:
                self._write(f"    {label:<16}: {self.style.red('[MISSING]')} {format_rel_path(p)}")

        if exported_videos:
            summary_dir = run_dir / "summaries"
            if summary_dir.is_dir():
                self._write(
                    f"    {'Summaries':<16}: {format_rel_path(summary_dir)} ({len(exported_videos)} .mp4)"
                )

    # ------------------------------------------------------------------
    # 6. Structured error reporting
    # ------------------------------------------------------------------
    def print_error(
        self,
        stage: str,
        target: str,
        message: str,
        log_path: Optional[Path] = None,
        will_continue: bool = False,
    ) -> None:
        self._write("")
        self._rule("!")
        self._fail(f"Error during [{stage}] on {target}")
        self._write(f"  Reason   : {message}")
        if log_path is not None:
            self._write(f"  Log file : {format_rel_path(log_path)}")
        action = "Continuing remaining jobs/items." if will_continue else "Stopping current run."
        self._write(f"  Action   : {action}")
        self._rule("!")

    # ------------------------------------------------------------------
    # 7. Hydra --multirun sweep display
    # ------------------------------------------------------------------
    def print_sweep_header(
        self,
        total_jobs: Optional[int],
        dataset_name: str,
        model_name: str,
        varying_params: Dict[str, List[str]],
    ) -> None:
        self._section("EXPERIMENT SWEEP (HYDRA MULTIRUN)")
        self._write(f"  Total jobs : {total_jobs if total_jobs is not None else 'dynamic'}")
        self._write(f"  Dataset    : {dataset_name}")
        self._write(f"  Model      : {model_name}")
        if varying_params:
            self._write("  Variable parameters:")
            for k, vals in varying_params.items():
                self._write(f"    {k:<18}: [{', '.join(vals)}]")

    def print_sweep_job_start(
        self,
        job_num: int,
        total_jobs: Optional[int],
        overrides_summary: str,
    ) -> None:
        prefix = f"[{job_num}/{total_jobs}]" if total_jobs else f"[{job_num}]"
        self._write("")
        self._write(f"{self.style.bold_cyan(prefix)} RUNNING  {overrides_summary}")

    def print_sweep_summary(
        self,
        records: List[Dict[str, Any]],
        total_elapsed_sec: float,
        output_root: Path,
    ) -> None:
        if not records:
            return

        self._section("EXPERIMENT SWEEP SUMMARY")
        n_ok = sum(1 for r in records if r["status"] == "SUCCESS")
        n_fail = len(records) - n_ok
        self._write(
            f"  Jobs: {len(records)} total | {self.style.green(f'{n_ok} succeeded')} | "
            f"{self.style.red(f'{n_fail} failed') if n_fail else '0 failed'} | "
            f"Total time: {total_elapsed_sec:.2f} s"
        )
        self._write("  Target metric: F1-score (maximize)")

        # Group by (dataset, model) so incompatible runs are not mixed in one comparison table
        groups: Dict[tuple[str, str], List[Dict[str, Any]]] = {}
        for rec in records:
            key = (str(rec["dataset"]), str(rec["model"]))
            groups.setdefault(key, []).append(rec)

        for (ds, mdl), group_recs in groups.items():
            self._write("")
            self._write(self.style.bold(f"  Group: dataset={ds} | model={mdl}"))

            # Identify parameters that actually varied in this group
            all_keys: List[str] = []
            for rec in group_recs:
                for k in rec["overrides"]:
                    if k not in all_keys:
                        all_keys.append(k)
            varying_keys = [
                k
                for k in all_keys
                if len({rec["overrides"].get(k, "") for rec in group_recs}) > 1
            ]

            best_f1: Optional[float] = None
            for rec in group_recs:
                if rec["status"] == "SUCCESS" and rec["f1"] is not None:
                    if best_f1 is None or rec["f1"] > best_f1:
                        best_f1 = rec["f1"]

            headers = ["Job", "Run"] + varying_keys + ["F1", "Spearman", "Time (s)", "Status"]
            table_rows: List[List[str]] = []
            for rec in group_recs:
                is_top = (
                    rec["status"] == "SUCCESS"
                    and best_f1 is not None
                    and rec["f1"] is not None
                    and abs(rec["f1"] - best_f1) < 1e-12
                )
                f1_str = f"{rec['f1']:.4f}" if rec["f1"] is not None else "N/A"
                if is_top:
                    f1_str += " *"
                rho_str = f"{rec['spearman']:.4f}" if rec["spearman"] is not None else "N/A"
                time_str = f"{rec['train_time_sec']:.2f}" if rec["train_time_sec"] is not None else "N/A"
                row = [
                    str(rec["job_num"]),
                    str(rec["run_id"] or "N/A"),
                    *[str(rec["overrides"].get(k, "-")) for k in varying_keys],
                    f1_str,
                    rho_str,
                    time_str,
                    str(rec["status"]),
                ]
                table_rows.append(row)

            col_widths = [
                max(len(headers[i]), *(len(r[i]) for r in table_rows))
                for i in range(len(headers))
            ]

            def _fmt_row(cells: List[str]) -> str:
                return "  | " + " | ".join(cells[i].ljust(col_widths[i]) for i in range(len(cells))) + " |"

            self._write(_fmt_row(headers))
            self._write("  |-" + "-|-".join("-" * w for w in col_widths) + "-|")
            for r in table_rows:
                self._write(_fmt_row(r))

            if best_f1 is not None:
                self._write("  (* indicates highest F1-score in this group)")

            # Warn about anomalous zero correlations
            zero_corr_runs = [
                r["run_id"]
                for r in group_recs
                if r["status"] == "SUCCESS"
                and r["f1"] is not None
                and r["f1"] > 0.0
                and r["spearman"] is not None
                and abs(r["spearman"]) < 1e-12
            ]
            if zero_corr_runs:
                self._warn(
                    f"Spearman=0.0000 detected in {', '.join(zero_corr_runs)} "
                    "(check learning rate / constant predictions)."
                )

        csv_path = output_root / "summary_table.csv"
        md_path = output_root / "summary_table.md"
        self._write("")
        if csv_path.is_file() or md_path.is_file():
            self._write("  Existing summary files:")
            if csv_path.is_file():
                self._write(f"    CSV      : {format_rel_path(csv_path)}")
            if md_path.is_file():
                self._write(f"    Markdown : {format_rel_path(md_path)}")
        self._write("  Tip: run `python experiments/summarize_results.py` to refresh summary tables.")
