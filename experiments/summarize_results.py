"""Aggregate outputs/*/*/run_* into machine-readable CSV and grouped Markdown summary tables."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


CSV_FIELDNAMES = [
    "Model",
    "Dataset",
    "Run",
    "Status",
    "Rank_In_Group",
    "F1",
    "Precision",
    "Recall",
    "Spearman",
    "Kendall",
    "Hidden_Dim",
    "LR",
    "Epochs",
    "Folds",
    "Seed",
    "Params",
    "Train_Sec",
    "Infer_Ms",
    "Run_Dir",
]

SORT_KEY_MAP = {
    "f1": ("F1", True),
    "spearman": ("Spearman", True),
    "kendall": ("Kendall", True),
    "run": ("Run", False),
}


def _opt_float(data: Dict[str, Any], key: str, ndigits: int) -> Optional[float]:
    """Extract an optional float metric without turning missing/NaN values into 0.0."""
    if key not in data or data[key] is None:
        return None
    try:
        val = float(data[key])
    except (TypeError, ValueError):
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return round(val, ndigits)


def _opt_int(data: Dict[str, Any], key: str) -> Optional[int]:
    """Extract an optional integer field without turning missing values into 0."""
    if key not in data or data[key] is None or data[key] == "":
        return None
    try:
        return int(data[key])
    except (TypeError, ValueError):
        return None


def _fmt_md_num(val: Optional[float], decimals: int) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{decimals}f}"


def _fmt_csv_val(val: Any) -> Any:
    return "" if val is None else val


def collect_runs(output_root: Path, include_failed: bool = True) -> List[Dict[str, Any]]:
    """Scan outputs/*/*/run_* directories and collect metrics without fabricating missing values."""
    rows: List[Dict[str, Any]] = []
    run_dirs = sorted(p for p in output_root.glob("*/*/run_*") if p.is_dir())

    for run_dir in run_dirs:
        metrics_file = run_dir / "metrics.json"
        inferred_model = run_dir.parent.name
        inferred_dataset = run_dir.parent.parent.name

        if not metrics_file.is_file():
            if not include_failed:
                continue
            rows.append(
                {
                    "Model": inferred_model,
                    "Dataset": inferred_dataset,
                    "Run": run_dir.name,
                    "Status": "FAILED",
                    "Rank_In_Group": None,
                    "F1": None,
                    "Precision": None,
                    "Recall": None,
                    "Spearman": None,
                    "Kendall": None,
                    "Hidden_Dim": None,
                    "LR": None,
                    "Epochs": None,
                    "Folds": None,
                    "Seed": None,
                    "Params": None,
                    "Train_Sec": None,
                    "Infer_Ms": None,
                    "Run_Dir": str(run_dir),
                }
            )
            continue

        try:
            with metrics_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            if not include_failed:
                continue
            rows.append(
                {
                    "Model": inferred_model,
                    "Dataset": inferred_dataset,
                    "Run": run_dir.name,
                    "Status": "CORRUPT",
                    "Rank_In_Group": None,
                    "F1": None,
                    "Precision": None,
                    "Recall": None,
                    "Spearman": None,
                    "Kendall": None,
                    "Hidden_Dim": None,
                    "LR": None,
                    "Epochs": None,
                    "Folds": None,
                    "Seed": None,
                    "Params": None,
                    "Train_Sec": None,
                    "Infer_Ms": None,
                    "Run_Dir": str(run_dir),
                }
            )
            continue

        f1 = _opt_float(data, "mean_f1", 4)
        status = str(data.get("status", "SUCCESS" if f1 is not None else "INCOMPLETE"))

        rows.append(
            {
                "Model": str(data.get("model", inferred_model)),
                "Dataset": str(data.get("dataset", inferred_dataset)),
                "Run": run_dir.name,
                "Status": status,
                "Rank_In_Group": None,
                "F1": f1,
                "Precision": _opt_float(data, "mean_precision", 4),
                "Recall": _opt_float(data, "mean_recall", 4),
                "Spearman": _opt_float(data, "mean_spearman", 4),
                "Kendall": _opt_float(data, "mean_kendall", 4),
                "Hidden_Dim": _opt_int(data, "hidden_dim"),
                "LR": data.get("lr", None),
                "Epochs": _opt_int(data, "epochs"),
                "Folds": _opt_int(data, "num_folds"),
                "Seed": _opt_int(data, "seed"),
                "Params": _opt_int(data, "num_params"),
                "Train_Sec": _opt_float(data, "total_train_time_sec", 2),
                "Infer_Ms": _opt_float(data, "avg_inference_time_ms_per_video", 3),
                "Run_Dir": str(run_dir),
            }
        )

    return rows


def rank_and_sort_rows(
    rows: List[Dict[str, Any]],
    sort_by: str = "f1",
) -> List[Dict[str, Any]]:
    """Assign 1-based ranks within each (Dataset, Model) group and sort cleanly."""
    metric_col, descending = SORT_KEY_MAP.get(sort_by.lower(), ("F1", True))

    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["Dataset"]), str(row["Model"]))
        groups.setdefault(key, []).append(row)

    ordered_rows: List[Dict[str, Any]] = []
    for key in sorted(groups.keys()):
        group = groups[key]

        # Compute rank by F1 (or chosen metric when numeric)
        rank_col = metric_col if metric_col in ("F1", "Spearman", "Kendall") else "F1"
        scored = [r for r in group if r["Status"] == "SUCCESS" and r[rank_col] is not None]
        scored.sort(key=lambda r: (float(r[rank_col]), r["Run"]), reverse=True)
        for rank_idx, r in enumerate(scored, start=1):
            r["Rank_In_Group"] = rank_idx

        if metric_col == "Run":
            group.sort(key=lambda r: r["Run"])
        else:
            group.sort(
                key=lambda r: (
                    r["Status"] != "SUCCESS" or r[metric_col] is None,
                    -float(r[metric_col]) if (descending and r[metric_col] is not None) else (
                        float(r[metric_col]) if r[metric_col] is not None else 0.0
                    ),
                    r["Run"],
                )
            )
        ordered_rows.extend(group)

    return ordered_rows


def write_csv(rows: List[Dict[str, Any]], csv_path: Path) -> None:
    """Write machine-readable CSV without thousand separators or decorative markup."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt_csv_val(row.get(k)) for k in CSV_FIELDNAMES})


def write_markdown(
    rows: List[Dict[str, Any]],
    md_path: Path,
    target_metric: str = "F1",
) -> None:
    """Write grouped Markdown tables with clear ranking and anomaly warnings."""
    n_success = sum(1 for r in rows if r["Status"] == "SUCCESS")
    n_other = len(rows) - n_success

    lines: List[str] = [
        "# Experiment Summary Table",
        "",
        f"- **Total runs:** {len(rows)} ({n_success} succeeded, {n_other} failed/incomplete)",
        f"- **Ranking target:** `{target_metric}` (maximize within each `(Dataset, Model)` group)",
        "",
    ]

    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["Dataset"]), str(row["Model"]))
        groups.setdefault(key, []).append(row)

    warnings: List[str] = []

    for (dataset, model), group_rows in groups.items():
        lines.append(f"## Dataset: `{dataset}` | Model: `{model}`")
        lines.append("")
        lines.append(
            "| Rank | Run | Status | F1 | Precision | Recall | Spearman | Kendall | "
            "Hidden Dim | LR | Epochs | Folds | Seed | Params | Train (s) | Infer (ms/vid) |"
        )
        lines.append(
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | "
            ":---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |"
        )

        for r in group_rows:
            rank_str = str(r["Rank_In_Group"]) if r["Rank_In_Group"] is not None else "-"
            is_best = r["Rank_In_Group"] == 1 and r["Status"] == "SUCCESS"

            f1_str = _fmt_md_num(r["F1"], 4)
            if is_best and f1_str != "N/A":
                f1_str = f"**{f1_str}** (★)"

            params_str = f"{r['Params']:,}" if r["Params"] is not None else "N/A"
            hidden_str = str(r["Hidden_Dim"]) if r["Hidden_Dim"] is not None else "N/A"
            lr_str = str(r["LR"]) if r["LR"] is not None else "N/A"
            epochs_str = str(r["Epochs"]) if r["Epochs"] is not None else "N/A"
            folds_str = str(r["Folds"]) if r["Folds"] is not None else "N/A"
            seed_str = str(r["Seed"]) if r["Seed"] is not None else "N/A"

            lines.append(
                f"| {rank_str} | {r['Run']} | {r['Status']} "
                f"| {f1_str} | {_fmt_md_num(r['Precision'], 4)} | {_fmt_md_num(r['Recall'], 4)} "
                f"| {_fmt_md_num(r['Spearman'], 4)} | {_fmt_md_num(r['Kendall'], 4)} "
                f"| {hidden_str} | {lr_str} | {epochs_str} | {folds_str} | {seed_str} "
                f"| {params_str} | {_fmt_md_num(r['Train_Sec'], 2)} | {_fmt_md_num(r['Infer_Ms'], 3)} |"
            )

            if (
                r["Status"] == "SUCCESS"
                and r["F1"] is not None
                and r["F1"] > 0.0
                and r["Spearman"] is not None
                and abs(r["Spearman"]) < 1e-12
                and r["Kendall"] is not None
                and abs(r["Kendall"]) < 1e-12
            ):
                warnings.append(
                    f"`{dataset}/{model}/{r['Run']}` has Spearman=0.0000 and Kendall=0.0000 "
                    f"despite F1={r['F1']:.4f} (possible constant predictions / lr too high)."
                )
            elif r["Status"] != "SUCCESS":
                warnings.append(
                    f"`{dataset}/{model}/{r['Run']}` status is `{r['Status']}` (metrics unavailable; shown as `N/A`)."
                )

        lines.append("")

    if warnings:
        lines.append("## Data Quality & Run Warnings")
        lines.append("")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Parse CLI arguments, aggregate all runs, and write CSV & Markdown reports."""
    parser = argparse.ArgumentParser(
        description="Summarize video summarization runs into CSV and grouped Markdown tables."
    )
    parser.add_argument("--output-root", type=str, default="outputs", help="Root outputs directory")
    parser.add_argument(
        "--sort-by",
        type=str,
        default="f1",
        choices=["f1", "spearman", "kendall", "run"],
        help="Sort runs within each (Dataset, Model) group (default: f1)",
    )
    parser.add_argument(
        "--exclude-failed",
        action="store_true",
        help="Exclude failed/incomplete runs that lack metrics.json",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    rows = collect_runs(output_root, include_failed=not args.exclude_failed)
    if not rows:
        print(f"No runs found under {output_root}/*/*/run_*")
        return

    rows = rank_and_sort_rows(rows, sort_by=args.sort_by)
    target_metric = SORT_KEY_MAP.get(args.sort_by.lower(), ("F1", True))[0]

    csv_path = output_root / "summary_table.csv"
    md_path = output_root / "summary_table.md"
    write_csv(rows, csv_path)
    write_markdown(rows, md_path, target_metric=target_metric)

    print(f"Aggregated {len(rows)} run(s):")
    print(f"  - CSV      : {csv_path}")
    print(f"  - Markdown : {md_path}")
    print("")
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
