"""Script tự động quét outputs/*/*/run_*/metrics.json và tổng hợp thành bảng CSV & Markdown."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def collect_runs(output_root: Path) -> List[Dict[str, Any]]:
    """Quét toàn bộ thư mục run_*/ để gom chỉ số F1, Spearman, Kendall và cấu hình."""
    rows: List[Dict[str, Any]] = []
    for metrics_file in sorted(output_root.glob("*/*/run_*/metrics.json")):
        with metrics_file.open("r", encoding="utf-8") as f:
            data = json.load(f)

        run_dir = metrics_file.parent
        rows.append(
            {
                "Model": data.get("model", run_dir.parent.name),
                "Dataset": data.get("dataset", run_dir.parent.parent.name),
                "Run": run_dir.name,
                "F1": round(float(data.get("mean_f1", 0.0)), 4),
                "Spearman": round(float(data.get("mean_spearman", 0.0)), 4),
                "Kendall": round(float(data.get("mean_kendall", 0.0)), 4),
                "Hidden_Dim": data.get("hidden_dim", ""),
                "LR": data.get("lr", ""),
                "Epochs": data.get("epochs", ""),
                "Seed": data.get("seed", ""),
                "Params": data.get("num_params", ""),
                "Train_Sec": round(float(data.get("total_train_time_sec", 0.0)), 2),
                "Infer_Ms": round(float(data.get("avg_inference_time_ms_per_video", 0.0)), 3),
            }
        )
    return rows


def write_csv(rows: List[Dict[str, Any]], csv_path: Path) -> None:
    """Xuất danh sách kết quả thí nghiệm ra file bảng CSV."""
    fieldnames = [
        "Model",
        "Dataset",
        "Run",
        "F1",
        "Spearman",
        "Kendall",
        "Hidden_Dim",
        "LR",
        "Epochs",
        "Seed",
        "Params",
        "Train_Sec",
        "Infer_Ms",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: List[Dict[str, Any]], md_path: Path) -> None:
    """Xuất danh sách kết quả thí nghiệm ra bảng Markdown dễ chèn vào báo cáo."""
    lines = [
        "# Experiment Summary Table",
        "",
        "| Model | Dataset | Run | F1 | Spearman | Kendall | Hidden Dim | LR | Epochs | Seed | Params | Train (s) | Infer (ms/vid) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        params_str = f"{int(r['Params']):,}" if str(r["Params"]).isdigit() else str(r["Params"])
        lines.append(
            f"| {r['Model']} | {r['Dataset']} | {r['Run']} "
            f"| **{r['F1']:.4f}** | {r['Spearman']:.4f} | {r['Kendall']:.4f} "
            f"| {r['Hidden_Dim']} | {r['LR']} | {r['Epochs']} | {r['Seed']} "
            f"| {params_str} | {r['Train_Sec']:.2f} | {r['Infer_Ms']:.3f} |"
        )
    lines.append("")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Đọc tham số --output-root, gom toàn bộ lần chạy và in bảng tổng hợp ra màn hình."""
    parser = argparse.ArgumentParser(description="Summarize all video summarization runs into CSV & Markdown.")
    parser.add_argument("--output-root", type=str, default="outputs", help="Root outputs directory")
    args = parser.parse_args()

    output_root = Path(args.output_root)
    rows = collect_runs(output_root)
    if not rows:
        print(f"No runs found under {output_root}/*/*/run_*/metrics.json")
        return

    csv_path = output_root / "summary_table.csv"
    md_path = output_root / "summary_table.md"
    write_csv(rows, csv_path)
    write_markdown(rows, md_path)

    print(f"Aggregated {len(rows)} run(s):")
    print(f"  - CSV      : {csv_path}")
    print(f"  - Markdown : {md_path}")
    print("")
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
