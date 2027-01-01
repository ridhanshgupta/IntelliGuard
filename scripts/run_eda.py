"""CLI runner for IntelliGuard Exploratory Data Analysis (EDA).

Usage:
    python scripts/run_eda.py
    python scripts/run_eda.py --input data/raw/creditcard.csv --output-dir docs/eda
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is importable when executed directly as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing.eda import run_eda_analysis
from src.data_processing.eda_report import save_json_summary, save_markdown_report
from src.data_processing.eda_visualizations import generate_all_visualizations
from src.data_processing.loader import (
    DEFAULT_RAW_DATA_PATH,
    compute_file_sha256,
    load_creditcard_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run read-only Exploratory Data Analysis on creditcard.csv."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_RAW_DATA_PATH,
        help="Path to the raw CSV dataset (default: data/raw/creditcard.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/eda"),
        help="Directory where report, JSON summary, and charts are saved.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path: Path = args.input
    output_dir: Path = args.output_dir
    figures_dir = output_dir / "figures"
    report_path = output_dir / "eda_report.md"
    json_path = output_dir / "eda_summary.json"

    print(f"[1/5] Hashing raw dataset (read-only check): {input_path}")
    sha_before = compute_file_sha256(input_path)

    print(f"[2/5] Loading dataset with Pandas: {input_path}")
    df = load_creditcard_dataset(input_path)
    print(f"      Loaded shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    print("[3/5] Running statistical EDA analysis...")
    analysis, corr_matrix = run_eda_analysis(df)

    print(f"[4/5] Generating Matplotlib & Seaborn visualizations in {figures_dir}")
    saved_figures = generate_all_visualizations(
        df=df,
        analysis=analysis,
        corr_matrix=corr_matrix,
        figures_dir=figures_dir,
    )

    print(f"[5/5] Verifying raw dataset integrity and saving reports to {output_dir}")
    sha_after = compute_file_sha256(input_path)
    if sha_before != sha_after:
        raise RuntimeError(
            "Integrity check failed: raw dataset checksum changed during EDA!"
        )

    save_json_summary(analysis, json_path)
    save_markdown_report(
        analysis=analysis,
        output_path=report_path,
        dataset_path=input_path.as_posix(),
        sha256_before=sha_before,
        sha256_after=sha_after,
    )

    print("\nEDA completed successfully!")
    print(f"  Dataset SHA-256 unchanged : {sha_after}")
    print(f"  Markdown report           : {report_path}")
    print(f"  JSON summary              : {json_path}")
    print(f"  Figures saved ({len(saved_figures)})         :")
    for fig_path in saved_figures:
        print(f"    - {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
