"""CLI runner for IntelliGuard preprocessing & imbalance strategy experiments.

Usage:
    python scripts/run_preprocessing.py
    python scripts/run_preprocessing.py --keep-duplicates
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing.imbalance_experiments import run_imbalance_experiments
from src.data_processing.loader import (
    DEFAULT_RAW_DATA_PATH,
    compute_file_sha256,
    load_creditcard_dataset,
)
from src.data_processing.preprocessing import (
    prepare_splits,
    save_preprocessing_artifacts,
)
from src.data_processing.preprocessing_report import (
    save_experiment_json,
    save_preprocessing_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run leak-free preprocessing & class-weight vs. SMOTE experiments."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_RAW_DATA_PATH,
        help="Path to raw creditcard.csv (default: data/raw/creditcard.csv).",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.15,
        help="Validation split proportion (default: 0.15).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.15,
        help="Test split proportion (default: 0.15).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible splits and SMOTE (default: 42).",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="If set, keep exact duplicate rows instead of deduplicating before split.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path: Path = args.input

    print(f"[1/5] Verifying raw dataset checksum (read-only): {input_path}")
    sha_before = compute_file_sha256(input_path)

    print(f"[2/5] Loading dataset: {input_path}")
    df = load_creditcard_dataset(input_path)
    print(f"      Loaded shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    print("[3/5] Running stratified split, training-only scaling & leakage checks...")
    splits = prepare_splits(
        df=df,
        drop_duplicates=not args.keep_duplicates,
        val_size=args.val_size,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    saved_artifacts = save_preprocessing_artifacts(splits)
    print(f"      Leakage checks passed: {splits.leakage_checks['all_passed']}")
    print(
        f"      Train: {len(splits.y_train):,} ({int(splits.y_train.sum())} fraud) | "
        f"Val: {len(splits.y_val):,} ({int(splits.y_val.sum())} fraud) | "
        f"Test: {len(splits.y_test):,} ({int(splits.y_test.sum())} fraud)"
    )

    print("[4/5] Running separate Class Weights vs. Train-Only SMOTE experiments...")
    exp_results = run_imbalance_experiments(
        X_train=splits.X_train,
        y_train=splits.y_train,
        X_val=splits.X_val,
        y_val=splits.y_val,
        X_test=splits.X_test,
        y_test=splits.y_test,
        random_state=args.random_state,
    )

    print("[5/5] Verifying raw checksum & saving documentation...")
    sha_after = compute_file_sha256(input_path)
    if sha_before != sha_after:
        raise RuntimeError("Integrity error: raw dataset checksum changed!")

    json_path = save_experiment_json(
        {
            "split_metadata": splits.split_metadata,
            "leakage_checks": splits.leakage_checks,
            "imbalance_experiments": exp_results,
        }
    )
    report_path = save_preprocessing_report(
        output_path=Path("docs/preprocessing/preprocessing_report.md"),
        split_metadata=splits.split_metadata,
        leakage_checks=splits.leakage_checks,
        experiment_results=exp_results,
        saved_artifacts=saved_artifacts,
        dataset_path=input_path.as_posix(),
        sha256_before=sha_before,
        sha256_after=sha_after,
    )

    print("\nPreprocessing pipeline & imbalance experiments completed!")
    print(f"  Raw SHA-256 unchanged : {sha_after}")
    print(f"  Preprocessor saved    : {saved_artifacts['preprocessor']}")
    print(f"  Canonical splits      : {saved_artifacts['processed_splits']}")
    print(f"  Class weights config  : models/class_weights.json")
    print(f"  Report saved          : {report_path}")
    print(f"  JSON results saved    : {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
