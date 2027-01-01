"""Read-only dataset loading and integrity verification utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_RAW_DATA_PATH = Path("data/raw/creditcard.csv")
REQUIRED_CREDITCARD_COLUMNS: tuple[str, ...] = (
    "Time",
    *(f"V{i}" for i in range(1, 29)),
    "Amount",
    "Class",
)


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 checksum of a file without modifying it."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_required_columns(
    df: pd.DataFrame,
    required_columns: Iterable[str] = REQUIRED_CREDITCARD_COLUMNS,
) -> None:
    """Raise ValueError if any expected column is missing from the DataFrame."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(missing)}"
        )


def load_creditcard_dataset(
    file_path: str | Path = DEFAULT_RAW_DATA_PATH,
    verify_columns: bool = True,
) -> pd.DataFrame:
    """Load the credit card transactions CSV strictly in read-only mode.

    Parameters
    ----------
    file_path:
        Path to the raw CSV file (defaults to ``data/raw/creditcard.csv``).
    verify_columns:
        If True, validates presence of ``Time``, ``V1``-``V28``, ``Amount``,
        and ``Class`` columns.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame copy with original values untouched.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path.resolve()}")
    if not path.is_file():
        raise ValueError(f"Expected a file path, got: {path.resolve()}")

    df = pd.read_csv(path)
    if verify_columns:
        validate_required_columns(df)
    return df
