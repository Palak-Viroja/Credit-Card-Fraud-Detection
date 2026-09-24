"""One-off helper: convert the OpenML parquet mirror of the Kaggle
creditcard.csv dataset into data/raw/creditcard.csv.

Usage::

    python convert_openml_to_csv.py [--force]   # run from project root

The OpenML dataset 42175 ("CreditCardFraudDetection", licence: Public) is
the same data as the Kaggle creditcard.csv (284,807 rows, 492 frauds,
MD5-checked upstream). This script:

1. reads the parquet,
2. validates the schema (Time, V1..V28, Amount, Class),
3. orders columns canonically,
4. writes data/raw/creditcard.csv,
5. validates the written CSV with the project's own loader.

It refuses to overwrite an existing creditcard.csv unless --force is given.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from config import DATA_PATH, REQUIRED_COLUMNS, ensure_project_directories

PARQUET_PATH = PROJECT_ROOT / "dataset_42175.pq"


def main(force: bool = False) -> None:
    """Convert dataset_42175.pq into data/raw/creditcard.csv."""
    ensure_project_directories()

    if DATA_PATH.exists() and not force:
        print(f"{DATA_PATH} already exists; nothing to do "
              f"(use --force to overwrite).")
        return

    if not PARQUET_PATH.exists():
        print(f"Parquet not found at {PARQUET_PATH}. "
              f"Download it first from "
              f"https://data.openml.org/datasets/0004/42175/dataset_42175.pq")
        sys.exit(1)

    print("Reading parquet ...")
    frame = pd.read_parquet(PARQUET_PATH)
    print(f"Parquet shape: {frame.shape}")
    print(f"Columns: {list(frame.columns)}")

    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        print(f"ERROR: parquet is missing required columns: {missing}")
        sys.exit(1)

    frame = frame[REQUIRED_COLUMNS]
    frame["Class"] = frame["Class"].astype(int)

    n_fraud = int((frame["Class"] == 1).sum())
    print(f"Rows: {len(frame):,} | Fraud: {n_fraud:,} "
          f"({n_fraud / len(frame):.4%})")

    print(f"Writing {DATA_PATH} ...")
    frame.to_csv(DATA_PATH, index=False)
    print("Done.")

    # Validate through the project's own loader (schema/quality checks).
    from src.data_loader import load_clean_data
    clean = load_clean_data(DATA_PATH)
    print(f"Validation OK: clean shape {clean.shape}")


if __name__ == "__main__":
    main(force="--force" in sys.argv)