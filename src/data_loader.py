"""Dataset loading and validation for the credit card fraud project.

Every function raises an informative exception instead of silently passing:
a malformed dataset must stop the pipeline with a clear, actionable message.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Union

import numpy as np
import pandas as pd

from config import (
    AMOUNT_COLUMN,
    DATA_PATH,
    FEATURE_COLUMNS,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
)

EXPECTED_COLUMNS: List[str] = list(REQUIRED_COLUMNS)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the raw dataset file is missing."""


class SchemaValidationError(ValueError):
    """Raised when the dataset schema does not match the expected layout."""


class DataQualityError(ValueError):
    """Raised when the dataset contains values the pipeline cannot use."""


def load_raw_data(path: Union[str, Path] = DATA_PATH) -> pd.DataFrame:
    """Load the raw credit card transactions CSV.

    Raises
    ------
    DatasetNotFoundError
        If the CSV file does not exist at ``path``.
    pd.errors.ParserError / UnicodeDecodeError
        Propagated with context if the CSV itself is malformed.
    """
    path = Path(path)
    if not path.exists():
        raise DatasetNotFoundError(
            f"Dataset not found at '{path}'.\n"
            f"Download 'creditcard.csv' from "
            f"https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            f"and place it at data/raw/creditcard.csv inside the project."
        )
    try:
        frame = pd.read_csv(path)
    except Exception as exc:  # surface malformed CSV with context
        raise DataQualityError(
            f"Failed to parse CSV at '{path}': {type(exc).__name__}: {exc}"
        ) from exc
    if frame.empty:
        raise DataQualityError(f"Dataset at '{path}' is empty (0 rows).")
    return frame


def validate_schema(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate that the frame contains the expected columns.

    Parameters
    ----------
    df:
        Raw dataset.
    require_target:
        When False, only the feature columns must be present (used for
        batch inference uploads where the true label is unknown).
    """
    if not isinstance(df, pd.DataFrame):
        raise SchemaValidationError(
            f"Expected a pandas DataFrame, got {type(df).__name__}."
        )

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaValidationError(
            f"Dataset is missing required feature columns: {missing}. "
            f"Expected the standard Kaggle creditcard.csv schema "
            f"(Time, V1..V28, Amount, Class)."
        )
    if require_target and TARGET_COLUMN not in df.columns:
        raise SchemaValidationError(
            f"Target column '{TARGET_COLUMN}' not found. "
            f"Expected columns: {EXPECTED_COLUMNS}."
        )


def check_missing_values(df: pd.DataFrame) -> Dict[str, int]:
    """Raise if any column has missing values; return {} when clean."""
    counts = df.isna().sum()
    missing = counts[counts > 0].to_dict()
    if missing:
        raise DataQualityError(f"Dataset contains missing values: {missing}")
    return {k: int(v) for k, v in missing.items()}


def check_duplicates(df: pd.DataFrame) -> int:
    """Count exact duplicate rows; raise when duplicates exist."""
    duplicates = int(df.duplicated().sum())
    if duplicates:
        raise DataQualityError(
            f"Dataset contains {duplicates} exact duplicate rows. "
            f"Remove duplicates before training with df.drop_duplicates()."
        )
    return duplicates


def check_infinite_values(df: pd.DataFrame) -> int:
    """Count +/-inf values in numeric columns; raise when any are present."""
    numeric = df.select_dtypes(include=[np.number])
    infinite = int(np.isinf(numeric.to_numpy()).sum()) if len(numeric) else 0
    if infinite:
        raise DataQualityError(
            f"Dataset contains {infinite} infinite values in numeric columns."
        )
    return infinite


def check_target_distribution(df: pd.DataFrame) -> Dict[str, float]:
    """Validate binary 0/1 target and return the class distribution stats."""
    if TARGET_COLUMN not in df.columns:
        raise SchemaValidationError(
            f"Cannot compute class distribution: '{TARGET_COLUMN}' missing."
        )
    values = sorted(df[TARGET_COLUMN].dropna().unique().tolist())
    if values not in ([0, 1], [0], [1]):
        raise DataQualityError(
            f"Target column '{TARGET_COLUMN}' must contain only 0 and 1; "
            f"found {values}."
        )
    total = len(df)
    fraud = int((df[TARGET_COLUMN] == 1).sum())
    return {
        "total": int(total),
        "fraud": fraud,
        "legitimate": int(total - fraud),
        "fraud_rate": float(fraud / total) if total else 0.0,
    }


def check_dtypes(df: pd.DataFrame) -> None:
    """Ensure all feature and target columns are numeric."""
    non_numeric = [
        c for c in EXPECTED_COLUMNS
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])
    ]
    if non_numeric:
        raise DataQualityError(
            f"Non-numeric columns found: {non_numeric}. "
            f"All creditcard.csv columns must be numeric."
        )


def check_amount_values(df: pd.DataFrame) -> None:
    """Reject negative transaction amounts, which are not valid values."""
    if AMOUNT_COLUMN in df.columns:
        negative = int((df[AMOUNT_COLUMN] < 0).sum())
        if negative:
            raise DataQualityError(
                f"Column '{AMOUNT_COLUMN}' contains {negative} negative "
                f"values, which are invalid transaction amounts."
            )


def validate_dataset(df: pd.DataFrame, require_target: bool = True) -> Dict:
    """Run the full validation suite and return a summary dict.

    Checks: schema, dtypes, missing values, infinite values, duplicates,
    negative amounts, and target distribution.
    """
    validate_schema(df, require_target=require_target)
    check_dtypes(df)
    check_missing_values(df)
    check_infinite_values(df)
    check_amount_values(df)
    duplicates = check_duplicates(df)
    summary: Dict = {"duplicates_removed": duplicates, "rows": int(len(df))}
    if require_target:
        summary.update(check_target_distribution(df))
    return summary


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows (keep first occurrence)."""
    return df.drop_duplicates().reset_index(drop=True)


def load_clean_data(
    path: Union[str, Path] = DATA_PATH,
    drop_dupes: bool = True,
) -> pd.DataFrame:
    """Load the dataset, validate it, optionally drop duplicates, re-validate.

    This is the single entry point used by training, the notebook, and the
    dashboard so that every consumer sees the same validated data.

    Note: the raw Kaggle file legitimately contains ~1,081 exact duplicate
    rows. Those are EXPECTED and are removed here (when ``drop_dupes``);
    therefore this function validates all invariants EXCEPT the
    duplicates-must-be-zero rule before deduplication, then verifies the
    remaining invariants on the cleaned frame. Use ``validate_dataset``
    for a strict all-checks pass (e.g. on user uploads).
    """
    df = load_raw_data(path)

    # Duplicates are counted, not rejected, so that deduplication can run.
    validate_schema(df, require_target=True)
    check_dtypes(df)
    check_missing_values(df)
    check_infinite_values(df)
    check_amount_values(df)
    n_duplicates = int(df.duplicated().sum())
    if not drop_dupes and n_duplicates:
        raise DataQualityError(
            f"Dataset contains {n_duplicates} exact duplicate rows and "
            f"drop_dupes=False. Remove duplicates before training."
        )

    if drop_dupes:
        df = remove_duplicates(df)
        # Re-verify the invariants that deduplication could have changed.
        check_missing_values(df)
        check_infinite_values(df)
        check_target_distribution(df)

    return df


def get_class_summary(df: pd.DataFrame) -> Dict[str, float]:
    """Lightweight class-distribution summary for UI display."""
    return check_target_distribution(df)