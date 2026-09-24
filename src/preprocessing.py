"""Preprocessing pipeline for the credit card fraud project."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (
    AMOUNT_COLUMN,
    FEATURE_COLUMNS,
    PCA_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    TIME_COLUMN,
    VALIDATION_SIZE,
)

SCALE_COLUMNS = [TIME_COLUMN, AMOUNT_COLUMN]
PASSTHROUGH_COLUMNS = list(PCA_COLUMNS)
TRANSFORMED_COLUMNS = SCALE_COLUMNS + PASSTHROUGH_COLUMNS


class PreprocessingError(ValueError):
    """Raised when preprocessing cannot be applied to the given data."""


def separate_features_target(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) using the canonical feature order from config."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
) -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
    """Stratified train / validation / test split, fitted-free."""
    val_frac_of_remaining = VALIDATION_SIZE / (1.0 - TEST_SIZE)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_frac_of_remaining,
        random_state=RANDOM_STATE,
        stratify=y_trainval,
    )
    return {
        "train": (X_train, y_train),
        "validation": (X_val, y_val),
        "test": (X_test, y_test),
    }


def sanitize_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce every feature column to numeric and repair degenerate values."""
    out = df.copy()
    for column in out.columns:
        if not pd.api.types.is_numeric_dtype(out[column]):
            out[column] = pd.to_numeric(out[column], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def build_preprocessor() -> ColumnTransformer:
    """Build the (unfitted) preprocessing transformer."""
    return ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), SCALE_COLUMNS),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def fit_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Fit the preprocessor on the TRAINING split only; return it fitted."""
    _validate_columns(X_train)
    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)
    return preprocessor


def transform_features(
    preprocessor: ColumnTransformer,
    X: pd.DataFrame,
) -> pd.DataFrame:
    """Apply the fitted preprocessor and return a named DataFrame."""
    _validate_columns(X)
    transformed = preprocessor.transform(X)
    try:
        columns = list(preprocessor.get_feature_names_out())
    except AttributeError:
        columns = TRANSFORMED_COLUMNS
    if len(columns) != transformed.shape[1]:
        columns = TRANSFORMED_COLUMNS
    return pd.DataFrame(transformed, columns=columns, index=X.index)


def _validate_columns(X: pd.DataFrame) -> None:
    """Ensure X carries exactly the expected feature columns."""
    missing = [c for c in FEATURE_COLUMNS if c not in X.columns]
    if missing:
        raise PreprocessingError(
            f"Input is missing required feature columns: {missing}"
        )
    extra = [c for c in X.columns if c not in FEATURE_COLUMNS]
    if extra:
        raise PreprocessingError(
            f"Input contains unexpected extra columns: {extra}. "
            f"Expected exactly {FEATURE_COLUMNS}."
        )
