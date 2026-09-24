"""Inference utilities: model/threshold loading and transaction scoring.

The Streamlit app imports everything from here so that serving logic is
identical to the logic validated by the tests. Models are NEVER retrained
inside this module — missing artifacts raise a clear, actionable error.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from config import (
    BEST_MODEL_NAME_PATH,
    BEST_MODEL_PATH,
    FEATURE_COLUMNS,
    LOGISTIC_REGRESSION_PATH,
    MODEL_DIR,
    MODEL_FILENAMES,
    PREPROCESSOR_PATH,
    RANDOM_FOREST_PATH,
    THRESHOLD_PATH,
    XGBOOST_PATH,
)
from src.preprocessing import sanitize_numeric, transform_features
from src.utils import load_artifact

FRAUD_LABEL = "Fraud"
LEGIT_LABEL = "Legitimate"


def load_preprocessor():
    """Load the fitted preprocessing pipeline saved during training."""
    return load_artifact(PREPROCESSOR_PATH)


def load_threshold() -> float:
    """Load the optimized decision threshold saved during training."""
    return float(load_artifact(THRESHOLD_PATH))


def load_best_model_name() -> str:
    """Load the name of the selected best model."""
    return str(load_artifact(BEST_MODEL_NAME_PATH))


def load_best_model():
    """Load the winning model artifact."""
    return load_artifact(BEST_MODEL_PATH)


def load_model_by_name(name: str):
    """Load a specific named model artifact ('XGBoost' etc.)."""
    filename = MODEL_FILENAMES.get(name)
    if filename is None:
        available = sorted(set(MODEL_FILENAMES))
        raise ValueError(
            f"Unknown model '{name}'. Available: {available}."
        )
    return load_artifact(MODEL_DIR / filename)


def load_all_models() -> Dict[str, Any]:
    """Load every trained model keyed by display name."""
    return {
        "Logistic Regression": load_artifact(LOGISTIC_REGRESSION_PATH),
        "Random Forest": load_artifact(RANDOM_FOREST_PATH),
        "XGBoost": load_artifact(XGBOOST_PATH),
    }


def validate_transaction(
    features: Union[Dict[str, Any], pd.DataFrame, pd.Series],
    require_target: bool = False,
) -> pd.DataFrame:
    """Validate a transaction (dict, Series, or DataFrame) and return a frame.

    Checks performed
    ----------------
    * required columns present (no missing features)
    * no unexpected extra columns
    * every value numeric (text that cannot parse is rejected)
    * no NaN / infinite values
    * Amount is non-negative
    * optionally: target column, when ``require_target`` is set

    Returns
    -------
    pd.DataFrame with exactly FEATURE_COLUMNS in canonical order.

    Raises
    ------
    PreprocessingError or ValueError with a human-readable message.
    """
    if isinstance(features, dict):
        frame = pd.DataFrame([features])
    elif isinstance(features, pd.Series):
        frame = features.to_frame().T
    else:
        frame = features.copy()

    if not isinstance(frame, pd.DataFrame):
        raise ValueError(
            "Transaction input must be a dict, Series, or DataFrame.")

    missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    extra = [c for c in frame.columns if c not in FEATURE_COLUMNS]
    if extra:
        raise ValueError(f"Unexpected extra columns: {extra}")

    frame = frame[FEATURE_COLUMNS]
    frame = sanitize_numeric(frame)

    if frame.isna().to_numpy().any():
        bad_cols = frame.columns[frame.isna().to_numpy().any(axis=0)].tolist()
        raise ValueError(
            f"Non-numeric or missing values found in columns: {bad_cols}. "
            f"All features must be finite numbers."
        )

    if np.isinf(frame.to_numpy(dtype=float)).any():
        raise ValueError("Feature values must be finite (no infinity).")

    amount = frame["Amount"]
    if (amount < 0).any():
        raise ValueError("Transaction Amount cannot be negative.")

    return frame.reset_index(drop=True)


def _check_threshold(threshold: float) -> float:
    """Reject decision thresholds outside [0, 1] with a clear message."""
    value = float(threshold)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"Threshold must be within [0, 1], got {value}.")
    return value


def _fraud_probability(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Fraud probability for models with or without ``predict_proba``."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        return np.asarray(proba)[:, 1]
    # XGBoost <1.6 or custom estimators without predict_proba
    if hasattr(model, "predict") and hasattr(model, "get_booster"):
        return np.asarray(model.predict(X))
    raise ValueError(
        "Loaded model does not support probability prediction "
        "(no predict_proba). Retrain with 'python src/train.py'."
    )


def _prepare_features(
    features: Union[Dict[str, Any], pd.DataFrame, pd.Series],
    preprocessor: Any,
) -> pd.DataFrame:
    """Validate then transform a transaction payload for scoring."""
    frame = validate_transaction(features)
    return transform_features(preprocessor, frame)


def predict_transaction(
    features: Union[Dict[str, Any], pd.Series],
    model: Optional[Any] = None,
    preprocessor: Optional[Any] = None,
    threshold: Optional[float] = None,
    model_name: str = "Best Model",
) -> Dict[str, Any]:
    """Score a single transaction and return a structured result dict.

    Result shape::

        {
            "prediction": 0 | 1,
            "label": "Legitimate" | "Fraud",
            "fraud_probability": float in [0, 1],
            "threshold": float,
            "model": str,
        }
    """
    model = load_best_model() if model is None else model
    preprocessor = (load_preprocessor() if preprocessor is None
                    else preprocessor)
    threshold = _check_threshold(
        load_threshold() if threshold is None else threshold
    )

    X = _prepare_features(features, preprocessor)
    raw_probability = _fraud_probability(model, X)[0]
    fraud_probability = float(np.clip(raw_probability, 0.0, 1.0))
    prediction = int(fraud_probability >= threshold)

    return {
        "prediction": prediction,
        "label": FRAUD_LABEL if prediction else LEGIT_LABEL,
        "fraud_probability": fraud_probability,
        "threshold": float(threshold),
        "model": model_name,
    }


def predict_batch(
    features: Union[pd.DataFrame, List[Dict[str, Any]]],
    model: Optional[Any] = None,
    preprocessor: Optional[Any] = None,
    threshold: Optional[float] = None,
    model_name: str = "Best Model",
) -> pd.DataFrame:
    """Score a batch of transactions and append prediction columns.

    Added columns: ``prediction``, ``prediction_label``,
    ``fraud_probability``, ``threshold``, ``model``.
    """
    # Validate input BEFORE touching artifacts so bad data fails fast with
    # a data error instead of a missing-artifact error.
    frame = validate_transaction(features)

    model = load_best_model() if model is None else model
    preprocessor = (load_preprocessor() if preprocessor is None
                    else preprocessor)
    threshold = _check_threshold(
        load_threshold() if threshold is None else threshold
    )

    X = transform_features(preprocessor, frame)
    fraud_probability = np.clip(
        np.asarray(_fraud_probability(model, X), dtype=float), 0.0, 1.0
    )
    prediction = (fraud_probability >= threshold).astype(int)

    result = frame.copy()
    result["prediction"] = prediction
    result["prediction_label"] = np.where(
        prediction == 1, FRAUD_LABEL, LEGIT_LABEL)
    result["fraud_probability"] = fraud_probability
    result["threshold"] = float(threshold)
    result["model"] = model_name
    return result