"""Shared pytest fixtures: tiny synthetic fraud dataset + fitted models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from config import (
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TIME_COLUMN,
    AMOUNT_COLUMN,
    PCA_COLUMNS,
)
from src.preprocessing import fit_preprocessor, transform_features

N_LEGIT = 200
N_FRAUD = 20
N_ROWS = N_LEGIT + N_FRAUD


def _make_synthetic_fraud_data() -> pd.DataFrame:
    """Small, deterministic dataset shaped exactly like creditcard.csv."""
    rng = np.random.RandomState(RANDOM_STATE)

    # Latent signal: fraud rows shift a few PCA-like features.
    signal = rng.normal(0, 1, size=(N_ROWS, 4))
    labels = np.array([0] * N_LEGIT + [1] * N_FRAUD)
    signal[N_LEGIT:, :2] += 2.5  # V1/V2 separate the classes

    features = rng.normal(0, 1, size=(N_ROWS, 28))
    features[:, :4] = signal

    frame = pd.DataFrame(features, columns=PCA_COLUMNS)
    frame[TIME_COLUMN] = np.arange(N_ROWS, dtype=float)
    frame[AMOUNT_COLUMN] = np.round(rng.uniform(1, 500, N_ROWS), 2)
    frame[TARGET_COLUMN] = labels
    return frame[FEATURE_COLUMNS + [TARGET_COLUMN]]


@pytest.fixture(scope="session")
def synthetic_data() -> pd.DataFrame:
    """Valid, tiny, deterministic fraud-style dataset."""
    return _make_synthetic_fraud_data()


@pytest.fixture(scope="session")
def fitted_preprocessor(synthetic_data):
    """Preprocessor fitted on a stratified training subset."""
    X = synthetic_data[FEATURE_COLUMNS]
    y = synthetic_data[TARGET_COLUMN]
    mask = np.arange(len(X)) % 5 != 0  # ~80% train
    return fit_preprocessor(X[mask])


@pytest.fixture(scope="session")
def fitted_model(synthetic_data, fitted_preprocessor):
    """A fitted LogisticRegression on the transformed training subset."""
    X = synthetic_data[FEATURE_COLUMNS]
    y = synthetic_data[TARGET_COLUMN]
    mask = np.arange(len(X)) % 5 != 0
    X_t = transform_features(fitted_preprocessor, X[mask])
    model = LogisticRegression(max_iter=500, random_state=RANDOM_STATE,
                               class_weight="balanced")
    model.fit(X_t, y[mask])
    return model


@pytest.fixture(scope="session")
def transaction_payload() -> dict:
    """A single valid transaction dict (mean-ish values)."""
    payload: dict = {TIME_COLUMN: 40000.0, AMOUNT_COLUMN: 99.0}
    payload.update({col: 0.0 for col in PCA_COLUMNS})
    payload["V1"] = 1.5
    payload["V2"] = 1.2
    return payload