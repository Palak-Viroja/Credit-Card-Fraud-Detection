"""Tests for preprocessing: splitting, scaling, leakage safety."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import AMOUNT_COLUMN, FEATURE_COLUMNS, PCA_COLUMNS, TIME_COLUMN
from src.preprocessing import (
    PreprocessingError,
    build_preprocessor,
    fit_preprocessor,
    sanitize_numeric,
    separate_features_target,
    split_data,
    transform_features,
)


class TestSplit:
    def test_split_shapes(self, synthetic_data):
        X, y = separate_features_target(synthetic_data)
        splits = split_data(X, y)
        total = sum(len(pair[0]) for pair in splits.values())
        assert total == len(synthetic_data)
        assert set(splits) == {"train", "validation", "test"}

    def test_stratification_preserved(self, synthetic_data):
        X, y = separate_features_target(synthetic_data)
        splits = split_data(X, y)
        for name, (_, y_part) in splits.items():
            assert (y_part == 1).sum() > 0, f"no fraud in {name}"
            assert (y_part == 0).sum() > 0, f"no legitimate in {name}"

    def test_reproducibility(self, synthetic_data):
        X, y = separate_features_target(synthetic_data)
        s1 = split_data(X, y)
        s2 = split_data(X, y)
        for key in s1:
            pd.testing.assert_frame_equal(s1[key][0], s2[key][0])

    def test_split_before_fitting_no_leakage(self, synthetic_data):
        """Preprocessor fitted on train must record the TRAIN mean only."""
        X, y = separate_features_target(synthetic_data)
        splits = split_data(X, y)
        X_train, _ = splits["train"]

        pre = fit_preprocessor(X_train)
        amount_scaler = pre.named_transformers_["scale"]
        assert np.isclose(amount_scaler.mean_[1],
                          X_train[AMOUNT_COLUMN].mean())


class TestPreprocessor:
    def test_fit_only_on_train(self, fitted_preprocessor, synthetic_data):
        """Saved scaler mean must equal the TRAIN subset mean."""
        X = synthetic_data[FEATURE_COLUMNS]
        mask = np.arange(len(X)) % 5 != 0
        scaler = fitted_preprocessor.named_transformers_["scale"]
        assert np.isclose(scaler.mean_[1], X[mask][AMOUNT_COLUMN].mean())

    def test_transform_preserves_shape_and_columns(self, fitted_preprocessor,
                                                   synthetic_data):
        X = synthetic_data[FEATURE_COLUMNS].head(10)
        out = transform_features(fitted_preprocessor, X)
        assert out.shape == (10, 30)
        assert list(out.columns[:2]) == [TIME_COLUMN, AMOUNT_COLUMN]
        assert list(out.columns[2:]) == PCA_COLUMNS

    def test_missing_column_raises(self, fitted_preprocessor, synthetic_data):
        X = synthetic_data[FEATURE_COLUMNS].head(5).drop(columns=["V7"])
        with pytest.raises(PreprocessingError, match="V7"):
            transform_features(fitted_preprocessor, X)

    def test_extra_column_raises(self, fitted_preprocessor, synthetic_data):
        X = synthetic_data[FEATURE_COLUMNS].head(5).copy()
        X["suspicious_extra"] = 1.0
        with pytest.raises(PreprocessingError, match="extra"):
            transform_features(fitted_preprocessor, X)

    def test_v_features_passthrough_unchanged(self, fitted_preprocessor,
                                              synthetic_data):
        """PCA columns must NOT be transformed (already scaled)."""
        X = synthetic_data[FEATURE_COLUMNS].head(5)
        out = transform_features(fitted_preprocessor, X)
        pd.testing.assert_series_equal(
            out["V1"], X["V1"].reset_index(drop=True), check_names=False)

    def test_time_amount_are_scaled(self, fitted_preprocessor, synthetic_data):
        X = synthetic_data[FEATURE_COLUMNS]
        out = transform_features(fitted_preprocessor, X)
        # Standardized => std ~1 (allow small-sample slack).
        assert 0.5 < out[AMOUNT_COLUMN].std() < 1.5

    def test_build_preprocessor_unfitted(self):
        pre = build_preprocessor()
        assert not hasattr(pre, "transformers_")  # not yet fitted


class TestSanitize:
    def test_text_becomes_nan(self, synthetic_data):
        # pandas >= 3 refuses str-into-float assignment, so build the
        # "dirty" frame the way a bad CSV upload would arrive: object dtype.
        X = synthetic_data[FEATURE_COLUMNS].head(3).astype(object)
        X.loc[0, "Amount"] = "not-a-number"
        out = sanitize_numeric(X)
        assert out["Amount"].isna().sum() == 1
        assert pd.api.types.is_numeric_dtype(out["Amount"])

    def test_inf_becomes_nan(self, synthetic_data):
        X = synthetic_data[FEATURE_COLUMNS].head(3).copy()
        X.loc[1, "V9"] = np.inf
        out = sanitize_numeric(X)
        assert out["V9"].isna().sum() == 1
        assert np.isinf(out.to_numpy(dtype=float)).sum() == 0

    def test_numeric_untouched(self, synthetic_data):
        X = synthetic_data[FEATURE_COLUMNS].head(3)
        out = sanitize_numeric(X)
        pd.testing.assert_frame_equal(out, X)