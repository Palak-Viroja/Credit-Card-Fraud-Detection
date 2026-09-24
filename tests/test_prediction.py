"""Tests for prediction: validation, probabilities, output structure."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import FEATURE_COLUMNS
from src.predict import (
    LEGIT_LABEL,
    _fraud_probability,
    predict_batch,
    predict_transaction,
    validate_transaction,
)


class TestValidateTransaction:
    def test_valid_payload(self, transaction_payload):
        frame = validate_transaction(transaction_payload)
        assert list(frame.columns) == FEATURE_COLUMNS
        assert len(frame) == 1

    def test_missing_features_raise(self, transaction_payload):
        broken = {k: v for k, v in transaction_payload.items()
                  if k not in ("V3", "V4")}
        with pytest.raises(ValueError, match="Missing"):
            validate_transaction(broken)

    def test_wrong_feature_count(self, transaction_payload):
        payload = dict(transaction_payload)
        payload.pop("Amount")
        with pytest.raises(ValueError, match="Missing"):
            validate_transaction(payload)

    def test_extra_columns_raise(self, transaction_payload):
        payload = dict(transaction_payload)
        payload["CardNumber"] = "1234"
        with pytest.raises(ValueError, match="extra"):
            validate_transaction(payload)

    def test_text_in_numeric_field_raises(self, transaction_payload):
        payload = dict(transaction_payload)
        payload["Amount"] = "expensive"
        with pytest.raises(ValueError, match="Non-numeric|finite"):
            validate_transaction(payload)

    def test_nan_raises(self, transaction_payload):
        payload = dict(transaction_payload)
        payload["V10"] = np.nan
        with pytest.raises(ValueError):
            validate_transaction(payload)

    def test_infinite_raises(self, transaction_payload):
        payload = dict(transaction_payload)
        payload["V10"] = np.inf
        with pytest.raises(ValueError):
            validate_transaction(payload)

    def test_negative_amount_raises(self, transaction_payload):
        payload = dict(transaction_payload)
        payload["Amount"] = -25.0
        with pytest.raises(ValueError, match="negative"):
            validate_transaction(payload)

    def test_numeric_string_amount_is_coerced(self, transaction_payload):
        payload = dict(transaction_payload)
        payload["Amount"] = "42.5"
        frame = validate_transaction(payload)
        assert frame.loc[0, "Amount"] == 42.5


class TestProbabilities:
    def test_probability_in_unit_interval(self, fitted_model,
                                          fitted_preprocessor,
                                          transaction_payload):
        frame = validate_transaction(transaction_payload)
        from src.preprocessing import transform_features
        X = transform_features(fitted_preprocessor, frame)
        prob = _fraud_probability(fitted_model, X)
        assert len(prob) == 1
        assert 0.0 <= prob[0] <= 1.0

    def test_predict_transaction_structure(self, fitted_model,
                                           fitted_preprocessor,
                                           transaction_payload):
        result = predict_transaction(
            transaction_payload,
            model=fitted_model,
            preprocessor=fitted_preprocessor,
            threshold=0.5,
            model_name="TestModel",
        )
        assert set(result) == {"prediction", "label", "fraud_probability",
                               "threshold", "model"}
        assert result["prediction"] in (0, 1)
        assert result["label"] in ("Legitimate", "Fraud")
        assert 0.0 <= result["fraud_probability"] <= 1.0
        assert result["threshold"] == 0.5
        assert result["model"] == "TestModel"

    def test_label_matches_prediction(self, fitted_model, fitted_preprocessor,
                                      transaction_payload):
        result = predict_transaction(
            transaction_payload, model=fitted_model,
            preprocessor=fitted_preprocessor, threshold=0.5)
        expected = "Fraud" if result["prediction"] == 1 else LEGIT_LABEL
        assert result["label"] == expected

    def test_threshold_drives_prediction(self, fitted_model,
                                         fitted_preprocessor,
                                         transaction_payload):
        """Predictions must be monotone non-increasing as threshold rises,
        and a near-zero threshold must flag the transaction."""
        predictions = []
        for threshold in (0.0000001, 0.5, 0.99):
            result = predict_transaction(
                transaction_payload, model=fitted_model,
                preprocessor=fitted_preprocessor, threshold=threshold)
            predictions.append(result["prediction"])
        assert predictions[0] == 1  # everything flags at ~0 threshold
        assert predictions[0] >= predictions[1] >= predictions[2]

    def test_invalid_threshold_raises(self, fitted_model, fitted_preprocessor,
                                      transaction_payload):
        with pytest.raises(ValueError, match="Threshold"):
            predict_transaction(
                transaction_payload, model=fitted_model,
                preprocessor=fitted_preprocessor, threshold=1.5)


class TestBatch:
    def _batch_frame(self, synthetic_data):
        return synthetic_data[FEATURE_COLUMNS].head(8).copy()

    def test_batch_output_columns(self, fitted_model, fitted_preprocessor,
                                  synthetic_data):
        result = predict_batch(self._batch_frame(synthetic_data),
                               model=fitted_model,
                               preprocessor=fitted_preprocessor,
                               threshold=0.5)
        for column in ("prediction", "prediction_label",
                       "fraud_probability", "threshold", "model"):
            assert column in result.columns
        assert len(result) == 8
        assert result["fraud_probability"].between(0, 1).all()

    def test_batch_flags_all_with_low_threshold(self, fitted_model,
                                                fitted_preprocessor,
                                                synthetic_data):
        result = predict_batch(self._batch_frame(synthetic_data),
                               model=fitted_model,
                               preprocessor=fitted_preprocessor,
                               threshold=0.0000001)
        assert (result["prediction"] == 1).all()

    def test_batch_rejects_bad_input(self, fitted_model, fitted_preprocessor):
        bad = pd.DataFrame({"Time": [1.0], "Amount": [10.0]})  # no V columns
        with pytest.raises(ValueError, match="Missing"):
            predict_batch(bad, model=fitted_model,
                          preprocessor=fitted_preprocessor)


class TestExplain:
    def test_linear_coefficients_signed(self, fitted_model):
        from src.explain import get_feature_importance
        importance = get_feature_importance(fitted_model)
        assert not importance.empty
        assert bool(importance["signed"].iloc[0]) is True
        assert set(importance["direction"]).issubset(
            {"towards fraud", "towards legitimate"})

    def test_tree_importance_unsigned(self, fitted_preprocessor,
                                      synthetic_data):
        from sklearn.ensemble import RandomForestClassifier

        from config import RANDOM_STATE, TARGET_COLUMN
        from src.explain import get_feature_importance
        from src.preprocessing import transform_features

        X = synthetic_data[FEATURE_COLUMNS]
        y = synthetic_data[TARGET_COLUMN]
        mask = np.arange(len(X)) % 5 != 0
        X_t = transform_features(fitted_preprocessor, X[mask])
        forest = RandomForestClassifier(n_estimators=10,
                                        random_state=RANDOM_STATE)
        forest.fit(X_t, y[mask])

        importance = get_feature_importance(forest)
        assert not importance.empty
        assert bool(importance["signed"].iloc[0]) is False
        assert (importance["importance"] >= 0).all()

    def test_shap_missing_package_returns_none(self, fitted_model,
                                               fitted_preprocessor,
                                               synthetic_data):
        """If shap is absent, explanation must degrade to None gracefully."""
        from src.explain import get_shap_explanation
        from src.preprocessing import transform_features

        X = synthetic_data[FEATURE_COLUMNS].head(2)
        X_t = transform_features(fitted_preprocessor, X)
        result = get_shap_explanation(fitted_model, X_t)
        # Either shap works, or it returns None — never raises.
        assert result is None or set(result) == {"feature", "shap_value"}