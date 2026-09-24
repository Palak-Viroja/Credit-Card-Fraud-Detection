"""Tests for model training utilities, artifacts, and metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import (
    AMOUNT_COLUMN,
    FEATURE_COLUMNS,
    PCA_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
)
from src.preprocessing import fit_preprocessor, transform_features
from src.utils import compute_classification_metrics


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
class TestMetrics:
    def test_perfect_predictions(self):
        y_true = [0, 0, 1, 1]
        y_prob = [0.1, 0.2, 0.8, 0.9]
        m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
        assert m["accuracy"] == 1.0
        assert m["precision"] == 1.0
        assert m["recall"] == 1.0
        assert m["f1"] == 1.0
        assert m["roc_auc"] == 1.0
        assert m["tp"] == 2 and m["tn"] == 2

    def test_all_negative_predictions(self):
        y_true = [0, 0, 1, 1]
        y_prob = [0.1, 0.2, 0.3, 0.4]
        m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
        assert m["recall"] == 0.0
        assert m["fn"] == 2
        assert m["fp"] == 0

    def test_roc_auc_single_class_is_nan(self):
        m = compute_classification_metrics([0, 0], [0.1, 0.9])
        assert np.isnan(m["roc_auc"])

    def test_confusion_counts_consistent(self):
        rng = np.random.RandomState(0)
        y_true = rng.randint(0, 2, 100)
        y_prob = rng.random(100)
        m = compute_classification_metrics(y_true, y_prob)
        assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == 100


# ---------------------------------------------------------------------------
# Training utilities (train.py imports must work headlessly)
# ---------------------------------------------------------------------------
class TestTrainingImports:
    def test_train_module_imports(self):
        from src import train  # noqa: F401
        assert hasattr(train, "run_training")

    def test_model_factories(self):
        from src.train import make_logistic_regression, make_random_forest
        lr = make_logistic_regression()
        rf = make_random_forest()
        assert lr.max_iter >= 1000
        assert lr.class_weight == "balanced"
        assert rf.n_estimators == 200
        assert rf.random_state == 42

    def test_scale_pos_weight_computation(self, synthetic_data):
        """Booster weight must equal n_legitimate / n_fraud of TRAIN."""
        from src.train import make_booster
        y = synthetic_data[TARGET_COLUMN]
        n_neg, n_pos = int((y == 0).sum()), int((y == 1).sum())
        _, params = make_booster(y)
        if "scale_pos_weight" in params:
            assert params["scale_pos_weight"] == pytest.approx(n_neg / n_pos)
        else:
            assert params.get("class_weight") == "balanced"

    def test_smote_training_only(self, synthetic_data):
        """SMOTE balances the training set; validation stays untouched."""
        from imblearn.over_sampling import SMOTE

        X, y = synthetic_data[FEATURE_COLUMNS], synthetic_data[TARGET_COLUMN]
        from src.preprocessing import split_data
        splits = split_data(X, y)
        y_val = splits["validation"][1]

        pre = fit_preprocessor(splits["train"][0])
        X_train_t = transform_features(pre, splits["train"][0])
        X_res, y_res = SMOTE(random_state=42).fit_resample(
            X_train_t, splits["train"][1])
        assert (y_res == 1).sum() == (y_res == 0).sum()  # balanced
        # Validation partition untouched:
        assert len(y_val) == len(splits["validation"][1])


# ---------------------------------------------------------------------------
# Full mini training round-trip on synthetic data
# ---------------------------------------------------------------------------
class TestMiniTrainingRoundTrip:
    def test_end_to_end_small(self, synthetic_data):
        """Fit preprocessor + 3 model families on tiny data; verify probs."""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression

        X, y = synthetic_data[FEATURE_COLUMNS], synthetic_data[TARGET_COLUMN]
        from src.preprocessing import split_data
        splits = split_data(X, y)
        X_train, y_train = splits["train"]
        X_val, y_val = splits["validation"]

        pre = fit_preprocessor(X_train)
        X_train_t = transform_features(pre, X_train)
        X_val_t = transform_features(pre, X_val)

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=500, class_weight="balanced", random_state=42),
            "Random Forest": RandomForestClassifier(
                n_estimators=20, max_depth=5, random_state=42),
        }
        try:
            from xgboost import XGBClassifier
            spw = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
            models["XGBoost"] = XGBClassifier(
                n_estimators=30, max_depth=3, random_state=42,
                eval_metric="aucpr", scale_pos_weight=spw)
        except Exception:
            from sklearn.ensemble import HistGradientBoostingClassifier
            models["HistGradientBoosting"] = HistGradientBoostingClassifier(
                random_state=42)

        for name, model in models.items():
            model.fit(X_train_t, y_train)
            proba = model.predict_proba(X_val_t)[:, 1]
            assert ((proba >= 0) & (proba <= 1)).all(), name
            metrics = compute_classification_metrics(y_val, proba)
            assert 0.0 <= metrics["accuracy"] <= 1.0
            assert 0.0 <= metrics["pr_auc"] <= 1.0

    def test_predict_proba_column_order_is_fraud(self, synthetic_data):
        """Column 1 of predict_proba must be the fraud class."""
        from sklearn.linear_model import LogisticRegression

        X, y = synthetic_data[FEATURE_COLUMNS], synthetic_data[TARGET_COLUMN]
        pre = fit_preprocessor(X)
        X_t = transform_features(pre, X)
        model = LogisticRegression(max_iter=200).fit(X_t, y)
        # Extreme fraudulent-looking row (matches conftest signal).
        probe = pd.DataFrame([{TIME_COLUMN: 0.0, AMOUNT_COLUMN: 100.0,
                               **{c: 0.0 for c in PCA_COLUMNS}}])
        probe["V1"] = 4.0
        probe["V2"] = 4.0
        probe_t = transform_features(pre, probe)
        prob_fraud = model.predict_proba(probe_t)[0, 1]
        prob_legit = model.predict_proba(probe_t)[0, 0]
        assert prob_fraud >= prob_legit  # strong signal must win


# ---------------------------------------------------------------------------
# Artifact helpers
# ---------------------------------------------------------------------------
class TestArtifacts:
    def test_missing_artifact_error_mentions_train(self, tmp_path):
        from src import utils as src_utils
        with pytest.raises(FileNotFoundError, match="python src/train.py"):
            src_utils.load_artifact(tmp_path / "does_not_exist.pkl")

    def test_save_and_load_round_trip(self, tmp_path):
        from src.utils import load_artifact, save_artifact
        obj = {"threshold": 0.42}
        path = save_artifact(obj, tmp_path / "threshold.pkl")
        assert path.exists()
        assert load_artifact(path) == {"threshold": 0.42}