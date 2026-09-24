"""Model explainability: feature importance and (optional) SHAP values.

Important framing: these outputs describe WHICH FEATURES THE MODEL RELIED ON
(association), not what CAUSED the transaction to be fraudulent. Feature
importance is model attribution, never causal evidence. The docstrings and
the Streamlit UI both make this explicit.

SHAP is optional: if the package is unavailable or incompatible, we degrade
gracefully to native feature importances / coefficients instead of failing.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.preprocessing import TRANSFORMED_COLUMNS

# Features the models see after preprocessing: [Time, Amount, V1..V28].
MODEL_INPUT_FEATURES: List[str] = list(TRANSFORMED_COLUMNS)

_FALLBACK_IMPORTANCE = pd.DataFrame(
    columns=["feature", "importance", "signed", "direction"]
)


def _empty_importance() -> pd.DataFrame:
    """Return an empty importance table with the canonical columns."""
    return _FALLBACK_IMPORTANCE.copy()


def _to_frame(
    pairs: List[Dict[str, Any]],
    signed: bool,
) -> pd.DataFrame:
    """Normalise importance rows into a consistent DataFrame shape."""
    if not pairs:
        return _empty_importance()
    frame = pd.DataFrame(pairs)
    frame["importance"] = frame["importance"].astype(float)
    frame["signed"] = bool(signed)
    frame["direction"] = ""
    if signed and "importance" in frame.columns:
        frame["direction"] = np.where(
            frame["importance"] >= 0, "towards fraud", "towards legitimate"
        )
        frame["importance"] = frame["importance"].abs()
    frame = frame.sort_values("importance", ascending=False)
    return frame.reset_index(drop=True)


def get_feature_importance(model: Any) -> pd.DataFrame:
    """Extract native model attributions with the correct sign semantics.

    * Linear models  -> coefficients (signed: +/- means pushes towards fraud
      or towards legitimate).
    * Tree ensembles -> feature_importances_ (magnitude only, always >= 0).
    """
    if model is None:
        return _empty_importance()

    coef = getattr(model, "coef_", None)
    if coef is not None:
        values = np.ravel(coef)
        if len(values) == len(MODEL_INPUT_FEATURES):
            return _to_frame(
                [{"feature": f, "importance": float(v)}
                 for f, v in zip(MODEL_INPUT_FEATURES, values)],
                signed=True,
            )

    # Tree-based models with impurity/usage-based importances.
    importance = getattr(model, "feature_importances_", None)
    if importance is not None:
        values = np.ravel(importance)
        if len(values) == len(MODEL_INPUT_FEATURES):
            return _to_frame(
                [{"feature": f, "importance": float(v)}
                 for f, v in zip(MODEL_INPUT_FEATURES, values)],
                signed=False,
            )

    return _empty_importance()


def get_shap_explanation(
    model: Any,
    X_transformed: pd.DataFrame,
    max_evals: int = 200,
) -> Optional[Dict[str, Any]]:
    """Attempt a SHAP explanation; return None when unavailable/incompatible.

    Returns ``{"feature": [...], "shap_value": [...]}`` for a single row, or
    ``None`` if SHAP cannot run (missing package, API mismatch, explainer
    failure). We never fabricate SHAP output.
    """
    try:
        import shap  # optional dependency
    except Exception:
        return None

    try:
        if hasattr(model, "predict_proba"):
            explainer = shap.Explainer(model.predict_proba,
                                       X_transformed.to_numpy())
            explanation = explainer(X_transformed.to_numpy()[:1],
                                    max_evals=max_evals)
            values = np.asarray(explanation.values)
            # Binary predict_proba -> shape (rows, features, classes).
            if values.ndim == 3:
                values = values[0, :, -1]
            else:
                values = values[0]
            features = list(X_transformed.columns)
        else:
            return None
        return {"feature": features, "shap_value": values.tolist()}
    except Exception:
        # Compatibility problems must degrade, never crash the app.
        return None


def explain_transaction(
    model: Any,
    X_transformed: pd.DataFrame,
    use_shap: bool = False,
) -> Dict[str, Any]:
    """Explain one already-preprocessed transaction.

    Returns::

        {
            "importance": DataFrame[feature, importance, signed, direction],
            "method": "coefficients" | "feature_importance" | "shap" | "none",
        }
    """
    importance = get_feature_importance(model)
    method = "none"
    if not importance.empty:
        method = "coefficients" if bool(importance["signed"].iloc[0]) \
            else "feature_importance"

    shap_used = False
    if use_shap and X_transformed is not None and not X_transformed.empty:
        shap_result = get_shap_explanation(model, X_transformed)
        if shap_result is not None:
            shap_frame = pd.DataFrame(shap_result)
            shap_frame["importance"] = shap_frame["shap_value"].abs()
            shap_frame["signed"] = True
            shap_frame["direction"] = np.where(
                shap_frame["shap_value"] >= 0,
                "towards fraud", "towards legitimate",
            )
            shap_frame = shap_frame[["feature", "importance", "signed",
                                     "direction"]]
            importance = shap_frame.sort_values(
                "importance", ascending=False).reset_index(drop=True)
            method, shap_used = "shap", True

    return {"importance": importance, "method": method, "shap": shap_used}


def top_features_for_model(model: Any, top_n: int = 10) -> pd.DataFrame:
    """Convenience wrapper: top-N native importances for a fitted model."""
    return get_feature_importance(model).head(top_n)