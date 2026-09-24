"""Credit Card Fraud Detection — Streamlit application.

Run with::

    streamlit run app.py

The user interface is split into three modules so that this file stays
readable: ``src/styles.py`` (stylesheet), ``src/ui.py`` (reusable widgets)
and ``src/charts.py`` (figures).

Machine-learning logic is untouched: every prediction comes from
``src/predict.py`` using the PRE-TRAINED artifacts in ``models/``
(produced by ``python src/train.py``). The app never retrains a model.

Privacy notice: do NOT enter real card numbers, CVV, PINs, passwords, or
other sensitive payment credentials. This tool scores anonymized PCA
features only and stores nothing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

# Make the project root importable regardless of how streamlit is launched.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    AMOUNT_COLUMN,
    COMPARISON_CSV,
    DATA_PATH,
    DEFAULT_THRESHOLD,
    FEATURE_COLUMNS,
    FINAL_METRICS_JSON,
    PCA_COLUMNS,
    PR_CURVES_CSV,
    PRIMARY_METRIC,
    ROC_CURVES_CSV,
    THRESHOLD_ANALYSIS_CSV,
    THRESHOLD_MAX,
    THRESHOLD_MIN,
    THRESHOLD_SELECTION_METRIC,
    TIME_COLUMN,
)
from src import charts as ch
from src import explain as ex
from src.predict import (
    load_all_models,
    load_best_model_name,
    load_preprocessor,
    load_threshold,
    predict_batch,
    predict_transaction,
)
from src.preprocessing import (
    PreprocessingError,
    separate_features_target,
    split_data,
    transform_features,
)
from src.styles import inject_css
from src.ui import (
    metric_cards,
    metric_note,
    render_footer,
    render_header,
    render_idle_result,
    render_prediction_result,
    render_section_title,
    render_status_row,
)
from src.utils import compute_classification_metrics

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES = [
    "Dashboard",
    "Fraud Prediction",
    "Analytics",
    "Model Performance",
    "About",
]
MODEL_OPTIONS = ["Best Model", "Logistic Regression", "Random Forest",
                 "XGBoost"]
ARTIFACT_MISSING_MSG = "Model artifacts not found. Run: python src/train.py"

# Models are loaded once per session; this app never retrains them.
@st.cache_resource(show_spinner="Loading trained models...")
def cached_load_all_models() -> Dict[str, Any]:
    return load_all_models()


@st.cache_resource(show_spinner="Loading preprocessor...")
def cached_load_preprocessor():
    return load_preprocessor()


@st.cache_resource(show_spinner="Loading threshold...")
def cached_load_threshold() -> float:
    return float(load_threshold())


@st.cache_resource(show_spinner="Loading best model name...")
def cached_load_best_model_name() -> str:
    return load_best_model_name()


@st.cache_data(show_spinner="Loading dataset...")
def load_dataset() -> Optional[pd.DataFrame]:
    """Load the full raw dataset; None when it is not available."""
    if not DATA_PATH.exists():
        return None
    try:
        return pd.read_csv(DATA_PATH)
    except Exception:
        return None


@st.cache_data(show_spinner="Reading report...")
def load_csv(path: Path) -> Optional[pd.DataFrame]:
    """Read a report CSV, or None when it does not exist yet."""
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


@st.cache_data(show_spinner="Reading final metrics...")
def cached_final_metrics() -> Optional[Dict[str, Any]]:
    """Metrics from reports/final_metrics.json (held-out test set)."""
    if not FINAL_METRICS_JSON.exists():
        return None
    try:
        return json.loads(FINAL_METRICS_JSON.read_text())
    except Exception:
        return None


@st.cache_data(show_spinner="Profiling dataset...")
def cached_dataset_profile() -> Optional[Dict[str, int]]:
    """Class counts and split sizes, computed the same way as training.

    Mirrors the training pipeline: exact duplicates are removed, then a
    stratified 60/20/20 train/validation/test split is applied.
    """
    frame = load_dataset()
    if frame is None:
        return None
    cleaned = frame.drop_duplicates().reset_index(drop=True)
    features, target = separate_features_target(cleaned)
    splits = split_data(features, target)
    return {
        "raw_rows": int(len(frame)),
        "duplicates": int(len(frame) - len(cleaned)),
        "cleaned_rows": int(len(cleaned)),
        "fraud": int((target == 1).sum()),
        "legitimate": int((target == 0).sum()),
        "train_rows": int(len(splits["train"][1])),
        "validation_rows": int(len(splits["validation"][1])),
        "test_rows": int(len(splits["test"][1])),
        "train_fraud": int((splits["train"][1] == 1).sum()),
    }


def artifacts_available() -> bool:
    """True when every artifact required for inference is present."""
    required = [
        "logistic_regression.pkl", "random_forest.pkl", "xgboost.pkl",
        "best_model.pkl", "best_model_name.pkl", "preprocessor.pkl",
        "threshold.pkl",
    ]
    return all((PROJECT_ROOT / "models" / name).exists() for name in required)


def missing_artifact_banner() -> None:
    st.error(ARTIFACT_MISSING_MSG)
    st.info(
        "Place the dataset at `data/raw/creditcard.csv`, then train from the "
        "project root. Training writes every required artifact into `models/`."
    )
    st.code("python src/train.py", language="bash")


def resolve_model(option: str) -> Tuple[Any, str]:
    """Map the model selector value to a fitted model and its display name."""
    best_name = cached_load_best_model_name()
    if option == "Best Model":
        return cached_load_all_models()[best_name], best_name
    return cached_load_all_models()[option], option


def default_threshold() -> float:
    """Saved operating threshold, or the project default when unavailable."""
    if artifacts_available():
        try:
            return cached_load_threshold()
        except Exception:
            pass
    return DEFAULT_THRESHOLD


def render_sidebar() -> str:
    """Project header, navigation, and system status. Returns the page name."""
    st.sidebar.markdown(
        '<div class="sidebar-brand">'
        '<div class="sb-title">Credit Card Fraud Detection</div>'
        '<div class="sb-sub">Transaction risk scoring</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    page = st.sidebar.radio("Navigation", NAV_PAGES)

    st.sidebar.divider()
    _render_sidebar_status()
    st.sidebar.caption(
        "Do not enter real credit card numbers, CVV, PINs, passwords, or "
        "other sensitive payment credentials."
    )
    return page


def _render_sidebar_status() -> None:
    """Simple model / dataset readiness indicators."""
    if artifacts_available():
        try:
            best_name = cached_load_best_model_name()
        except Exception:
            best_name = "unknown"
        render_status_row(True, "Model Status", f"Ready — {best_name}")
    else:
        render_status_row(False, "Model Status", "Not trained")

    frame = load_dataset()
    if frame is None:
        render_status_row(False, "Dataset Status", "Not found")
    else:
        render_status_row(True, "Dataset Status",
                          f"{len(frame):,} transactions loaded")


def page_dashboard() -> None:
    render_header("Credit Card Fraud Detection",
                  "Machine Learning Based Transaction Analysis")

    frame = load_dataset()
    if frame is None:
        st.warning("Dataset not found at `data/raw/creditcard.csv`. "
                   "Dataset statistics and charts are unavailable.")
    else:
        total = len(frame)
        fraud = int((frame["Class"] == 1).sum())
        legitimate = total - fraud
        metric_cards([
            {"title": "Total Transactions", "value": f"{total:,}",
             "description": "Rows in the raw dataset file"},
            {"title": "Fraud Transactions", "value": f"{fraud:,}",
             "description": "Labelled Class = 1"},
            {"title": "Legitimate Transactions", "value": f"{legitimate:,}",
             "description": "Labelled Class = 0"},
            {"title": "Fraud Rate", "value": f"{fraud / total:.3%}",
             "description": "Share of transactions that are fraud"},
        ])
        metric_note(
            "Counts are read directly from `data/raw/creditcard.csv`. The "
            "training pipeline removes exact duplicate rows before training."
        )

    _render_final_model_summary()

    if frame is not None:
        render_section_title("Class Distribution")
        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                ch.show(ch.class_distribution_figure(
                    int((frame["Class"] == 0).sum()),
                    int((frame["Class"] == 1).sum())))
        with right:
            with st.container(border=True):
                ch.show(ch.time_activity_figure(frame))
        metric_note(
            "Fraud is very rare, which is why accuracy alone is not a useful "
            "metric for this problem. See the Analytics page for details."
        )


def _render_final_model_summary() -> None:
    """Final held-out test metrics of the selected best model."""
    render_section_title("Final Model Evaluation — Held-out Test Set")
    metrics = cached_final_metrics()
    if metrics is None:
        st.info("`reports/final_metrics.json` not found. "
                "Run `python src/train.py` to generate the report.")
        return

    metric_cards([
        {"title": "Accuracy", "value": f"{metrics['accuracy']:.4f}",
         "description": "Share of all predictions that are correct"},
        {"title": "Precision", "value": f"{metrics['precision']:.4f}",
         "description": "Of flagged transactions, how many were fraud"},
        {"title": "Recall", "value": f"{metrics['recall']:.4f}",
         "description": "Of true frauds, how many were caught"},
        {"title": "F1 Score", "value": f"{metrics['f1']:.4f}",
         "description": "Balance of precision and recall"},
    ])
    metric_cards([
        {"title": "ROC-AUC", "value": f"{metrics['roc_auc']:.4f}",
         "description": "Ranking quality across all thresholds"},
        {"title": "PR-AUC", "value": f"{metrics['pr_auc']:.4f}",
         "description": "Primary selection metric for rare-class problems"},
        {"title": "Decision Threshold", "value": f"{metrics['threshold']:.2f}",
         "description": "Operating point chosen on validation data"},
    ])
    n_test = (metrics["tn"] + metrics["fp"] + metrics["fn"]
              + metrics["tp"])
    st.caption(
        f"Model: **{metrics['model']}** · Predicted once on the untouched "
        f"test split ({n_test:,} transactions). Full breakdown on the "
        f"Model Performance page."
    )


def _default_transaction_values(
    frame: Optional[pd.DataFrame],
) -> Dict[str, float]:
    """Neutral starting values; PCA medians from the real data when present."""
    defaults: Dict[str, float] = {column: 0.0 for column in PCA_COLUMNS}
    defaults[TIME_COLUMN] = 0.0
    defaults[AMOUNT_COLUMN] = 50.0
    if frame is not None:
        for column in PCA_COLUMNS:
            defaults[column] = float(frame[column].median())
        defaults[TIME_COLUMN] = float(frame[TIME_COLUMN].median())
        amount_median = float(frame[AMOUNT_COLUMN].median())
        defaults[AMOUNT_COLUMN] = round(amount_median, 2)
    return defaults


def _init_input_state(defaults: Dict[str, float]) -> None:
    """Seed widget state once so that Reset can restore these values."""
    for column, value in defaults.items():
        st.session_state.setdefault(f"tx_{column}", value)
    st.session_state.setdefault("tx_result", None)
    st.session_state.setdefault("tx_error", None)
    st.session_state.setdefault("tx_payload", None)
    st.session_state.setdefault("tx_model", "Best Model")


def _reset_inputs(defaults: Dict[str, float]) -> None:
    """Restore every input widget to its default value."""
    for column, value in defaults.items():
        st.session_state[f"tx_{column}"] = value
    st.session_state["tx_result"] = None
    st.session_state["tx_error"] = None
    st.session_state["tx_payload"] = None


def page_fraud_prediction() -> None:
    render_header("Fraud Prediction",
                  "Score a transaction using the trained model.")

    if not artifacts_available():
        missing_artifact_banner()
        return

    frame = load_dataset()
    defaults = _default_transaction_values(frame)
    _init_input_state(defaults)

    left, right = st.columns([3, 2], gap="large")

    with left:
        render_section_title("Transaction Input")
        c1, c2 = st.columns(2)
        c1.number_input("Time (seconds since first transaction)",
                        min_value=0.0, max_value=200_000.0, step=1.0,
                        key=f"tx_{TIME_COLUMN}",
                        help="Same field as the dataset Time column.")
        c2.number_input("Amount", min_value=0.0, max_value=100_000.0,
                        step=0.01, key=f"tx_{AMOUNT_COLUMN}",
                        help="Transaction amount in the dataset's units.")

        with st.expander("Advanced Features — PCA components V1 to V28"):
            st.caption(
                "The dataset ships these components already anonymized. The "
                "values below are dataset medians; replace them with real "
                "feature values when you have them."
            )
            pca_columns = st.columns(2)
            for index, column in enumerate(PCA_COLUMNS):
                pca_columns[index % 2].number_input(
                    column, step=0.01, format="%.4f", key=f"tx_{column}")

        render_section_title("Scoring Settings")
        s1, s2 = st.columns(2)
        selected_model = s1.selectbox(
            "Model", MODEL_OPTIONS, index=0,
            help=("'Best Model' is the artifact selected by PR-AUC in "
                  "training."))
        threshold = s2.slider(
            "Fraud threshold", min_value=THRESHOLD_MIN,
            max_value=THRESHOLD_MAX, value=float(default_threshold()),
            step=0.01, format="%.2f",
            help="Score above which a transaction is flagged as fraud.")

        b1, b2 = st.columns(2)
        predict_clicked = b1.button("Predict Transaction", type="primary",
                                    width="stretch")
        b2.button("Reset", on_click=_reset_inputs, args=(defaults,),
                  width="stretch")

        if predict_clicked:
            payload = {
                TIME_COLUMN: st.session_state[f"tx_{TIME_COLUMN}"],
                AMOUNT_COLUMN: st.session_state[f"tx_{AMOUNT_COLUMN}"],
                **{column: st.session_state[f"tx_{column}"]
                   for column in PCA_COLUMNS},
            }
            with st.spinner("Analyzing transaction..."):
                try:
                    model, model_name = resolve_model(selected_model)
                    result = predict_transaction(
                        payload, model=model,
                        preprocessor=cached_load_preprocessor(),
                        threshold=threshold, model_name=model_name)
                    st.session_state["tx_result"] = result
                    st.session_state["tx_payload"] = payload
                    st.session_state["tx_model"] = selected_model
                    st.session_state["tx_error"] = None
                except PreprocessingError as exc:
                    st.session_state["tx_result"] = None
                    st.session_state["tx_error"] = (
                        f"Please check the transaction features: {exc}")
                except ValueError as exc:
                    st.session_state["tx_result"] = None
                    st.session_state["tx_error"] = f"Invalid input: {exc}"
                except FileNotFoundError:
                    st.session_state["tx_result"] = None
                    st.session_state["tx_error"] = ARTIFACT_MISSING_MSG
                except Exception as exc:
                    st.session_state["tx_result"] = None
                    st.session_state["tx_error"] = (
                        f"Prediction failed: {type(exc).__name__}: {exc}")


    with right:
        render_section_title("Prediction Result")
        error = st.session_state.get("tx_error")
        result = st.session_state.get("tx_result")

        if error:
            st.error(error)
            render_idle_result("Prediction could not be completed.")
        elif result is None:
            render_idle_result()
            st.caption("The score is the model's fraud probability for the "
                       "features entered on the left.")
        else:
            render_prediction_result(result)
            if int(result["prediction"]) == 1:
                st.warning(
                    "Predicted fraudulent — route this transaction to a human "
                    "review queue. The score is a risk assessment, not a "
                    "final verdict.")
            else:
                st.info("Predicted legitimate — low predicted fraud risk. "
                        "This is a statistical assessment, not a guarantee.")
            _render_explanation()

    st.divider()
    render_section_title("Batch Scoring — Upload a CSV")
    st.caption(
        "Score many transactions at once. The file needs the dataset columns "
        "(Time, V1-V28, Amount) and may include a `Class` column to compare "
        "predictions against known labels."
    )
    _render_batch_section(selected_model, threshold)


def _render_explanation() -> None:
    """Feature-attribution expander for the transaction just scored."""
    payload = st.session_state.get("tx_payload")
    if not payload:
        return
    try:
        selected = st.session_state.get("tx_model", "Best Model")
        model, _ = resolve_model(selected)
        frame = pd.DataFrame([payload])[FEATURE_COLUMNS]
        transformed = transform_features(cached_load_preprocessor(), frame)
        explanation = ex.explain_transaction(
            model, transformed, use_shap=False)
        importance = explanation["importance"]
        if importance is None or importance.empty:
            return
        with st.expander("Top model-influencing features"):
            st.caption(
                "Features the model relied on most for this score. This is "
                "model attribution, not a causal explanation."
            )
            ch.show(ch.feature_importance_figure(importance, top_n=10))
            st.caption(f"Method: **{explanation['method']}**")
    except Exception:
        # Explanations must never break the prediction flow.
        return


def _render_batch_section(selected_model: str, threshold: float) -> None:
    """Score an uploaded CSV with the same pipeline used for single scoring."""
    template = pd.DataFrame([{column: 0.0 for column in FEATURE_COLUMNS}])
    st.download_button(
        "Download CSV template",
        template.to_csv(index=False),
        file_name="transaction_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])
    if uploaded is None:
        return

    try:
        raw = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read the CSV file: {exc}")
        return

    if raw.empty:
        st.error("The uploaded file contains no rows.")
        return

    missing = [c for c in FEATURE_COLUMNS if c not in raw.columns]
    if missing:
        st.error(f"Missing required columns: {missing}")
        st.caption("Expected columns: " + ", ".join(FEATURE_COLUMNS))
        return

    has_labels = "Class" in raw.columns
    features = raw[FEATURE_COLUMNS].copy()
    labels = None
    if has_labels:
        try:
            labels = raw["Class"].astype(int).to_numpy()
        except (TypeError, ValueError):
            # A malformed Class column must not crash the page.
            has_labels = False
            st.warning(
                "The `Class` column could not be read as 0/1 labels, so "
                "accuracy is not computed for this file."
            )

    try:
        model, model_name = resolve_model(selected_model)
        with st.spinner(f"Scoring {len(features):,} transactions..."):
            scored = predict_batch(
                features, model=model,
                preprocessor=cached_load_preprocessor(),
                threshold=threshold, model_name=model_name)
    except PreprocessingError as exc:
        st.error(f"Please check the uploaded data: {exc}")
        return
    except ValueError as exc:
        st.error(f"Invalid data: {exc}")
        return
    except FileNotFoundError:
        missing_artifact_banner()
        return
    except Exception as exc:
        st.error(f"Batch scoring failed: {type(exc).__name__}: {exc}")
        return

    _render_batch_summary(scored, model_name, selected_model, threshold,
                          labels if has_labels else None)
    _render_batch_results(scored)


def _render_batch_summary(scored: pd.DataFrame, model_name: str,
                          selected_model: str, threshold: float,
                          labels: Optional[np.ndarray]) -> None:
    """Score summary and, when labels are present, evaluation against them."""
    flagged = int((scored["prediction"] == 1).sum())
    metric_cards([
        {"title": "Transactions Scored", "value": f"{len(scored):,}",
         "description": "Rows read from the uploaded file"},
        {"title": "Flagged as Fraud", "value": f"{flagged:,}",
         "description": f"score >= {threshold:.2f}"},
        {"title": "Flag Rate", "value": f"{flagged / len(scored):.3%}",
         "description": "Share of rows flagged"},
        {"title": "Model Used", "value": model_name,
         "description": f"Selection: {selected_model}"},
    ])

    if labels is None:
        st.caption(
            "No `Class` column found, so accuracy cannot be computed for this "
            "file. Add the true labels to evaluate the predictions."
        )
        return

    metrics = compute_classification_metrics(
        labels, scored["fraud_probability"], threshold=threshold)
    render_section_title("Accuracy Against the Uploaded Labels")
    metric_cards([
        {"title": "Accuracy", "value": f"{metrics['accuracy']:.4f}",
         "description": "Correct predictions"},
        {"title": "Precision", "value": f"{metrics['precision']:.4f}",
         "description": "Flagged rows that were really fraud"},
        {"title": "Recall", "value": f"{metrics['recall']:.4f}",
         "description": "Frauds that were caught"},
        {"title": "F1 Score", "value": f"{metrics['f1']:.4f}",
         "description": "Balance of precision and recall"},
    ])
    counts = pd.DataFrame(
        [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]],
        index=["Actual Legitimate", "Actual Fraud"],
        columns=["Predicted Legitimate", "Predicted Fraud"],
    )
    left, right = st.columns([2, 3])
    with left:
        with st.container(border=True):
            ch.show(ch.confusion_matrix_figure(counts.to_numpy(),
                                               title="Uploaded data"))
    with right:
        metric_cards([
            {"title": "False Positives", "value": f"{metrics['fp']:,}",
             "description": "Legitimate rows flagged — manual review cost"},
        ])
        metric_cards([
            {"title": "False Negatives", "value": f"{metrics['fn']:,}",
             "description": "Missed frauds — chargeback cost"},
        ])


def _render_batch_results(scored: pd.DataFrame) -> None:
    """Preview and download of the scored rows."""
    display = scored.head(100).copy()
    display["fraud_probability"] = display["fraud_probability"].round(4)
    with st.expander(f"Scored transactions (showing {len(display):,} of "
                     f"{len(scored):,})"):
        st.dataframe(display, width="stretch")
    st.download_button(
        "Download scored results (CSV)",
        scored.to_csv(index=False),
        file_name="fraud_predictions.csv",
        mime="text/csv",
    )
    st.caption(
        "Scores are the model's fraud probabilities. Rows at or above the "
        "threshold are labelled Fraud and would be sent for manual review."
    )


def page_analytics() -> None:
    render_header(
        "Analytics",
        "Charts built from the dataset and the saved evaluation reports.",
    )

    frame = load_dataset()
    if frame is None:
        st.warning("Dataset not found at `data/raw/creditcard.csv`, so the "
                   "dataset charts are unavailable.")
    else:
        total = len(frame)
        fraud = int((frame["Class"] == 1).sum())
        st.caption(f"Source: `data/raw/creditcard.csv` — {total:,} "
                   "transactions, no sampling applied.")

        render_section_title("Class Distribution and Activity Over Time")
        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                ch.show(ch.class_distribution_figure(total - fraud, fraud))
        with right:
            with st.container(border=True):
                ch.show(ch.time_activity_figure(frame))
        metric_note(
            "Fraud is a tiny fraction of all transactions and appears in "
            "bursts rather than evenly over time."
        )

        render_section_title("Transaction Amounts")
        legit_amounts = frame.loc[frame["Class"] == 0, AMOUNT_COLUMN]
        fraud_amounts = frame.loc[frame["Class"] == 1, AMOUNT_COLUMN]
        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                ch.show(ch.amount_histogram_figure(frame[AMOUNT_COLUMN]))
        with right:
            with st.container(border=True):
                ch.show(ch.amount_by_class_figure(frame))
        metric_note(
            f"Mean amount — legitimate: {legit_amounts.mean():,.2f} · "
            f"fraud: {fraud_amounts.mean():,.2f}. Both axes use a log scale "
            "for the counts because legitimate rows dominate."
        )

    render_section_title("Model Evaluation Charts")
    roc = load_csv(ROC_CURVES_CSV)
    pr = load_csv(PR_CURVES_CSV)
    if roc is None and pr is None:
        st.info("`reports/roc_curves.csv` and `reports/pr_curves.csv` were "
                "not found. Run `python src/train.py` to generate them.")
        return

    baseline = None
    if frame is not None:
        baseline = float((frame["Class"] == 1).mean())
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            if roc is None:
                st.info("ROC curve report missing.")
            else:
                ch.show(ch.roc_curve_figure(roc))
    with right:
        with st.container(border=True):
            if pr is None:
                st.info("Precision-recall curve report missing.")
            else:
                ch.show(ch.pr_curve_figure(pr, baseline=baseline))
    metric_note(
        "Curves are computed on the validation split by the training script. "
        "The dashed line in the PR chart marks the no-skill level (random "
        "guessing) at the dataset's fraud rate."
    )


def page_model_performance() -> None:
    render_header(
        "Model Performance",
        "Evaluation of the trained models, read from the saved reports.",
    )

    metrics = cached_final_metrics()
    comparison = load_csv(COMPARISON_CSV)
    if metrics is None and comparison is None:
        st.warning(
            "No evaluation reports found. Run `python src/train.py` to "
            "generate `reports/*.csv` and `reports/final_metrics.json`."
        )
        return

    if metrics is not None:
        _render_final_metrics_block(metrics)
    if comparison is not None:
        _render_comparison_block(comparison)
    _render_threshold_block()
    _render_model_information()


def _render_final_metrics_block(metrics: Dict[str, Any]) -> None:
    """Held-out test metrics, confusion matrix, and error interpretation."""
    render_section_title("Final Model — Held-out Test Set")
    st.caption(f"Model: **{metrics['model']}** · operating threshold "
               f"**{metrics['threshold']:.2f}** · evaluated once on data the "
               "model never saw during training or threshold selection.")

    metric_cards([
        {"title": "Accuracy", "value": f"{metrics['accuracy']:.4f}",
         "description": "Correct predictions overall"},
        {"title": "Precision", "value": f"{metrics['precision']:.4f}",
         "description": "Flagged transactions that were fraud"},
        {"title": "Recall", "value": f"{metrics['recall']:.4f}",
         "description": "Fraud transactions that were caught"},
        {"title": "F1 Score", "value": f"{metrics['f1']:.4f}",
         "description": "Harmonic mean of precision and recall"},
    ])
    metric_cards([
        {"title": "ROC-AUC", "value": f"{metrics['roc_auc']:.4f}",
         "description": "True positive rate vs false positive rate"},
        {"title": "PR-AUC", "value": f"{metrics['pr_auc']:.4f}",
         "description": f"Primary selection metric ({PRIMARY_METRIC})"},
        {"title": "Decision Threshold", "value": f"{metrics['threshold']:.2f}",
         "description": f"Tuned to maximise {THRESHOLD_SELECTION_METRIC} on "
                        "validation data"},
    ])

    render_section_title("Confusion Matrix")
    counts = np.array([[metrics["tn"], metrics["fp"]],
                       [metrics["fn"], metrics["tp"]]])
    left, right = st.columns([2, 3])
    with left:
        with st.container(border=True):
            ch.show(ch.confusion_matrix_figure(counts, title="Test set"))
    with right:
        metric_cards([
            {"title": "False Positives", "value": f"{metrics['fp']:,}",
             "description": "Legitimate transactions sent for review"},
        ])
        metric_cards([
            {"title": "False Negatives", "value": f"{metrics['fn']:,}",
             "description": "Fraud transactions that were missed"},
        ])
        st.caption(
            "In fraud detection the two error types have different costs: a "
            "false positive costs manual review time and customer friction, "
            "while a false negative is a chargeback loss. The threshold moves "
            "the balance between them."
        )

    with st.expander("How to read these metrics"):
        st.markdown(
            "- **Accuracy** looks high even for a model that never predicts "
            "fraud, because fraud is so rare here.\n"
            "- **Precision** answers: when we flag a transaction, how often "
            "are we right?\n"
            "- **Recall** answers: of all real frauds, how many did we "
            "catch?\n"
            "- **F1** combines both into a single number.\n"
            "- **ROC-AUC** measures ranking quality; **PR-AUC** is the more "
            "informative ranking metric for imbalanced data and is therefore "
            "used to pick the best model.\n"
            "- The **threshold** converts a probability into a decision. It "
            "was chosen on the validation split, not on the test set, so the "
            "test numbers stay honest."
        )


def _render_comparison_block(comparison: pd.DataFrame) -> None:
    """Model comparison table and chart, from reports/model_comparison.csv."""
    render_section_title("Model Comparison — Validation Set")
    numeric = [column for column in
               ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
               if column in comparison.columns]
    if not numeric:
        st.info("The comparison report does not contain any metric columns.")
        return

    default = PRIMARY_METRIC if PRIMARY_METRIC in numeric else numeric[0]
    selected = st.selectbox("Metric", numeric, index=numeric.index(default))
    with st.container(border=True):
        ch.show(ch.model_comparison_figure(comparison, selected))

    display = comparison.copy()
    for column in numeric:
        display[column] = display[column].round(4)
    st.dataframe(display, width="stretch")

    if PRIMARY_METRIC in comparison.columns and "model" in comparison.columns:
        best = comparison.loc[comparison[PRIMARY_METRIC].idxmax(), "model"]
        st.caption(
            f"Best model by {PRIMARY_METRIC.upper()} (the primary selection "
            f"metric for imbalanced data): **{best}**."
        )


def _render_threshold_block() -> None:
    """Precision / recall / F1 trade-off across candidate thresholds."""
    analysis = load_csv(THRESHOLD_ANALYSIS_CSV)
    if analysis is None or "threshold" not in analysis.columns:
        return

    render_section_title("Threshold Analysis — Validation Set")
    saved = default_threshold()
    with st.container(border=True):
        ch.show(ch.threshold_analysis_figure(analysis, saved))

    if THRESHOLD_SELECTION_METRIC in analysis.columns:
        best = analysis.loc[analysis[THRESHOLD_SELECTION_METRIC].idxmax()]
        metric_cards([
            {"title": "Selected Threshold",
             "value": f"{float(best['threshold']):.2f}",
             "description": f"Highest {THRESHOLD_SELECTION_METRIC.upper()} on "
                            "validation data"},
            {"title": "Precision at Threshold",
             "value": f"{float(best['precision']):.4f}",
             "description": "Flagged transactions that were fraud"},
            {"title": "Recall at Threshold",
             "value": f"{float(best['recall']):.4f}",
             "description": "Frauds caught at this threshold"},
        ])
    st.caption(
        "Raising the threshold flags fewer transactions (higher precision, "
        "lower recall); lowering it catches more fraud but creates more false "
        "alarms. The saved operating threshold is marked with the dashed line."
    )
    with st.expander("Threshold table"):
        st.dataframe(analysis.round(4), width="stretch")


def _render_model_information() -> None:
    """Training profile, feature list, and artifact locations."""
    render_section_title("Model Information")
    profile = cached_dataset_profile()
    if profile is None:
        st.caption("Dataset not available, so the training profile cannot be "
                   "shown.")
    else:
        ratio = profile["legitimate"] / max(profile["fraud"], 1)
        metric_cards([
            {"title": "Rows Used for Training",
             "value": f"{profile['cleaned_rows']:,}",
             "description": f"{profile['duplicates']:,} exact duplicate rows "
                            f"removed from {profile['raw_rows']:,}"},
            {"title": "Fraud Samples", "value": f"{profile['fraud']:,}",
             "description": "Positives available after cleaning"},
            {"title": "Class Imbalance", "value": f"1 : {ratio:.0f}",
             "description": "Fraud to legitimate ratio"},
        ])
        metric_cards([
            {"title": "Training Split (60%)",
             "value": f"{profile['train_rows']:,}",
             "description": f"{profile['train_fraud']:,} fraud samples"},
            {"title": "Validation Split (20%)",
             "value": f"{profile['validation_rows']:,}",
             "description": "Used for model and threshold selection"},
            {"title": "Test Split (20%)",
             "value": f"{profile['test_rows']:,}",
             "description": "Scored once for the final report"},
        ])
        metric_note(
            "Splits are stratified by class and reproducible "
            "(random_state=42), "
            "so the fraud ratio is preserved in every split."
        )

    if artifacts_available():
        st.caption(
            f"Artifacts in `models/`: best model "
            f"(**{cached_load_best_model_name()}**), logistic regression, "
            "random forest, xgboost, fitted preprocessor, and the saved "
            "decision threshold. The app only loads these files — it never "
            "retrains a model."
        )
    else:
        missing_artifact_banner()

    with st.expander("Feature list (31 inputs)"):
        st.write(", ".join(FEATURE_COLUMNS))
        st.caption(
            "`Time` and `Amount` are scaled by the fitted preprocessor; "
            "V1–V28 are the anonymized PCA components provided by the dataset "
            "publisher."
        )


def page_about() -> None:
    render_header(
        "About This Project",
        "What the application does, which data it uses, and its limits.",
    )

    render_section_title("Purpose")
    st.markdown(
        "This application scores anonymized credit card transactions with "
        "machine-learning models that were trained offline by "
        "`src/train.py`. It is an educational and portfolio project: it shows "
        "the full path from data preparation and class-imbalance handling to "
        "threshold selection, evaluation, and interactive scoring."
    )

    render_section_title("Dataset")
    frame = load_dataset()
    if frame is None:
        st.caption(
            "`data/raw/creditcard.csv` is not present in this checkout.")
    else:
        fraud = int((frame["Class"] == 1).sum())
        st.markdown(
            f"- Public credit card fraud dataset with **{len(frame):,}** "
            "transactions and 31 numeric features "
            "(Time, V1–V28, Amount).\n"
            f"- **{fraud:,}** transactions are labelled fraud "
            f"({fraud / len(frame):.3%}), the rest are legitimate.\n"
            "- V1–V28 are the result of a PCA transformation applied by the "
            "publisher, so they carry no business meaning and the original "
            "features cannot be recovered.\n"
            "- The dataset contains no customer identities, card numbers, or "
            "other personal data."
        )

    render_section_title("Processing Pipeline")
    st.markdown(
        "1. **Cleaning** — exact duplicate rows are removed before training.\n"
        "2. **Splitting** — a stratified 60/20/20 train/validation/test split "
        "with `random_state=42`, so the rare fraud class is represented in "
        "every split.\n"
        "3. **Scaling** — `Time` and `Amount` are standardised; the PCA "
        "components are left as they are.\n"
        "4. **Imbalance handling** — class weights / resampling strategies "
        "are compared during training instead of being assumed.\n"
        "5. **Training** — logistic regression, random forest, and XGBoost "
        "are trained and compared on the validation split.\n"
        "6. **Selection** — the model with the best PR-AUC wins, because "
        "accuracy and ROC-AUC are misleading for very rare classes.\n"
        "7. **Threshold tuning** — the decision threshold is chosen on the "
        "validation set for the best F1, then applied unchanged to the test "
        "set.\n"
        "8. **Reporting** — metrics, curves, and figures are written to "
        "`reports/`; models and the preprocessor are saved to `models/` and "
        "loaded by this app."
    )

    render_section_title("Limitations")
    st.markdown(
        "- Scores are **statistical estimates, not proof** of fraud. A high "
        "score means the transaction looks like the fraud patterns the model "
        "learned, not that fraud definitely occurred.\n"
        "- Feature attributions show **which features the model relied on**, "
        "not the cause of the transaction outcome.\n"
        "- The models were trained on a historical sample. Fraud patterns "
        "change, so real deployments need monitoring and retraining.\n"
        "- The dataset's fraud rate is far lower than in many real "
        "portfolios, "
        "and the anonymized features limit how far the results generalise."
    )

    render_section_title("Privacy")
    st.markdown(
        "Do **not** enter real credit card numbers, CVV codes, PINs, "
        "passwords, or other sensitive payment credentials. The app accepts "
        "only numeric PCA features and transaction metadata, and it stores "
        "nothing: uploads and inputs stay in the running Streamlit session."
    )

    render_section_title("Running the Project")
    st.code(
        "pip install -r requirements.txt\n"
        "python src/train.py      # creates models/ and reports/\n"
        "streamlit run app.py     # starts this application\n"
        "python -m pytest         # runs the test suite",
        language="bash",
    )


def main() -> None:
    inject_css()
    page = render_sidebar()
    if page == "Dashboard":
        page_dashboard()
    elif page == "Fraud Prediction":
        page_fraud_prediction()
    elif page == "Analytics":
        page_analytics()
    elif page == "Model Performance":
        page_model_performance()
    else:
        page_about()
    render_footer()


if __name__ == "__main__":
    main()

