# Credit Card Fraud Detection & Real-Time Risk Scoring System

End-to-end machine learning system that scores credit-card transactions for
fraud risk (0 = legitimate, 1 = fraud), compares **Logistic Regression**,
**Random Forest**, and **XGBoost** under a leakage-safe protocol, optimizes
the decision threshold on validation data, and serves everything through a
professional **Streamlit** application (single transaction, batch CSV,
dashboard, explainability).

> ⚠️ **Ethical use:** this is a portfolio/educational system trained on a
> public benchmark. It is **not** production-ready for a real bank without
> additional validation, security, monitoring, compliance, and real-world
> data testing. Do **not** enter real card numbers, CVV, PINs, passwords, or
> other sensitive payment credentials anywhere in this project.

---

## 1. Project Overview

| Item | Value |
|---|---|
| Task | Binary classification (fraud / legitimate) |
| Dataset | [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (2013 European cardholders) |
| Models | Logistic Regression · Random Forest · XGBoost |
| Primary selection metric | **PR-AUC (Average Precision)** |
| Threshold policy | Optimized on validation F1 over a 17-point grid |
| Serving | Streamlit app + `src/predict.py` inference module |
| Persistence | joblib artifacts in `models/` |
| Tests | pytest (`tests/`, synthetic data — never the real dataset) |

## 2. Business Problem

Banks must catch fraudulent transactions in milliseconds while not annoying
legitimate customers. The two error types have very different costs:

- **False negative** (missed fraud): direct chargeback losses + handling cost.
- **False positive** (blocked legit customer): review cost + customer friction.

A useful system therefore outputs a **calibrated risk score** and a
**business-tuned threshold**, not a blind 0.5 cut-off.

## 3. Objectives

1. Build a reproducible, leakage-free training pipeline with hard data
   validation (schema, dtypes, NaN/inf, duplicates, target integrity).
2. Compare three model families fairly under identical splits and metrics.
3. Handle extreme class imbalance correctly (class weighting + SMOTE on
   training data only; never on validation/test).
4. Select the best model by PR-AUC — never accuracy alone.
5. Optimize the operating threshold on validation data; evaluate the final
   test set exactly once.
6. Serve predictions through a Streamlit app with batch scoring, model
   selection, threshold slider, and explainability.

## 4. Dataset

Place the Kaggle dataset at:

```
data/raw/creditcard.csv
```

- **Rows:** 284,807 transactions (before duplicate removal)
- **Features:** `Time`, `V1`–`V28` (PCA-anonymized), `Amount`
- **Target:** `Class` (0 = legitimate, 1 = fraud)
- **Fraud rate:** ≈ 0.172% (~492 frauds)

The pipeline validates: dataset exists · required columns · target column ·
schema · data types · missing values · duplicates · infinite values · target
values. **If the dataset is missing, the project never fabricates data** —
it raises `DatasetNotFoundError` with download instructions.

## 5. Why Fraud Detection Is Challenging

- **Extreme rarity of the positive class** — accuracy is meaningless
  (an "all legitimate" model scores 99.83%).
- **Asymmetric error costs** — missed fraud vs false alarms.
- **Adversarial drift** — fraud patterns change over time.
- **Latency budgets** — scoring must be fast at serving time.
- **Anonymized features** — no human-readable semantics for V1–V28.

## 6. Class Imbalance

Two strategies are compared **per model**, selected on validation PR-AUC:

| Strategy | Mechanism | Where applied |
|---|---|---|
| Class weighting | `class_weight="balanced"` / `balanced_subsample` / `scale_pos_weight = n_legit / n_fraud` (computed from **training** labels only) | Model fitting |
| SMOTE | Synthetic minority oversampling inside an imbalanced-learn `Pipeline` | **Training partition only** |

SMOTE is never applied to validation or test data, and never before the
train/test split.

## 7. Data Preprocessing

- Split **first** (stratified train/validation/test), then fit preprocessing
  **only on the training partition** — prevents data leakage.
- `Time` and `Amount` standardized (`StandardScaler`); PCA features `V1–V28`
  pass through unchanged (already scaled by construction).
- The fitted `ColumnTransformer` is saved (`models/preprocessor.pkl`) and
  reused **verbatim** at inference — training/serving parity.
- Robust to NaN/inf/text inputs via validation + informative exceptions.

## 8. Models

| Model | Key configuration |
|---|---|
| Logistic Regression | `max_iter=1000`, `class_weight="balanced"` — interpretable baseline |
| Random Forest | `n_estimators=200`, `max_depth=12`, `min_samples_leaf=2`, `class_weight="balanced_subsample"` — regularized against overfitting |
| XGBoost | `n_estimators=300`, `max_depth=6`, `lr=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `eval_metric="aucpr"`, `scale_pos_weight` computed from training data |

If the `xgboost` package is unavailable, the pipeline falls back to
`HistGradientBoostingClassifier` (documented at runtime and in the printed
output).

## 9. Evaluation Metrics

All models are evaluated identically:

- Accuracy *(reported, never used alone for selection)*
- Precision, Recall, F1-score
- ROC-AUC
- **PR-AUC / Average Precision — primary metric** (`config.PRIMARY_METRIC`)
- Training time

## 10. Threshold Optimization

- Grid: 0.10–0.90 in steps of 0.05 (17 thresholds).
- Evaluated on **validation data only**; per-threshold precision, recall,
  F1, FP, FN are saved to `reports/threshold_analysis.csv`.
- Default selection criterion: maximum validation **F1**
  (`config.THRESHOLD_SELECTION_METRIC`) — a balanced business default.
- The chosen threshold is stored in `models/threshold.pkl`; the **final test
  set is evaluated exactly once** with it.
- The Streamlit app also exposes a live slider (0.01–0.99) so reviewers can
  study the precision/recall trade-off interactively.

## 11. Model Selection

Best model = highest **validation PR-AUC**; recall, precision, F1 and
ROC-AUC are secondary decision factors. The winner is saved to
`models/best_model.pkl` + `models/best_model_name.pkl`, and final metrics
are computed once on the untouched test set (`reports/final_metrics.json`).

## 12. Project Architecture

```
raw CSV ──> validate ──> dedupe ──> stratified split (train/val/test)
        │                                    │
        │                     fit preprocessor on TRAIN only
        │                                    │
        └────────── untouched until final eval ──> single final evaluation
                                 │
     train 3 models × 2 imbalance strategies (SMOTE = train only)
                                 │
              validation metrics ──> select best (PR-AUC)
                                 │
        threshold grid on VALIDATION ──> save threshold
                                 │
              ONE evaluation on TEST ──> final metrics + artifacts
```

## 13. Folder Structure

```
credit-card-fraud-detection/
├── app.py                     # Streamlit application (5 pages)
├── config.py                  # Central configuration (paths, constants)
├── convert_openml_to_csv.py   # Optional: OpenML parquet -> creditcard.csv
├── requirements.txt
├── pytest.ini
├── README.md
├── .gitignore
├── data/
│   ├── raw/                   # creditcard.csv (place dataset here)
│   └── processed/             # transformed train/validation partitions
├── models/                    # joblib artifacts (generated by training)
├── reports/
│   ├── model_comparison.csv
│   ├── threshold_analysis.csv
│   ├── final_metrics.json
│   └── figures/               # ROC/PR curves, confusion matrices, bars
├── src/
│   ├── data_loader.py         # loading + validation (informative exceptions)
│   ├── preprocessing.py       # splitting + reusable ColumnTransformer
│   ├── train.py               # end-to-end pipeline (python src/train.py)
│   ├── evaluate.py            # metrics, curves, plots, threshold analysis
│   ├── predict.py             # inference API (single + batch)
│   ├── explain.py             # feature importance / coefficients (+SHAP opt.)
│   ├── charts.py              # matplotlib figures used by the dashboard
│   ├── styles.py              # UI palette + injected stylesheet
│   ├── ui.py                  # reusable Streamlit widgets
│   └── utils.py               # artifact I/O, metric helpers
├── tests/                     # pytest suite (synthetic data)
└── .streamlit/config.toml
```

## 14. Installation

```bash
python -m venv .venv
```

Windows (cmd/PowerShell):

```bat
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

### Environment (verified)

Every result in section 20 was produced with the versions below. Dependencies
are declared as lower bounds only, so a clean install months later can pull
different major versions — reproduce these exact versions if you need
bit-identical numbers.

| Package | Version | Package | Version |
|---|---|---|---|
| Python | 3.11.9 | streamlit | 1.63.0 |
| pandas | 3.0.5 | matplotlib | 3.11.1 |
| numpy | 2.4.6 | seaborn | 0.13.2 |
| scikit-learn | 1.9.0 | joblib | 1.6.0 |
| imbalanced-learn | 0.14.2 | pytest | 9.1.1 |
| xgboost | 3.2.0 | pyarrow | 25.0.1 |

`shap` is optional (explainability degrades to native feature importance) and
is intentionally not installed by default.

## 15. Dataset Setup

1. Download `creditcard.csv` from
   [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
   (free account required).
2. Place it at `data/raw/creditcard.csv`.
3. Verify: `python -c "from src.data_loader import load_clean_data; from config import DATA_PATH; df = load_clean_data(DATA_PATH); print(df.shape)"`

**Do not commit the dataset** (~150 MB; Kaggle license restricts
redistribution). It is git-ignored on purpose.

## 16. Training

```bash
python src/train.py
```

The script prints dataset stats, per-model metrics, the best model block,
the optimized threshold, and the final test evaluation; it writes all
artifacts and reports.

## 17. Running Streamlit

```bash
streamlit run app.py
```

The app never retrains — it loads artifacts and shows a setup banner
(`Model artifacts not found. Run: python src/train.py`) when they are
missing.

The sidebar navigation has five pages; **Model Status** and **Dataset
Status** indicators sit at the bottom of the sidebar:

| Page | Contents |
| --- | --- |
| Dashboard | Dataset totals, final held-out test metrics, class distribution |
| Fraud Prediction | Single transaction scoring with model choice and threshold control, feature-attribution expander, and CSV batch scoring |
| Analytics | Class distribution, activity over time, amount distributions, ROC and precision-recall curves |
| Model Performance | Test metrics, confusion matrix, model comparison, threshold analysis, training profile |
| About | Dataset, processing pipeline, limitations, privacy notice, run instructions |

## 18. Running Tests

```bash
pytest
```

Tests run on a small deterministic synthetic dataset, so they execute
quickly and never depend on the real (large, licensed) dataset.

## 19. Batch Prediction

In the app: **Fraud Prediction → Batch Scoring → download the CSV template →
upload a CSV**.

- Required columns: `Time, V1..V28, Amount` (`Class` optional).
- Extra columns are ignored with a warning; missing columns or non-numeric /
  NaN / inf / negative-Amount values are rejected with clear messages.
- Output columns added: `prediction`, `prediction_label`,
  `fraud_probability`, `threshold`, `model`.
- If `Class` is present, accuracy/precision/recall/F1/ROC-AUC/PR-AUC are
  computed against it; otherwise inference only.
- Results are downloadable as CSV.

Programmatic API:

```python
from src.predict import predict_transaction, predict_batch

result = predict_transaction({"Time": 1000.0, "Amount": 49.9, "V1": 1.0})
```

## 20. Results

> **STATUS: COMPLETED** — these are the ACTUAL metrics produced by
> running `python src/train.py` on the real dataset (284,807 rows,
> 492 frauds, 0.1727% fraud rate).

Model comparison (validation set):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9714 | 0.0500 | 0.9043 | 0.0948 | 0.9780 | 0.7886 |
| Random Forest | 0.9996 | 0.8876 | 0.8404 | 0.8634 | 0.9799 | 0.8638 |
| XGBoost | 0.9997 | 0.9412 | 0.8511 | 0.8939 | 0.9761 | 0.8871 |

**Best model:** XGBoost (selected by validation PR-AUC = 0.8871)

**Optimized threshold:** 0.20 (selected on validation by max F1)

Final test-set evaluation (single pass on untouched test set):

| Metric | Value |
|---|---:|
| Accuracy | 0.9995 |
| Precision | 0.8837 |
| Recall | 0.8000 |
| F1 | 0.8398 |
| ROC-AUC | 0.9752 |
| PR-AUC | 0.8249 |
| Confusion matrix | TP=76, FP=10, FN=19, TN=56,641 |

All artifacts written to `models/` and `reports/`.

## 21. Screenshots

*(Placeholder — add screenshots after running the app.)*

- `docs/screenshots/dashboard.png` — Dashboard
- `docs/screenshots/single_prediction.png` — Fraud Prediction (single transaction)
- `docs/screenshots/batch_prediction.png` — Fraud Prediction (batch scoring)
- `docs/screenshots/model_comparison.png` — Model Performance (model comparison)
- `docs/screenshots/threshold_analysis.png` — Model Performance (threshold analysis)

No screenshots are faked; capture them from your own run with
`streamlit run app.py`.

## 22. Limitations

- Benchmark data (2013, PCA-anonymized): real traffic differs; V-features
  cannot be interpreted in business terms.
- No concept-drift monitoring, retraining loop, or online learning.
- Explainability is model attribution — **not causal explanation**.
- Single-machine training; no distributed pipeline or model registry.
- Streamlit app is a demonstration UI, not a hardened production service.

## 23. Future Improvements

- Hyperparameter search (Optuna/Bayes) with time-based CV.
- Cost-sensitive threshold selection using real FP/FN business costs.
- Calibrated probabilities (isotonic/Platt) before thresholding.
- Drift monitoring + scheduled retraining (MLflow/Evidently).
- SHAP-based local explanations behind a feature flag.
- FastAPI service + Docker for real deployment paths.

## 24. Disclaimer

This project is for education and portfolio demonstration. It must not be
used as the sole automated decision system for real financial transactions.
Any production fraud system requires legal/compliance review (e.g. GDPR/PSD2,
model-risk governance), security hardening, human-in-the-loop review, and
continuous monitoring. The authors are not liable for misuse.

## Data Leakage Audit

Explicit verification performed by the code structure (and unit-tested):

1. **Test data is never used to fit preprocessors** — `fit_preprocessor`
   receives only the training split (`tests/test_preprocessing.py::
   test_fit_only_on_train` verifies the stored scaler mean equals the
   train-subset mean).
2. **SMOTE only on training data** — applied inside an imbalanced-learn
   pipeline after splitting; validation/test partitions are untouched
   (`tests/test_model.py::test_smote_training_only`).
3. **Validation data is not used to fit the final model** — it is used only
   for strategy/model/threshold selection; fitting sees train data only.
4. **Final test set untouched until final evaluation** — `X_test` is first
   transformed and scored only after model+threshold selection.
5. **Threshold selected using validation data** — `threshold_analysis()` is
   documented and called with validation probabilities only.
6. **Final threshold evaluated once on the untouched test set** — single
   pass at the end of `run_training()`.
7. **No future information leaks into features** — features are only
   `Time`, PCA components, and `Amount` from the same transaction row; no
   target-derived or aggregate features are used.
8. **Batch inference uses identical preprocessing** — the same saved
   `preprocessor.pkl` is loaded and applied in `src/predict.py`, the
   Streamlit app, and the tests.

## Git & Artifacts Policy

`models/*.pkl`, `data/raw/creditcard.csv`, and generated reports are
**git-ignored on purpose**: the dataset is large and license-restricted;
model binaries are not diffable and are reproducible via
`python src/train.py`. Commit code + config; regenerate artifacts locally.
Use Git LFS or a private artifact store if your team must version them.