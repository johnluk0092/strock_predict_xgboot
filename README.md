# Stroke Prediction Pipeline (XGBoost)

A complete machine learning pipeline for predicting stroke risk using XGBoost, with custom recall optimization, confounder analysis, and batch prediction logging.

---

## Project Overview

This project uses the Healthcare Stroke Dataset to build a high-sensitivity stroke screening model. Because stroke cases are rare (~5% of data), the model is optimized for **high recall** (catching as many stroke cases as possible) rather than overall accuracy.

---

## Repository Structure

```text
.
├── models/
│   └── xgboot_stroke/
│       ├── stroke_model.pkl
│       ├── column_transformer.pkl
│       ├── scaler.pkl
│       └── threshold.pkl
├── dataset/
│   └── healthcare-dataset-stroke-data.csv
├── test/
├── log/
│   └── evaluation_log.csv           # Evaluation metrics & drift log
├── sample_data.xlsx                 # Template for user input
├── p_strock_predict_pipe.py         # Main prediction & logging script
├── p_strock_predict.ipynb           # The process file on EDA, statistical testing, preprocessing, training model 
└── README.md

```
---

## Dataset

- **Source:** [Healthcare Dataset Stroke Data (Kaggle)](https://www.kaggle.com/datasets/aouatifcherdid/healthcare-dataset-stroke-data)
- **Target:** `stroke` (`0` = No Stroke, `1` = Stroke)
- **Class distribution:** ~95.1% No Stroke, ~4.9% Stroke

---

## Preprocessing

1. **One-Hot Encoding** categorical columns `[0, 4, 5, 6, 9]` using `ColumnTransformer`:
   `gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status`
2. **Standard Scaling** applied after encoding (fit on training data only).

---

## Model & Threshold Tuning

- **Algorithm:** XGBoost Classifier (`n_estimators=300`, `max_depth=4`, `learning_rate=0.05`, `scale_pos_weight` for imbalance)
- **Threshold tuning:** Searched `0.05–0.60` to maximize **Stroke Recall**
- **Chosen threshold:** `0.05`
- **Evaluation (default test):** High recall (~93.9%) with lower precision (~7.5%) — an intentional trade-off for medical screening where missing a stroke is far worse than a false alarm.

---

## Causal / Confounder Check

Logistic Regression (`statsmodels`) was used to check the effect of `hypertension` on `stroke`, controlling for confounders:

| Variable | Odds Ratio | p-value | Result |
|---|---:|---:|---|
| hypertension | 1.71 | 0.002 | Significant (treatment) |
| age | 1.07 | 0.000 | Strong confounder |
| avg_glucose_level | 1.005 | 0.000 | Strong confounder |
| heart_disease | 1.50 | 0.046 | Borderline |
| bmi | 1.004 | 0.760 | Not significant |

**Conclusion:** After adjusting for confounders, `hypertension` still significantly increases stroke odds. `age` and `avg_glucose_level` are the main confounders. No collider exists in this dataset.

---

## Final Evaluation Results

The model was evaluated on the test set using the tuned threshold **0.05** to maximize Stroke Recall.

### Confusion Matrix

| | Predicted No Stroke (0) | Predicted Stroke (1) |
|---|---:|---:|
| **Actual No Stroke (0)** | TN = 613 | FP = 566 |
| **Actual Stroke (1)** | FN = 3 | TP = 46 |

### Classification Metrics

| Metric | Score | Meaning |
|---|---:|---|
| **Accuracy** | 0.537 | Overall correctness (low because we accept many false alarms) |
| **Precision** | 0.075 (7.5%) | Of predicted strokes, 7.5% were actual strokes |
| **Recall (Stroke)** | **0.939 (93.9%)** | Caught 46 out of 49 actual stroke patients |
| **F1 Score** | 0.139 | Harmonic mean of precision and recall |


### Metric Formulas

- **Accuracy** = $$\frac{TP + TN}{TP + TN + FP + FN}$$
- **Precision** = $$\frac{TP}{TP + FP}$$
- **Recall** = $$\frac{TP}{TP + FN}$$
- **F1 Score** = $$2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

### K-Fold Cross-Validation (Default Threshold 0.50)

*(Note: Standard `cross_validate` uses default 0.50 threshold)*

| Metric | Mean ± Std |
|---|---:|
| Accuracy | 0.5537 ± 0.0091 |
| Precision | 0.0804 ± 0.0020 |
| Recall | **0.9089 ± 0.0284** |
| F1 | 0.1478 ± 0.0036 |

---

## How to Use (Prediction Pipeline)

### 1. Install dependencies
```bash
pip install -r requirements.txt
