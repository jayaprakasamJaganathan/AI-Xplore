# Linear and Logistic Regression

Implementation of **Linear Regression** and **Logistic Regression** across 12
industry datasets each using scikit-learn, applying a consistent train/evaluate
pipeline to both continuous and binary classification targets.

## Overview

* **Linear regression** predicts a continuous target (`revenue`, `mileage`,
  `spend`, `demand`, `cpu_usage`, etc.) from input features.
* **Logistic regression** predicts a `0/1` class (`fraud`, `churn`,
  `intrusion`, `stockout_risk`, etc.) by mapping a linear score through the
  sigmoid function and thresholding at 0.5.

Each model is fit on an 80% training split and evaluated on the remaining 20%
test set.

## Algorithm

### Linear Regression
* **Goal**: model the linear relationship between input features and a
  continuous target.
* **Fit**: ordinary least squares via `sklearn.linear_model.LinearRegression`.
* **Loss**: Mean Squared Error (MSE).
* **Assumptions**: linearity in parameters, independent errors, constant
  variance (homoscedasticity).

### Logistic Regression
* **Goal**: binary classification via class probability estimation.
* **Fit**: maximum likelihood with L2 regularization via
  `sklearn.linear_model.LogisticRegression`.
* **Loss**: cross-entropy (log loss), with sigmoid activation.
* **Decision boundary**: linear, using a 0.5 probability threshold by default.

## Datasets

Twelve industry datasets per task are stored locally under `data/`:

| Industry | Regression target (continuous) | Logistic target (0/1) |
|---|---|---|
| adtech | revenue | converted |
| automotive | mileage | risky_driving |
| bfsi | spend | fraud |
| civil | strength | quality_pass |
| cybersecurity | latency | intrusion |
| edtech | final_score | high_performer |
| energy | energy_usage | peak_load |
| healthcare | risk_score | disease_risk |
| hr | salary | attrition |
| it_infra | cpu_usage | failure_risk |
| supply_chain | demand | stockout_risk |
| telecom | bill_amount | churn |

Each CSV has 10,000 rows. Datasets containing categorical columns are one-hot
encoded before modeling.

## Implementation Details

* **Pipeline**: one reusable function per notebook handles encoding,
  train/test splitting, scaling, fitting, and scoring across all 12 datasets.
* **Categorical encoding**: non-numeric columns are encoded with
  `pd.get_dummies`.
* **Feature scaling**: `StandardScaler` is fit on training data only and applied
  to the test set.
* **Splits**: 80/20 random split for regression (`random_state=42`); stratified
  80/20 split for logistic regression to preserve class proportions.
* **Metrics**: RMSE, MAE, and R² for regression; accuracy, precision, recall,
  F1, ROC-AUC, and confusion matrices (`TN, FP, FN, TP`) for classification.

## Results

Both notebooks execute offline without errors:

* **Linear regression**: R² ranges from 0.595 (`supply_chain` / `demand`) to
  0.983 (`hr` / `salary`), with most industries above 0.85.
* **Logistic regression**: accuracy ranges from 0.994 to 1.000 and ROC-AUC is
  near 1.000 across all 12 datasets. Several datasets are imbalanced (for
  example, `healthcare` has ~3.9% positives and `bfsi` has ~11.2% negatives),
  so precision, recall, F1, and confusion counts are printed alongside accuracy.

## How to Run

```bash
cd code/notebooks
jupyter notebook
```

Open and run:
1. `linear_regression_implementation.ipynb`
2. `logistic_regression_implementation.ipynb`

## Key Takeaways

1. **R²** summarizes how much target variance a regression model explains,
   while **RMSE** and **MAE** express error in the target's units.
2. **Accuracy alone hides minority-class errors** on imbalanced data;
   precision, recall, F1, and confusion matrices show the trade-off clearly.
3. **Fitting `StandardScaler` only on training data** avoids leakage and helps
   logistic regression converge cleanly.
4. **Stratified splits** keep train and test class proportions consistent on
   imbalanced targets.
