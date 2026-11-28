# Employee Attrition Prediction with Neural Network (MLPClassifier)

Binary classification pipeline predicting employee `Attrition` (`Yes` / `No`)
using a scikit-learn `MLPClassifier` compared against a `DummyClassifier`
majority-class baseline.

## Overview

The project analyzes 1,470 HR employee records across seven input features
(five numerical and two categorical) to measure observed attrition patterns,
prevent preprocessing leakage with `ColumnTransformer` inside a `Pipeline`,
and evaluate how effectively a single-hidden-layer neural network identifies
actual departures on held-out test records.

## Algorithm

* **Preprocessing (`ColumnTransformer`)**:
  * Numerical (`Age`, `DistanceFromHome`, `MonthlyIncome`, `YearsAtCompany`,
    `JobSatisfaction`): median imputation followed by `StandardScaler` (fit on
    training data only).
  * Categorical (`Department`, `OverTime`): most-frequent imputation followed
    by `OneHotEncoder(handle_unknown="ignore")`.
* **Baseline**: `DummyClassifier(strategy="most_frequent")`.
* **Neural Network**: `MLPClassifier(hidden_layer_sizes=(16,), max_iter=500,
  random_state=42)` (1 hidden layer with 16 neurons).

## Datasets

* `data/WA_Fn-UseC_-HR-Employee-Attrition_16112026.csv`: 1,470 employee
  records and 35 columns (0 missing values; `Attrition` is 16.12% `Yes` and
  83.88% `No`).
* Identifiers (`EmployeeNumber`) and target (`Attrition`) are excluded from
  the feature matrix `X`, leaving the 7 selected input features.

## Implementation Details

* Stratified 80/20 train-test split (`1,176` train, `294` test,
  `random_state=42`), preserving the ~16.1% attrition rate in both splits.
* All preprocessing transforms fit exclusively on the training partition
  through a scikit-learn `Pipeline`.
* Evaluated using accuracy, precision, recall, F1-score (`Attrition = Yes`
  as positive class), confusion matrix counts, and individual error inspection
  via `predict_proba()`.

## Results

* **Overtime pattern**: employees with `OverTime = Yes` had `30.53%` attrition
  (`127 / 416`), compared to `10.44%` (`110 / 1,054`) for `OverTime = No` (a
  `20.09` percentage-point difference).
* **Test metrics (294 records, 47 actual departures)**:
  * `DummyClassifier`: Accuracy `0.8401`, Precision `0.0000`, Recall `0.0000`,
    F1 `0.0000` (missed all 47 departures).
  * `MLPClassifier (16,)`: Accuracy `0.8469`, Precision `0.5455`, Recall
    `0.2553`, F1 `0.3478` (`TN=237, FP=10, FN=35, TP=12`).

Visualizations are saved in `output/`:
* `output/attrition_class_counts.png`
* `output/nn_confusion_matrix.png`

## How to Run

```bash
cd code/notebooks
jupyter notebook
```

Open and run `hr_attrition_nn.ipynb`.

## Key Takeaways

1. Accuracy alone (`0.8401` for predicting everyone stays) hides complete
   failure to detect minority-class departures on imbalanced HR data.
2. Scaling numerical features like `MonthlyIncome` and one-hot encoding
   `Department` inside a `Pipeline` keeps optimization stable and prevents
   data leakage.
3. While `MLPClassifier` improves recall from `0.00` to `0.2553`, missing 35
   of 47 departures at the default `0.5` threshold means threshold tuning and
   additional features are needed before operational use.
