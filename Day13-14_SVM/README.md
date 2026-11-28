# Support Vector Machines (SVM & SVR)

Implementations and experiments covering linear SVM from scratch, kernel
methods, cost-sensitive classification, probability calibration, one-class
anomaly detection, Support Vector Regression (SVR), deployment cost trade-offs,
and applications across 12 industry datasets.

## Overview

This project explores how Support Vector Machines behave across theory,
synthetic benchmarks, and real tabular domains:

* **From-scratch linear SVM**: primal hinge-loss objective optimized with
  batch subgradient descent in NumPy, compared against `SVC(kernel="linear")`.
* **Hyperparameters and kernels**: margin/slack trade-off (`C`), RBF locality
  (`gamma`), kernel geometry (blobs, XOR, circles), scaling sensitivity, and
  support-vector influence.
* **Operational ML**: class weighting for rare defects, threshold tuning under
  inspection budgets, Platt probability calibration, one-class SVM novelty vs
  fault detection, `Nystroem` / `RBFSampler` approximations, and batch-aware
  validation under sensor drift.
* **Industry benchmarks**: SVC and SVR comparisons across 12 industry datasets.

## Algorithm

* **Soft-Margin SVM**: minimizes `(1/2)||w||^2 + C * sum(xi_i)` subject to
  `y_i(w^T phi(x_i) + b) >= 1 - xi_i`, `xi_i >= 0`.
* **Kernels**: Linear, degree-2 Polynomial, and Gaussian RBF
  `exp(-gamma ||x - z||^2)` plus kernel approximations (`Nystroem`,
  `RBFSampler`).
* **One-Class SVM**: estimates a high-density support region for normal
  operating data with outlier upper bound `nu`.
* **Epsilon-SVR**: fits a regression function ignoring residuals inside an
  `epsilon`-insensitive tube.

## Datasets

1. **Synthetic experiments** (`svm_python_investigations.ipynb` and
   `svm_manufacturing_project.ipynb`): generated in-code with `np.random.seed(42)`
   using `make_blobs`, `make_classification`, `make_moons`, `make_circles`,
   XOR, Gaussian regimes, and a 50-batch manufacturing sensor dataset.
2. **12 Industry CSV datasets** (`data/`): 10,000 rows each across AdTech,
   Automotive ADAS, BFSI Fraud, Construction (`compressive_strength`),
   Cybersecurity, EdTech, Energy Utilities (`energy_consumption_kwh`),
   Healthcare, HR Analytics, IT Infrastructure, Supply Chain, and Telecom
   Churn.

## Implementation Details

* **Self-contained notebooks**: all algorithms, metrics, and plotting live
  directly inside the notebooks under `code/notebooks/`.
* **Leakage-free preprocessing**: `StandardScaler` and one-hot encoding are
  fit on training partitions only; ID columns (`product_id`) are dropped.
* **Batch-aware validation**: `StratifiedGroupKFold` keeps manufacturing
  batches separated during CV before touching held-out test batches.
* **Imbalanced evaluation**: reports precision, recall, F1, average precision,
  ROC-AUC, confusion matrices, and cost per 1,000 products rather than relying
  on raw accuracy alone.

## Results

* **Scratch vs `SVC`**: batch subgradient descent (`lr=0.1`) converged to
  primal objective `0.022759` vs `0.022733` for `SVC(kernel="linear")` with
  100% test accuracy on blobs.
* **Kernel matching**: degree-2 polynomial and RBF raised noisy XOR test
  accuracy from `0.568` (linear) to `0.880` / `0.872`, and circles from
  `0.544` to `0.976` / `0.984`.
* **Scaling and calibration**: leaving one sensor unscaled (`10,000x`) dropped
  RBF accuracy from `0.967` to `0.560`; Platt scaling reduced log loss from
  `0.2725` to `0.0972` while keeping ROC-AUC (`0.9345`) unchanged.
* **Deployment speed**: `Nystroem (d=50)` matched exact RBF accuracy (`0.9353`
  vs `0.9347`) while cutting batch prediction latency from `25.39 ms` to
  `1.01 ms`.
* **Manufacturing project**: batch-aware CV selected `Poly2 SVM (C=1,
  balanced)`, achieving held-out test recall `0.6812`, F1 `0.4434`, AP `0.5124`,
  `7.15%` inspection rate, and cost `5,980` per 1,000 products.
* **12 Industry CSVs**: degree-2 polynomial or RBF led on 9 of 10 classification
  datasets (F1 `0.870` to `0.993` on non-trivial splits; `supply_chain` only
  contains 2 positives out of 10,000), while Linear SVR achieved `R2 = 0.851`
  on construction and `0.941` on energy consumption.

Visualizations are saved in `output/`.

## How to Run

```bash
cd code/notebooks
jupyter notebook
```

Run:
1. `svm_python_investigations.ipynb`
2. `svm_manufacturing_project.ipynb`
3. `svm_industry_applications.ipynb`

## Key Takeaways

1. Feature scaling is mandatory before training or serving distance-based and
   L2-regularized SVMs.
2. Kernel choice depends on data geometry: linear works cleanly on linearly
   separable and additive relationships, while polynomial/RBF capture
   nonlinear interactions.
3. Accuracy hides failures on rare classes; precision, recall, AP, and
   cost-constrained thresholding align evaluation with operational limits.
4. Random splits leak group structure when observations come from shared
   batches; group-aware CV prevents optimistic estimates.
