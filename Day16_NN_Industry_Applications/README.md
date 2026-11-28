# Neural Networks Across Industry Applications

Feedforward neural network (`MLPClassifier` and `MLPRegressor`) models applied
across 11 industry tabular datasets (6 binary classification, 2 multiclass
classification, and 3 continuous regression problems) using scikit-learn.

## Overview

This project evaluates multi-layer perceptrons (`hidden_layer_sizes=(64, 32)`)
with early stopping across diverse operational domains:

* **Binary classification:** Manufacturing Quality Inspection (`P1`), Banking
  Loan Default (`P2`), AdTech Purchase Propensity (`P3`), Telecom Churn (`P4`),
  IT Infrastructure System Failure (`PS6`), and HR Employee Attrition (`P8`).
* **Multiclass classification:** Cybersecurity Network Intrusion (`P5`: Normal,
  Malware, Data Exfiltration, Brute Force) and Healthcare Disease Risk (`P7`:
  Low, Medium, High).
* **Regression:** Civil Concrete Compressive Strength (`P9`), Energy Building
  Electricity Consumption (`P10`), and EdTech Final Course Score (`P11`).

Note: The Automotive / ADAS problem (`P12`) has no dataset supplied in the
data archive (`[NOT PROVIDED IN SOURCE]`).

## Algorithm

* **Preprocessing (`ColumnTransformer`)**: median imputation + `StandardScaler`
  for numerical features, and most-frequent imputation + `OneHotEncoder(
  handle_unknown="ignore")` for categorical features, fitted on training data
  only.
* **Classification**: `MLPClassifier(hidden_layer_sizes=(64, 32),
  early_stopping=True, validation_fraction=0.1, max_iter=150, random_state=42)`.
* **Regression**: `MLPRegressor(hidden_layer_sizes=(64, 32),
  early_stopping=True, validation_fraction=0.1, max_iter=150, random_state=42)`.
* **Driver analysis**: `permutation_importance` on held-out test records to
  rank the top contributing features per domain.

## Datasets

Eleven Excel workbooks (`50,000` rows each) in `data/`:

* `P1_Manufacturing_Quality_Inspection_Dataset.xlsx` (`Quality_Status`)
* `P2_Loan_Default_Risk_Dataset.xlsx` (`Loan_Default`)
* `P3_Ecommerce_Purchase_Prediction_Dataset.xlsx` (`Purchase`)
* `P4_Telecom_Customer_Churn_Dataset.xlsx` (`Churn`)
* `P5_Network_Intrusion_Dataset.xlsx` (`Attack_Type`)
* `PS6_IT_Infrastructure_System_Failure_Dataset.xlsx` (`System_Failure`)
* `P7_Healthcare_Disease_Risk_Dataset.xlsx` (`Disease_Risk`)
* `P8_HR_Employee_Attrition_Dataset.xlsx` (`Employee_Attrition`)
* `P9_Concrete_Compressive_Strength_Dataset.xlsx` (`Compressive_Strength`)
* `P10_Building_Energy_Consumption_Dataset.xlsx` (`Electricity_Consumption`)
* `P11_EdTech_Student_Performance_Dataset.xlsx` (`Final_Course_Score`)

## Implementation Details

* **Identifier & leakage removal**: unique row/entity IDs (`Batch_ID`,
  `Customer_ID`, `Session_ID`, `User_ID`, `Connection_ID`, `Server_ID`,
  `Patient_ID`, `Employee_ID`, `Record_ID`, `Student_ID`) are excluded. In
  `P1`, post-inspection `Defect_Type` is also excluded to prevent target
  leakage.
* **Literal `'None'` handling**: `'None'` values in `Alcohol_Consumption`
  (`P7`) and `Business_Travel` (`P8`) parsed as missing by Excel readers are
  restored to `'None'` before encoding.
* **Leakage-free splits**: 80/20 splits (`stratify=y` for classification,
  `random_state=42`), with all scalers and encoders inside a `Pipeline`.

## Results

### Classification (`P1`–`P8`)

| Domain | Target | Accuracy | F1 | ROC-AUC | Top Drivers |
|---|---|---:|---:|---:|---|
| P1 Manufacturing | `Quality_Status` | 0.6482 | 0.7020 | 0.6932 | `Spindle_Speed`, `Vibration_Level`, `Dimensional_Error` |
| P2 Banking | `Loan_Default` | 0.8079 | 0.8534 | 0.8814 | `Debt_to_Income`, `Loan_Amount`, `Credit_Utilization` |
| P3 AdTech | `Purchase` | 0.7146 | 0.6978 | 0.7847 | `Days_Since_Last_Purchase`, `Bounce_Rate`, `Cart_Items` |
| P4 Telecom | `Churn` | 0.6924 | 0.6134 | 0.7521 | `Contract_Type`, `Competitor_Offer_Viewed`, `Tenure_Months` |
| P5 Cybersecurity | `Attack_Type` | 0.9683 | 0.7150 (macro) | 0.9572 | `Malware_Signature`, `Failed_Login_Attempts`, `Firewall_Alerts` |
| PS6 IT Infra | `System_Failure` | 0.9507 | 0.9747 | 0.8286 | `Power_Consumption`, `CPU_Temperature`, `Error_Rate` |
| P7 Healthcare | `Disease_Risk` | 0.7673 | 0.5944 (macro) | 0.8605 | `Family_History`, `Smoking_Status`, `Physical_Activity` |
| P8 HR | `Employee_Attrition` | 0.9991 | 0.0000 | 0.5267 | Extreme imbalance (0.09% positives) |

### Regression (`P9`–`P11`)

| Domain | Target | RMSE | MAE | R2 | Top Drivers |
|---|---|---:|---:|---:|---|
| P9 Civil | `Compressive_Strength` | 2.204 | 1.739 | 0.9670 | `Ultrasonic_Pulse_Velocity`, `Rebound_Number`, `Water_Cement_Ratio` |
| P10 Energy | `Electricity_Consumption` | 30.648 | 24.475 | 0.9815 | `HVAC_Load`, `Equipment_Load`, `Floor_Area` |
| P11 EdTech | `Final_Course_Score` | 1.700 | 0.763 | 0.6527 | `Final_Exam_Score`, `Previous_GPA`, `Days_Inactive` |

## How to Run

```bash
cd code/notebooks
jupyter notebook
```

Open and run `nn_industry_applications.ipynb`.

## Key Takeaways

1. Removing post-outcome leakage (`Defect_Type` in `P1`) and entity IDs is
   essential before evaluating neural network generalization.
2. Standardization and one-hot encoding inside a `Pipeline` keep multi-layer
   MLP convergence fast across 50,000-row mixed-type datasets.
3. On extreme imbalance (`P8` with 0.09% attrition, `P5` with 10 `Brute Force`
   rows), accuracy (`0.9991`) masks zero minority recall, requiring class
   reweighting or threshold adjustment before operational use.
