# Temporal Networks: Sequence Forecasting with RNN, LSTM, and GRU

Time-series forecasting pipelines implemented in PyTorch comparing vanilla `RNN`, `LSTM`, and `GRU` architectures against persistence baselines across two forecasting horizons: 1-step-ahead daily NIFTY 50 `Close` forecasting and 3-step-ahead hourly transformer oil temperature (`OT`) forecasting.

## Overview

This project covers two temporal modeling tasks:

1. **NIFTY 50 Daily Forecasting (`assignment1_nifty50_forecasting.ipynb`)**: Uses the previous 20 trading days of NIFTY 50 `Close` values (2015–2023) to predict the next trading day's `Close` level across all 224 trading days of 2024.
2. **Three-Step Hourly Forecasting (`assignment2_three_step_forecasting.ipynb`)**: Uses a 24-hour rolling window of `ETTh1` transformer oil temperature (`OT`, °C) to predict the next 3 consecutive hourly readings (`+1h`, `+2h`, `+3h`) in a single multi-output call.

## Algorithm

* **Assignment 1 (`20 -> 1`)**: `RNN(32) -> Linear(1)`, `LSTM(32) -> Linear(1)`, and `GRU(32) -> Linear(1)` trained for 60 epochs (`batch_size=32`, `Adam`, `lr=1e-3`, `MSELoss`), compared against a previous-day persistence baseline.
* **Assignment 2 (`24 -> 3`)**: `SimpleRNN(32) -> Dense(3)`, `LSTM(32) -> Dense(3)`, and `GRU(32) -> Dense(3)` trained for 30 epochs (`batch_size=64`, `Adam`, `lr=1e-3`, `MSELoss`), compared against a constant 3-step persistence baseline `(y_t, y_t, y_t)`.
* **Leakage-free scaling**: `MinMaxScaler(0, 1)` is fit exclusively on the training partition in both notebooks before building sliding windows.

## Datasets

All supplied CSV datasets are stored under `data/`:

* `NIFTY_50_2015-2023.csv`: 2,016 daily trading records (`2015-11-09` to `2023-12-29`).
* `NIFTY_50_2024.csv`: 224 daily trading records (`2024-01-01` to `2024-11-25`).
* `ETTh1.csv`: 17,420 hourly transformer monitoring records (`2016-07-01 00:00` to `2018-06-26 19:00`), target `OT` in °C, 0 missing values, 1-hour sampling interval.

## Implementation Details

* **Assignment 1 splits**: Earlier 85% of 2015–2023 (`1,714` rows) for training, final 15% (`302` rows) for validation, and all `224` rows of 2024 for testing (prepending the last 20 trading days of 2023 for the initial 2024 forecasts).
* **Assignment 2 splits**: Chronological 70% / 15% / 15% split (`12,194` train, `2,613` val, `2,613` test rows), with all 3 target timestamps kept inside their respective splits (`12,168` train, `2,611` val, `2,611` test windows).
* **Evaluation**: All MAE and RMSE values are inverse-transformed and reported in original units (index points for NIFTY 50; °C for `ETTh1` `OT`).

## Results

### Assignment 1 — NIFTY 50 `Close` (2024 Test Set, Index Points)

| Method | MAE (Index Pts) | RMSE (Index Pts) |
|---|---:|---:|
| Baseline (Prev Day) | 139.35 | 208.12 |
| GRU | 460.72 | 528.09 |
| LSTM | 619.93 | 698.27 |
| RNN | 665.76 | 740.74 |

### Assignment 2 — `ETTh1` Oil Temperature `OT` (3-Step Test Set, °C)

| Method | Step 1 MAE | Step 1 RMSE | Step 2 MAE | Step 2 RMSE | Step 3 MAE | Step 3 RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.4449 | 0.6591 | 0.6493 | 0.9457 | 0.8299 | 1.1814 |
| RNN | 0.4823 | 0.6879 | 0.7194 | 1.0036 | 0.9781 | 1.3026 |
| LSTM | 0.4555 | 0.6697 | **0.6346** | **0.9269** | **0.7928** | **1.1347** |
| GRU | **0.4405** | **0.6536** | 0.6373 | 0.9276 | 0.8036 | 1.1437 |

## How to Run

```bash
cd code/notebooks
jupyter notebook
```

Open and run `assignment1_nifty50_forecasting.ipynb` and `assignment2_three_step_forecasting.ipynb`.

## Key Takeaways

1. On non-stationary daily index prices (NIFTY 50 climbing to new 2024 highs above the 2015–2022 `MinMaxScaler` range), `tanh`-based recurrent models saturate and underpredict relative to a previous-day persistence baseline.
2. On stationary-cycle hourly temperature data (`ETTh1` `OT`), gated recurrent units (`GRU` at Step 1; `LSTM` and `GRU` at Steps 2–3) outperform both vanilla `RNN` and persistence as the forecast horizon lengthens.
3. Multi-step forecast error grows monotonically from `+1h` to `+3h`, with wider lag visible around sharp diurnal temperature peaks.
