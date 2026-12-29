# Demand Forecasting Methodology & Evaluation (Phase 4)

> **Synthetic Data Disclaimer:** All models in this document were trained and evaluated on 100% synthetic pharmacy simulation data (`seed=42`, 50 medicines, 730 days, PostgreSQL `demand_history`). They do **not** represent real hospital demand and are **not** clinically validated.

## 1. Objective

Predict daily **requested demand** (`requested_quantity`) per medicine over **7-day**, **14-day**, and **30-day** horizons using strictly historical demand observations available on or before the forecast origin date.

Why `requested_quantity` instead of `dispensed_quantity`?
- `dispensed_quantity` is censored during stockout periods. Forecasting censored quantities systematically underestimates true patient demand.
- Actual stockout events (`stockout_events`), `unmet_demand`, and `is_surge_day` are **strictly excluded** from demand forecasting features.

## 2. Data Extraction & Preprocessing

Source module: [demand_preprocessing.py](file:///c:/Users/harin/OneDrive/Desktop/MedPredict%20AI/MedPredict-AI/ml/preprocessing/demand_preprocessing.py)

1. Read-only SQLAlchemy extraction from PostgreSQL `demand_history` joined with `medicines` metadata.
2. Validates required columns, non-null and non-negative demand values, and uniqueness of `(medicine_id, record_date)`.
3. Sorts each medicine's time series strictly chronologically.
4. Reindexes onto a contiguous daily calendar per medicine (`missing_dates_filled = 0` on the complete 730-day dataset) while preserving legitimate zero-demand days (`348` observed zero-demand medicine-days).

## 3. Feature Engineering (Zero Future Leakage)

Source module: [demand_features.py](file:///c:/Users/harin/OneDrive/Desktop/MedPredict%20AI/MedPredict-AI/ml/features/demand_features.py)

Every lag, rolling statistic, growth rate, and trend feature at target date `t` uses only demand observations from dates **strictly prior to `t`** (`shift(1)` or greater):

| Feature Group | Features |
|---|---|
| Lagged demand | `lag_1`, `lag_7`, `lag_14`, `lag_30` |
| Rolling means (on `shift(1)`) | `rolling_mean_7`, `rolling_mean_14`, `rolling_mean_30` |
| Rolling std (on `shift(1)`, `ddof=1`) | `rolling_std_7`, `rolling_std_14`, `rolling_std_30` |
| Calendar (known in advance) | `day_of_week` (0–6), `month` (1–12), `week_of_year` (1–53) |
| Momentum & trend (past-only) | `demand_growth_rate = (rm7 - rm30) / (rm30 + 1)`, `recent_demand_trend = (rm7 - rm14) / (rm14 + 1)` |
| Medicine identity | `medicine_code` (deterministic integer mapping fitted on training IDs only) |

Initial 30 warm-up days per medicine (`1,500` rows total) are dropped where `lag_30` is unavailable.

## 4. Models & Chronological Split

Source modules: [demand_models.py](file:///c:/Users/harin/OneDrive/Desktop/MedPredict%20AI/MedPredict-AI/ml/training/demand_models.py), [train_demand_forecasting.py](file:///c:/Users/harin/OneDrive/Desktop/MedPredict%20AI/MedPredict-AI/ml/training/train_demand_forecasting.py)

- **Moving Average Baselines**: trailing `MA(7)`, `MA(14)` (primary transparent baseline), and `MA(30)` held flat across the forecast horizon, clipped `>= 0`.
- **LightGBM Regressor** (`v1.0.0`): global pooled gradient-boosted trees across all 50 medicines (`objective=regression`, `metric=rmse`, `learning_rate=0.03`, `num_leaves=31`, `min_child_samples=30`, `reg_alpha=0.5`, `reg_lambda=1.0`, `random_state=42`). Multi-step forecasts (`7`, `14`, `30` days) use strictly causal recursive daily rollout.

Chronological split (never randomly shuffled):
- **Train period**: `2024-01-01` to `2025-08-06` (`27,700` feature rows).
- **Internal validation (early stopping only)**: `2025-05-15` to `2025-08-06` (`4,200` rows; 1-step RMSE = `9.1055`, MAE = `5.9236`, WAPE = `14.83%`).
- **Held-out Test period**: `2025-08-07` to `2025-12-30` (`7,300` feature rows, `146` calendar days).

Final model refits on 100% of training data (`< 2025-08-07`) using the early-stopped iteration count without ever touching the test set.

## 5. Actual Test-Set Evaluation & Baseline Comparison

Evaluation uses strictly causal rolling origins spaced every `7` days inside the held-out test window (`t` uses only actual demand `<= t`, predicting `t+1 .. t+H`).

### 1-Step-Ahead Test Evaluation (`7,300` observations)
| Model | MAE | RMSE | WAPE (%) | Bias |
|---|---:|---:|---:|---:|
| Moving Average (14d) | 7.0748 | 11.2979 | 18.28% | -0.1104 |
| **LightGBM Regressor** | **5.7236** | **8.9893** | **14.79%** | **-0.0293** |

### Multi-Step Horizon Evaluation (Rolling Origins)
| Horizon | Windows (Obs) | Model | MAE | RMSE | WAPE (%) | Bias |
|---|---:|---|---:|---:|---:|---:|
| **7-day** | 20 origins (7,000) | MA(7) | 7.2175 | 11.6845 | 18.71% | -0.1003 |
| **7-day** | 20 origins (7,000) | MA(14) Baseline | 7.1734 | 11.4597 | 18.59% | -0.0883 |
| **7-day** | 20 origins (7,000) | MA(30) | 7.0808 | 11.2570 | 18.35% | +0.1259 |
| **7-day** | 20 origins (7,000) | **LightGBM** | **5.9153** | **9.7341** | **15.33%** | **-0.3904** |
| **14-day** | 19 origins (13,300) | MA(7) | 7.4078 | 12.0468 | 19.21% | -0.1320 |
| **14-day** | 19 origins (13,300) | MA(14) Baseline | 7.2891 | 11.6694 | 18.91% | -0.0887 |
| **14-day** | 19 origins (13,300) | MA(30) | 7.1854 | 11.4288 | 18.64% | +0.1361 |
| **14-day** | 19 origins (13,300) | **LightGBM** | **6.0302** | **10.0241** | **15.64%** | **-0.4647** |
| **30-day** | 17 origins (25,500) | MA(7) | 7.5473 | 12.3841 | 19.51% | -0.2816 |
| **30-day** | 17 origins (25,500) | MA(14) Baseline | 7.3984 | 11.9557 | 19.12% | -0.2412 |
| **30-day** | 17 origins (25,500) | MA(30) | 7.3661 | 11.7497 | 19.04% | -0.0312 |
| **30-day** | 17 origins (25,500) | **LightGBM** | **6.2942** | **10.4694** | **16.27%** | **-0.4976** |

Per-medicine WAPE wins for LightGBM vs `MA(14)` baseline:
- **7-day**: `49 / 50` medicines (`median ΔWAPE = -2.85 pp`)
- **14-day**: `48 / 50` medicines (`median ΔWAPE = -3.03 pp`)
- **30-day**: `46 / 50` medicines (`median ΔWAPE = -2.35 pp`)

Top gain-based features in LightGBM:
`rolling_mean_30` (40.35%), `rolling_mean_7` (34.69%), `rolling_mean_14` (13.47%), `lag_1` (4.99%), `day_of_week` (2.51%), `medicine_code` (1.15%), `lag_14` (1.00%).

## 6. Saved Artifacts (`ml/artifacts/`)

- `demand_forecaster_lgbm_v1.0.0.joblib`
- `demand_baseline_ma14_v1.0.0.joblib`
- `demand_forecast_metrics_v1.0.0.json`
- `demand_forecast_comparison_v1.0.0.png`
- `latest_demand_model.json` (version pointer manifest loaded by `backend/app/ml/demand_service.py`)

## 7. Known Limitations

1. **Slight negative bias on multi-step rollouts**: LightGBM under-predicts by `-0.39` to `-0.50` units/day on 7–30 day recursive forecasts (vs `-0.03` for `MA(30)` at 30 days) because recursive rollouts dampen stochastic multi-day demand surges and late-year winter ramp peaks.
2. **Error accumulation**: Recursive 30-day forecasts feed predicted values back into lag/rolling features, increasing WAPE from `14.79%` (1-step) to `16.27%` (30-day).
3. **Unforeseen exogenous shocks**: Sudden outbreaks, policy changes, or prescribing shifts cannot be predicted from historical demand alone.
4. **Synthetic scope**: Results reflect a single simulated pharmacy (`PHARM-001`) with synthetic seasonality and surge dynamics; real-world performance requires retraining and recalibration on actual historical hospital/pharmacy data.
5. **Point forecasts only**: Phase 4 produces expected daily demand estimates without prediction intervals (uncertainty bounds can be incorporated in future work alongside safety stock buffers in Phase 7).
