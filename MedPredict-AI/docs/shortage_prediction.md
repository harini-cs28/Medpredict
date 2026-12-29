# Early Medicine Shortage Prediction (Phase 5)

> **Synthetic Data Disclaimer:** All models in this document were trained and evaluated on 100% synthetic pharmacy simulation data (`seed=42`, 50 medicines, 730 days). Predicted probabilities are **not** clinically validated and must be interpreted alongside calibration metrics before real-world use.

## 1. Objective

Predict whether each medicine will experience an actual stockout or unmet-demand event **before it occurs**, across three independent future horizons:
- **7-day horizon** (`stockout_7d`)
- **14-day horizon** (`stockout_14d`)
- **30-day horizon** (`stockout_30d`)

## 2. Target Label Definition

Source module: [shortage_features.py](file:///c:/Users/harin/OneDrive/Desktop/MedPredict%20AI/MedPredict-AI/ml/features/shortage_features.py)

For every medicine `m` and end-of-day prediction cutoff date `t`:
- `stockout_Hd(m, t) = 1` if at least one actual stockout or `unmet_demand > 0` event occurs strictly inside the future window **`[t + 1, t + H]`** (day `t` itself is excluded).
- `stockout_Hd(m, t) = 0` if no stockout occurs across the entire observed window `[t + 1, t + H]`.
- If `t + H > max_dataset_date` (incomplete future observation window), the target is set to `NaN` and **excluded** from training, validation, and testing.

Cross-verification confirmed 1-to-1 agreement between `stockout_events` and `demand_history.unmet_demand > 0`.

## 3. Cutoff-Safe Feature Engineering

At cutoff date `t` (end of day `t`), every feature uses **only** information known on or before `t`:

| Group | Features | Anti-Leakage Rule |
|---|---|---|
| Inventory & Coverage | `available_stock`, `stock_coverage_days`, `stock_to_lead_time_ratio`, `inventory_position_coverage_days`, `days_since_last_receipt` | End-of-day snapshot `<= t`; zero-stock/zero-demand capped safely |
| Demand History | `avg_demand_7/14/30`, `demand_growth_rate`, `demand_volatility`, `recent_demand_trend` | Trailing windows `[t-w+1 .. t]` |
| Supplier Reliability | `expected_lead_time_days`, `supplier_missing`, `supplier_delay_rate`, `supplier_delivery_reliability`, `supplier_avg_delay_days` | Strictly POs with `actual_delivery_date <= t`; graceful fallback if supplier missing |
| Replenishment Pipeline | `incoming_po_quantity`, `has_overdue_open_po` | Open POs with `order_date <= t` and undelivered at end of day `t`; uses `ordered_quantity` (never future `received_quantity`) |
| Historical Risk & Context | `historical_shortage_freq_90d`, `is_critical`, `day_of_week`, `month` | Trailing 90-day stockouts `<= t` |
| Phase 4 Demand Forecasts | `forecast_demand_{H}d`, `forecast_coverage_ratio_{H}d` | **Expanding-window** LightGBM forecasters (`warmup=180d`, `block=60d`) trained strictly on demand `< block_cutoff_date` |

## 4. Purged Chronological Split

No random shuffling is ever performed. To prevent label-window overlap between splits, an **`H`-day purge gap** removes training rows whose future `[t+1, t+H]` window touches validation dates, and validation rows whose future window touches test dates:

| Horizon | Train Period (Rows, Pos Rate) | Validation Period (Rows, Pos Rate) | Held-Out Test Period (Rows, Pos Rate) |
|---|---|---|---|
| **7-day** | `2024-06-29` – `2025-04-23` (`14,950`, `17.36%`) | `2025-05-01` – `2025-07-30` (`4,550`, `19.36%`) | `2025-08-07` – `2025-12-23` (`6,950`, `20.56%`) |
| **14-day** | `2024-06-29` – `2025-04-16` (`14,600`, `27.77%`) | `2025-05-01` – `2025-07-23` (`4,200`, `30.17%`) | `2025-08-07` – `2025-12-16` (`6,600`, `31.79%`) |
| **30-day** | `2024-06-29` – `2025-03-31` (`13,800`, `39.54%`) | `2025-05-01` – `2025-07-07` (`3,400`, `41.03%`) | `2025-08-07` – `2025-11-30` (`5,800`, `43.97%`) |

## 5. Models, Imbalance Handling & Threshold Selection

- **Rule-Based Baseline**: alerts when `stock_coverage_days < expected_lead_time_days + 3.0` (safety buffer days from settings).
- **Logistic Regression** (`SimpleImputer` + `StandardScaler` + `LogisticRegression(C=0.5)`): selected between `class_weight=None` vs `"balanced"` using validation PR-AUC.
- **LightGBM Classifier**: selected between `scale_pos_weight=1.0` vs balanced `neg/pos` ratio using validation PR-AUC, with chronological early stopping on the validation split.
- **Decision Thresholds**: tuned strictly on the validation set (`F-beta`, `beta=1.5`, subject to `FPR <= 0.40`) to prioritize recall while controlling false alerts.

## 6. Actual Held-Out Test Evaluation

### 7-Day Horizon (`6,950` test samples, `20.56%` positive)
| Model | Params / Threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rule-Based Baseline | `cov < LT + 3` | 0.4617 | 0.9818 | 0.6280 | 0.7939 | 0.9519 | 0.2963 | 0.1508 | 0.2216 |
| **Logistic Regression** | `cw=None`, `thr=0.26` | 0.7422 | 0.8684 | 0.8004 | **0.8571** | 0.9603 | **0.0781** | 0.0631 | **0.0234** |
| **LightGBM Classifier** | `spw=4.761`, `thr=0.50` | 0.7409 | **0.8985** | **0.8121** | 0.8545 | **0.9639** | 0.0813 | **0.0623** | 0.0402 |

### 14-Day Horizon (`6,600` test samples, `31.79%` positive)
| Model | Params / Threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rule-Based Baseline | `cov < LT + 3` | 0.6112 | 0.8356 | 0.7060 | 0.7624 | 0.8811 | 0.2477 | 0.1476 | — |
| **Logistic Regression** | `cw=None`, `thr=0.31` | **0.7370** | 0.8189 | 0.7758 | **0.8583** | 0.9253 | **0.1362** | 0.1017 | **0.0286** |
| **LightGBM Classifier** | `spw=1.0`, `thr=0.18` | 0.7063 | **0.8908** | **0.7879** | 0.8508 | **0.9338** | 0.1726 | **0.1013** | 0.0413 |

### 30-Day Horizon (`5,800` test samples, `43.97%` positive)
| Model | Params / Threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rule-Based Baseline | `cov < LT + 3` | 0.7258 | 0.7247 | 0.7253 | 0.8190 | 0.8431 | 0.2148 | 0.1627 | — |
| Logistic Regression | `cw=None`, `thr=0.38` | **0.8395** | 0.8267 | 0.8330 | 0.9183 | 0.9340 | **0.1240** | **0.1069** | **0.0505** |
| **LightGBM Classifier** | `spw=1.529`, `thr=0.27` | 0.8206 | **0.8737** | **0.8463** | **0.9209** | **0.9398** | 0.1498 | 0.1076 | 0.0572 |

## 7. Honest Comparison & Key Insights

1. **Both ML classifiers substantially outperform the rule-based baseline** across every horizon:
   - On 7-day prediction, ML cuts the false-positive rate from `29.6%` down to `7.8%–8.1%` while maintaining `86.8%–89.9%` recall (baseline caught `98.2%` only by flagging nearly 1 in 3 safe medicine-days).
   - On 14-day and 30-day prediction, ML improves PR-AUC by `+9.6 pp` and `+10.2 pp` respectively.
2. **LightGBM does NOT win on every metric or horizon**:
   - **By PR-AUC**: **Logistic Regression** slightly edges out LightGBM on both **7-day** (`0.8571` vs `0.8545`) and **14-day** (`0.8583` vs `0.8508`). **LightGBM** wins on **30-day** (`0.9209` vs `0.9183`).
   - **By Recall / F1 / ROC-AUC**: LightGBM achieves higher recall, F1, and ROC-AUC across all 3 horizons.
   - **By Calibration (ECE)**: Unweighted Logistic Regression produces consistently better-calibrated probabilities (`ECE = 0.023–0.051` vs `0.040–0.057`), especially because class-weighted LightGBM (`spw = 4.761` at 7d) overestimates risk in mid-probability bins (`0.4–0.6`).
3. **Top gain features (7-day LightGBM)**: `stock_to_lead_time_ratio` (`58.24%`), `forecast_coverage_ratio_7d` (`20.42%`), `expected_lead_time_days` (`4.45%`), `stock_coverage_days` (`3.37%`), `historical_shortage_freq_90d` (`1.66%`), `demand_volatility` (`1.62%`), `supplier_delivery_reliability` (`1.49%`).

## 8. Saved Artifacts (`ml/artifacts/`)

- `shortage_models_h7_v1.0.0.joblib`, `shortage_models_h14_v1.0.0.joblib`, `shortage_models_h30_v1.0.0.joblib`
- `shortage_prediction_metrics_v1.0.0.json`
- `shortage_comparison_v1.0.0.png`
- `latest_shortage_model.json`

## 9. Known Limitations

- **Synthetic simulation scope**: Single pharmacy (`PHARM-001`) with synthetic supplier disruption waves and stockout dynamics; real-world deployment requires retraining and post-hoc calibration (e.g., isotonic/Platt scaling) on real hospital/pharmacy data.
- **Unseen external disruptions**: Sudden manufacturer recalls, regulatory holds, or regional disasters absent from historical patterns cannot be anticipated.
- **Non-stationary class weights**: Class-weighted probability outputs are shifted relative to true empirical rates and should not be treated as exact real-world odds without inspecting calibration curves (addressed further in Phase 6).
