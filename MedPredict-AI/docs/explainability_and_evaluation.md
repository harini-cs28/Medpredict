# Explainable AI & Model Evaluation (Phase 6)

> **Synthetic Data Disclaimer:** All SHAP explanations, calibration curves, and evaluation metrics in this document are derived from 100% synthetic pharmacy simulation data (`seed=42`, 50 medicines, 730 days). They are not clinically validated.

## 1. SHAP TreeExplainer Integration

Source modules:
- Offline global analysis & calibration charts: [shap_explainer.py](file:///c:/Users/harin/OneDrive/Desktop/MedPredict%20AI/MedPredict-AI/ml/evaluation/shap_explainer.py)
- Real-time backend explanation service: [explain_service.py](file:///c:/Users/harin/OneDrive/Desktop/MedPredict%20AI/MedPredict-AI/backend/app/ml/explain_service.py)

Every explanation uses `shap.TreeExplainer` directly on the persisted LightGBM shortage classifiers (`v1.0.0`) for 7-day, 14-day, and 30-day horizons:
- Computes exact log-odds SHAP contributions for all 24 horizon features.
- Separates **positive risk drivers** (`shap_value > 0`, pushing shortage probability up) from **negative risk mitigators** (`shap_value < 0`, pushing shortage probability down).
- Translates actual top SHAP contributors and current feature values into grounded natural-language reasons (no hardcoded explanations).

## 2. Additivity Verification

Evaluated on `1,500` evenly sampled observations per horizon from the held-out chronological test set (`2025-08-07` onward):

| Horizon | Samples | Base Value (Log-Odds) | Max Additivity Error | Verified |
|---|---:|---:|---:|---|
| **7-day** | 1,500 | `-2.357710` | `0.0` | Passed |
| **14-day** | 1,500 | `-1.894437` | `0.0` | Passed |
| **30-day** | 1,500 | `-0.750599` | `0.0` | Passed |

## 3. Global SHAP Feature Importance

### Top 5 Drivers — 7-Day Shortage Classifier
1. `stock_to_lead_time_ratio` — `mean |SHAP| = 1.35383` (`49.25%` share)
2. `forecast_coverage_ratio_7d` — `mean |SHAP| = 0.56087` (`20.41%` share)
3. `expected_lead_time_days` — `mean |SHAP| = 0.25268` (`9.19%` share)
4. `stock_coverage_days` — `mean |SHAP| = 0.15509` (`5.64%` share)
5. `demand_volatility` — `mean |SHAP| = 0.07965` (`2.90%` share)

### Top 5 Drivers — 30-Day Shortage Classifier
1. `expected_lead_time_days` — `mean |SHAP| = 1.99025` (`51.40%` share)
2. `stock_to_lead_time_ratio` — `mean |SHAP| = 0.56176` (`14.51%` share)
3. `supplier_delivery_reliability` — `mean |SHAP| = 0.21103` (`5.45%` share)
4. `month` — `mean |SHAP| = 0.18260` (`4.72%` share)
5. `historical_shortage_freq_90d` — `mean |SHAP| = 0.13512` (`3.49%` share)

Short-term risk (7d) is dominated by immediate stock-to-lead-time and stock-to-forecasted-demand ratios, whereas 30-day risk shifts toward structural supplier lead time, reliability, seasonality, and historical shortage frequency.

## 4. Probability Calibration Assessment

| Horizon | Model | Brier Score | ECE |
|---|---|---:|---:|
| **7-day** | Logistic Regression | `0.0631` | **`0.0234`** |
| **7-day** | LightGBM Classifier | **`0.0623`** | `0.0402` |
| **14-day** | Logistic Regression | `0.1017` | **`0.0286`** |
| **14-day** | LightGBM Classifier | **`0.1013`** | `0.0413` |
| **30-day** | Logistic Regression | **`0.1069`** | **`0.0505`** |
| **30-day** | LightGBM Classifier | `0.1076` | `0.0572` |

**Interpretation:** Unweighted Logistic Regression has lower ECE across all 3 horizons (`0.023–0.051`), whereas class-weighted LightGBM (`scale_pos_weight = 4.761` at 7d, `1.529` at 30d) intentionally shifts predicted probabilities upward in mid-range bins to prioritize recall. Therefore, raw LightGBM probabilities should be presented as **risk scores** alongside calibration metrics rather than exact real-world odds.

## 5. Saved Artifacts (`ml/artifacts/`)

- `shap_summary_v1.0.0.json`
- `shap_global_importance_v1.0.0.png`
- `shortage_calibration_v1.0.0.png`
- `latest_shap_summary.json`
