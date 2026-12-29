# Risk Intelligence & Preventive Recommendation Engine (Phase 7)

> **Synthetic Data Disclaimer:** All risk assessments, estimated stockout dates, procurement recommendations, and scenario simulations operate on 100% synthetic pharmacy simulation data (`seed=42`, 50 medicines, 730 days) and are **not** clinically validated.

## 1. Unified Risk Classification Rules

Source module: [risk_engine.py](file:///c:/Users/harin/OneDrive/Desktop/MedPredict%20AI/MedPredict-AI/backend/app/services/risk_engine.py)

Overall risk is **not** a simple average across 7-, 14-, and 30-day probabilities. Instead, `classify_overall_risk` evaluates urgency, coverage gap (`expected_lead_time_days + safety_buffer_days - stock_coverage_days`), and projected depletion:

- **Critical**:
  - `available_stock <= 0` with `avg_daily_demand > 0`, OR
  - `days_until_estimated_stockout <= 3`, OR
  - `prob_7d >= 0.80`, OR
  - `prob_7d >= 0.60` and `stock_coverage_days < expected_lead_time_days`.
- **High**:
  - `prob_7d >= 0.60`, OR `prob_14d >= 0.70`, OR
  - `prob_30d >= 0.80` with `coverage_gap > 0`, OR
  - `days_until_estimated_stockout <= expected_lead_time_days`.
- **Moderate**:
  - `prob_7d >= 0.30` or `prob_14d >= 0.45` or `prob_30d >= 0.60`, OR
  - `coverage_gap > 0` with `avg_daily_demand > 0`.
- **Low**: all other cases.

## 2. Estimated Stockout Date Methodology

Source module: [stockout_estimator.py](file:///c:/Users/harin/OneDrive/Desktop/MedPredict%20AI/MedPredict-AI/backend/app/services/stockout_estimator.py)

Simulates daily stock day by day over the Phase 4 LightGBM demand forecast (`t+1 .. t+H`) using only open purchase orders known at `as_of_date` (`order_date <= as_of_date` and undelivered at cutoff). Computes both:
1. `estimated_stockout_date`: assumes open POs arrive on `expected_delivery_date` (returns `None` if stock does not deplete within the window).
2. `delay_adjusted_stockout_date`: shifts expected open PO arrivals by `ceil(supplier_avg_delay_days)` so pending deliveries are never treated as guaranteed.

## 3. Preventive Replenishment Formulas

Source module: [recommendation_engine.py](file:///c:/Users/harin/OneDrive/Desktop/MedPredict%20AI/MedPredict-AI/backend/app/services/recommendation_engine.py)

- **Safety Stock**:
  `SS = ceil(z * sqrt(LT * sigma_d^2 + d_bar^2 * sigma_LT^2))`
  where `z = 1.96` (~97.5% one-sided service level) for critical medicines and `z = 1.65` (~95.0%) for standard medicines; `d_bar` is forecasted daily demand; `sigma_d` is 14-day demand std dev; `LT` is expected supplier lead time; `sigma_LT` is historical supplier delay std dev (`1.0` fallback). Zero-demand medicines yield `SS = 0`.
- **Reorder Point (ROP)**:
  `ROP = ceil((d_bar * LT) + SS)`
- **Recommended Reorder Quantity**:
  `Target = ceil(ROP + 14 * d_bar)`
  `Qty = max(min_order_quantity, Target - (available_stock + confirmed_incoming_stock))` when `Target > inventory_position`, else `0`.
- **Recommended Reorder Date**:
  `max(as_of_date, estimated_stockout_date - ceil(LT))` when a stockout is projected, or `as_of_date` when `inventory_position <= ROP`.

## 4. What-If Scenario Simulator

Source module: [scenario_engine.py](file:///c:/Users/harin/OneDrive/Desktop/MedPredict%20AI/MedPredict-AI/backend/app/services/scenario_engine.py)

Applies user-specified shocks (`demand_increase_pct`, `supplier_delay_days`, `inventory_reduction_units`, `inventory_reduction_pct`, `additional_incoming_units`) purely to **in-memory copies** of the current snapshot and re-scores the persisted Phase 5 LightGBM classifier without retraining or modifying PostgreSQL.

## 5. FastAPI Endpoints (Phase 7)

- `GET /api/risk` — Batch risk assessment across all 50 medicines.
- `GET /api/risk/{medicine_id}` — Unified risk + Phase 6 SHAP TreeExplainer drivers/mitigators.
- `GET /api/recommendations` — Batch preventive procurement recommendations.
- `GET /api/recommendations/{medicine_id}` — Single-medicine replenishment plan & alternative suppliers.
- `GET /api/stockout-estimates/{medicine_id}` — Day-by-day trajectory + nominal & delay-adjusted stockout dates.
- `POST /api/scenarios` — Side-by-side baseline vs what-if scenario comparison.

## 6. Known Limitations

- Lead-time uncertainty (`sigma_LT`) relies on historical supplier delays in synthetic PO data; unseen disruptions (e.g., recalls) are not modeled.
- Replenishment target uses a 14-day review cycle and does not model multi-echelon warehouse constraints or shelf-life expiration caps.
- Alternative supplier suggestions are ranked purely by catalog reliability and lead time and assume commercial contract eligibility.
