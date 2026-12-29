"""Pydantic request and response schemas for Phase 7 Risk Intelligence, Recommendations, Stockout Estimates, and Scenarios."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

RiskCategory = Literal["Critical", "High", "Moderate", "Low"]


class ShapFactorItem(BaseModel):
    feature: str
    label: str
    feature_value: float
    shap_value: float
    abs_shap_value: float
    direction: Literal["increases_risk", "reduces_risk", "neutral"]
    reason: str


class ShapExplanationSummary(BaseModel):
    available: bool
    status: str
    model_name: str | None = None
    model_version: str | None = None
    explainer_type: str | None = None
    horizon_days: int | None = None
    base_value_log_odds: float | None = None
    predicted_log_odds: float | None = None
    additivity_error: float | None = None
    positive_risk_drivers: list[ShapFactorItem] = Field(default_factory=list)
    negative_risk_mitigators: list[ShapFactorItem] = Field(default_factory=list)
    human_readable_reasons: list[str] = Field(default_factory=list)


class OpenPurchaseOrderInfo(BaseModel):
    po_id: str
    order_date: str
    expected_delivery_date: str
    ordered_quantity: int
    is_overdue: bool


class StockoutProjectionDay(BaseModel):
    date: str
    day_ahead: int
    starting_stock: float
    incoming_expected: float
    projected_demand: float
    ending_stock: float
    unmet_demand: float


class StockoutEstimateResponse(BaseModel):
    medicine_id: str
    medicine_name: str
    as_of_date: str
    horizon_days: int
    current_available_stock: int
    pending_po_quantity: int
    expected_supplier_lead_time_days: float
    supplier_avg_delay_days: float
    estimated_stockout_date: str | None
    days_until_estimated_stockout: int | None
    delay_adjusted_stockout_date: str | None
    days_until_delay_adjusted_stockout: int | None
    first_unmet_demand_units: float | None
    is_estimated: bool = True
    is_guaranteed: bool = False
    estimation_note: str
    open_purchase_orders: list[OpenPurchaseOrderInfo] = Field(default_factory=list)
    daily_projection: list[StockoutProjectionDay] = Field(default_factory=list)
    is_synthetic: bool = True


class HorizonProbabilities(BaseModel):
    horizon_7d: float | None
    horizon_14d: float | None
    horizon_30d: float | None


class HorizonForecastTotals(BaseModel):
    horizon_7d: float | None
    horizon_14d: float | None
    horizon_30d: float | None


class RiskAssessmentResponse(BaseModel):
    medicine_id: str
    medicine_name: str
    category: str
    is_critical: bool
    assessment_date: str
    assessment_timestamp_utc: str
    current_available_stock: int
    avg_daily_demand_14d: float
    demand_volatility: float
    forecasted_demand: HorizonForecastTotals
    shortage_probabilities: HorizonProbabilities
    stock_coverage_days: float
    expected_supplier_lead_time_days: float | None
    supplier_missing: bool
    supplier_delivery_reliability: float | None
    supplier_delay_rate: float | None
    pending_po_quantity: int
    historical_shortage_freq_90d: float
    estimated_stockout_date: str | None
    days_until_estimated_stockout: int | None
    overall_risk_category: RiskCategory
    risk_classification_reason: str
    main_risk_drivers: list[ShapFactorItem] = Field(default_factory=list)
    main_protective_factors: list[ShapFactorItem] = Field(default_factory=list)
    shap_explanation: ShapExplanationSummary
    model_version: str
    calibration_disclaimer: str
    is_synthetic: bool = True


class RiskListResponse(BaseModel):
    total: int
    as_of_date: str
    counts_by_category: dict[str, int]
    items: list[RiskAssessmentResponse]


class AlternativeSupplierSuggestion(BaseModel):
    supplier_id: str
    supplier_name: str
    expected_lead_time_days: int
    reliability_score: float


class RecommendationResponse(BaseModel):
    medicine_id: str
    medicine_name: str
    as_of_date: str
    overall_risk_category: RiskCategory
    recommended_action: str
    secondary_actions: list[str] = Field(default_factory=list)
    urgency: Literal["Immediate", "High", "Moderate", "Low"]
    reason: str
    suggested_action_date: str | None
    recommended_reorder_date: str | None
    recommended_reorder_quantity: int
    reorder_point: int
    safety_stock: int
    current_available_stock: int
    confirmed_incoming_stock: int
    inventory_position: int
    expected_demand_during_lead_time: float
    forecasted_demand_14d: float
    estimated_stockout_date: str | None
    risk_addressed: str
    alternative_suppliers: list[AlternativeSupplierSuggestion] = Field(default_factory=list)
    is_synthetic: bool = True


class RecommendationListResponse(BaseModel):
    total: int
    as_of_date: str
    items: list[RecommendationResponse]


class ScenarioRequest(BaseModel):
    medicine_id: str = Field(..., min_length=1, max_length=30)
    horizon_days: Literal[7, 14, 30] = 14
    demand_increase_pct: float = Field(default=0.0, ge=-90.0, le=500.0)
    supplier_delay_days: int = Field(default=0, ge=0, le=90)
    inventory_reduction_units: int = Field(default=0, ge=0, le=1_000_000)
    inventory_reduction_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    additional_incoming_units: int = Field(default=0, ge=0, le=1_000_000)
    additional_incoming_arrival_days: int = Field(default=3, ge=1, le=90)

    @model_validator(mode="after")
    def validate_medicine_id(self) -> ScenarioRequest:
        self.medicine_id = self.medicine_id.strip()
        if not self.medicine_id:
            raise ValueError("medicine_id must not be blank.")
        return self


class ScenarioStateSnapshot(BaseModel):
    source_type: Literal["forecast_based_baseline", "user_scenario_assumption"]
    available_stock: int
    incoming_po_quantity: int
    effective_lead_time_days: float
    total_horizon_demand: float
    stock_coverage_days: float
    shortage_probability: float
    risk_category: RiskCategory
    estimated_stockout_date: str | None
    days_until_estimated_stockout: int | None
    recommended_reorder_quantity: int
    recommended_action: str
    daily_projection: list[StockoutProjectionDay] = Field(default_factory=list)


class ScenarioResponse(BaseModel):
    medicine_id: str
    medicine_name: str
    as_of_date: str
    horizon_days: int
    scenario_inputs: ScenarioRequest
    baseline: ScenarioStateSnapshot
    simulated: ScenarioStateSnapshot
    probability_delta: float
    stockout_days_delta: int | None
    additional_reorder_quantity: int
    model_version: str
    simulation_disclaimer: str
    is_synthetic: bool = True
