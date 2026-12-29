"""Static synthetic catalog definitions for 10 suppliers and 50 medicines.

SYNTHETIC DATA DISCLAIMER:
All names, supplier metrics, costs, and demand profiles in this module are
fictional and designed solely for reproducible academic AI/ML simulation.
They do not represent real pharmaceutical products, suppliers, or patients.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SupplierSpec:
    supplier_id: str
    supplier_name: str
    region: str
    expected_lead_time_days: int
    delay_probability: float
    mean_delay_days: float
    max_delay_days: int
    partial_delivery_probability: float
    min_fill_rate: float
    disruption_prob_per_year: float
    contact_email: str
    is_active: bool = True

    @property
    def reliability_score(self) -> float:
        """Composite [0, 100] baseline reliability score derived from parameters."""
        delay_penalty = self.delay_probability * min(self.mean_delay_days * 4.0, 35.0)
        partial_penalty = self.partial_delivery_probability * (1.0 - self.min_fill_rate) * 60.0
        return round(max(15.0, min(99.0, 100.0 - delay_penalty - partial_penalty)), 2)


@dataclass(frozen=True)
class MedicineSpec:
    medicine_id: str
    medicine_name: str
    generic_name: str
    category: str
    dosage_form: str
    unit_of_measure: str
    unit_cost: float
    is_critical: bool
    shelf_life_days: int
    primary_supplier_id: str
    base_daily_demand: float
    demand_pattern: str
    seasonality_amplitude: float
    seasonality_peak_day: int
    weekend_factor: float
    volatility: float
    trend_annual_pct: float
    surge_probability_daily: float
    surge_multiplier_min: float
    surge_multiplier_max: float
    damage_rate: float
    safety_stock_days: float
    reorder_buffer_factor: float
    target_cover_days: float
    min_order_quantity: int


SUPPLIERS: list[SupplierSpec] = [
    SupplierSpec("SUP-001", "ApexCare Pharma Logistics", "Domestic - North", 3, 0.08, 1.5, 4, 0.04, 0.85, 0.4, "orders@apexcare-sim.example"),
    SupplierSpec("SUP-002", "Meridian BioSupply", "Domestic - West", 4, 0.14, 2.2, 6, 0.07, 0.80, 0.6, "supply@meridian-sim.example"),
    SupplierSpec("SUP-003", "Crestline Generics", "Domestic - South", 5, 0.22, 3.5, 9, 0.12, 0.72, 0.9, "dispatch@crestline-sim.example"),
    SupplierSpec("SUP-004", "NovaMed Distribution", "Regional - East", 6, 0.28, 4.2, 11, 0.16, 0.68, 1.1, "ops@novamed-sim.example"),
    SupplierSpec("SUP-005", "Helios Health Wholesale", "Domestic - Central", 4, 0.11, 1.8, 5, 0.05, 0.84, 0.5, "orders@helios-sim.example"),
    SupplierSpec("SUP-006", "PacificRim Therapeutics", "International - APAC", 10, 0.40, 6.0, 15, 0.24, 0.60, 1.6, "intl@pacificrim-sim.example"),
    SupplierSpec("SUP-007", "Vanguard Rx Partners", "Regional - West", 7, 0.34, 5.0, 13, 0.20, 0.65, 1.3, "trade@vanguardrx-sim.example"),
    SupplierSpec("SUP-008", "StrataMed Imports", "International - EU", 12, 0.48, 7.2, 18, 0.28, 0.55, 1.9, "logistics@stratamed-sim.example"),
    SupplierSpec("SUP-009", "Beacon Pharma Group", "Domestic - East", 5, 0.18, 2.8, 8, 0.10, 0.78, 0.7, "fulfillment@beacon-sim.example"),
    SupplierSpec("SUP-010", "Orion Global Meds", "International - Hub", 14, 0.52, 8.0, 20, 0.32, 0.52, 2.1, "desk@orionglobal-sim.example"),
]


# 50 medicines spanning 10 therapeutic categories, 5 demand archetypes, and varied supplier reliability.
# Tuple fields:
# (id, name, generic, category, form, uom, cost, critical, shelf_life, supplier_id,
#  base_demand, pattern, seas_amp, peak_day, wknd_factor, volatility, trend_pct,
#  surge_prob, surge_min, surge_max, damage_rate, safety_days, reorder_buf, target_days, moq)
_RAW_MEDICINES: list[tuple] = [
    # --- Antibiotics (seasonal winter peak + episodic surges) ---
    ("MED-001", "Amoxicillin 500mg", "Amoxicillin", "Antibiotic", "Capsule", "units", 0.42, True, 730, "SUP-003", 65.0, "seasonal_winter", 0.32, 20, 0.85, 0.18, 0.05, 0.012, 1.6, 2.5, 0.0020, 3.0, 0.82, 20.0, 300),
    ("MED-002", "Azithromycin 250mg", "Azithromycin", "Antibiotic", "Tablet", "units", 0.95, True, 730, "SUP-006", 42.0, "seasonal_winter", 0.36, 15, 0.88, 0.22, 0.08, 0.015, 1.7, 2.8, 0.0022, 3.0, 0.75, 22.0, 200),
    ("MED-003", "Ciprofloxacin 500mg", "Ciprofloxacin", "Antibiotic", "Tablet", "units", 0.78, True, 900, "SUP-004", 34.0, "steady", 0.10, 100, 0.86, 0.16, 0.02, 0.008, 1.5, 2.2, 0.0018, 3.5, 0.86, 21.0, 150),
    ("MED-004", "Cephalexin 500mg", "Cephalexin", "Antibiotic", "Capsule", "units", 0.56, False, 730, "SUP-001", 30.0, "seasonal_winter", 0.20, 30, 0.84, 0.15, 0.01, 0.007, 1.4, 2.1, 0.0015, 4.0, 1.05, 22.0, 150),
    ("MED-005", "Doxycycline 100mg", "Doxycycline", "Antibiotic", "Capsule", "units", 0.68, True, 730, "SUP-008", 22.0, "seasonal_summer", 0.28, 195, 0.85, 0.24, 0.10, 0.013, 1.6, 2.6, 0.0025, 2.5, 0.72, 20.0, 120),

    # --- Analgesics / Antipyretics ---
    ("MED-006", "Paracetamol 500mg", "Acetaminophen", "Analgesic", "Tablet", "units", 0.12, True, 1095, "SUP-001", 110.0, "seasonal_winter", 0.22, 25, 0.94, 0.14, 0.04, 0.010, 1.5, 2.2, 0.0012, 4.0, 1.00, 22.0, 500),
    ("MED-007", "Ibuprofen 400mg", "Ibuprofen", "Analgesic", "Tablet", "units", 0.18, False, 1095, "SUP-002", 88.0, "steady", 0.12, 35, 0.92, 0.15, 0.03, 0.008, 1.5, 2.1, 0.0014, 3.5, 0.92, 21.0, 400),
    ("MED-008", "Diclofenac 50mg", "Diclofenac Sodium", "Analgesic", "Tablet", "units", 0.31, False, 900, "SUP-009", 40.0, "steady", 0.08, 180, 0.86, 0.14, 0.00, 0.006, 1.4, 2.0, 0.0015, 4.0, 1.02, 24.0, 200),
    ("MED-009", "Tramadol 50mg", "Tramadol", "Analgesic", "Capsule", "units", 0.85, True, 730, "SUP-007", 24.0, "episodic_high_var", 0.08, 220, 0.82, 0.26, 0.05, 0.012, 1.6, 2.5, 0.0020, 3.0, 0.78, 20.0, 100),
    ("MED-010", "Naproxen 250mg", "Naproxen", "Analgesic", "Tablet", "units", 0.29, False, 900, "SUP-005", 36.0, "steady", 0.07, 150, 0.88, 0.13, 0.02, 0.005, 1.4, 1.9, 0.0012, 4.5, 1.08, 24.0, 200),

    # --- Cardiovascular / Antihypertensives ---
    ("MED-011", "Amlodipine 5mg", "Amlodipine", "Cardiovascular", "Tablet", "units", 0.24, True, 1095, "SUP-001", 72.0, "steady", 0.05, 60, 0.88, 0.10, 0.06, 0.004, 1.3, 1.8, 0.0010, 5.0, 1.08, 26.0, 350),
    ("MED-012", "Lisinopril 10mg", "Lisinopril", "Cardiovascular", "Tablet", "units", 0.28, True, 1095, "SUP-002", 64.0, "steady", 0.06, 40, 0.87, 0.11, 0.05, 0.005, 1.4, 1.9, 0.0012, 4.0, 0.96, 24.0, 300),
    ("MED-013", "Losartan 50mg", "Losartan", "Cardiovascular", "Tablet", "units", 0.36, True, 900, "SUP-004", 58.0, "steady", 0.07, 10, 0.86, 0.13, 0.07, 0.006, 1.4, 2.0, 0.0015, 3.0, 0.80, 20.0, 250),
    ("MED-014", "Atorvastatin 20mg", "Atorvastatin", "Cardiovascular", "Tablet", "units", 0.34, True, 1095, "SUP-005", 82.0, "steady", 0.04, 90, 0.88, 0.10, 0.08, 0.004, 1.3, 1.7, 0.0010, 4.5, 1.06, 25.0, 400),
    ("MED-015", "Clopidogrel 75mg", "Clopidogrel", "Cardiovascular", "Tablet", "units", 0.72, True, 730, "SUP-006", 28.0, "steady", 0.06, 120, 0.84, 0.14, 0.06, 0.007, 1.5, 2.1, 0.0018, 3.0, 0.76, 20.0, 120),
    ("MED-016", "Metoprolol 50mg", "Metoprolol Tartrate", "Cardiovascular", "Tablet", "units", 0.26, True, 900, "SUP-003", 50.0, "steady", 0.06, 30, 0.87, 0.12, 0.03, 0.005, 1.4, 1.9, 0.0013, 3.5, 0.88, 22.0, 250),

    # --- Antidiabetics ---
    ("MED-017", "Metformin 500mg", "Metformin HCl", "Antidiabetic", "Tablet", "units", 0.19, True, 1095, "SUP-001", 95.0, "steady", 0.05, 200, 0.89, 0.10, 0.09, 0.004, 1.3, 1.8, 0.0010, 4.5, 1.04, 24.0, 450),
    ("MED-018", "Glimepiride 2mg", "Glimepiride", "Antidiabetic", "Tablet", "units", 0.44, True, 900, "SUP-009", 38.0, "steady", 0.06, 175, 0.86, 0.12, 0.04, 0.005, 1.4, 1.9, 0.0014, 3.5, 0.90, 22.0, 180),
    ("MED-019", "Insulin Glargine 100U/mL", "Insulin Glargine", "Antidiabetic", "Pen", "pens", 18.50, True, 365, "SUP-008", 18.0, "steady", 0.08, 15, 0.90, 0.16, 0.12, 0.009, 1.5, 2.3, 0.0055, 2.5, 0.72, 18.0, 80),
    ("MED-020", "Sitagliptin 100mg", "Sitagliptin", "Antidiabetic", "Tablet", "units", 2.40, True, 730, "SUP-007", 26.0, "steady", 0.05, 210, 0.87, 0.15, 0.10, 0.007, 1.4, 2.0, 0.0016, 3.0, 0.78, 20.0, 120),
    ("MED-021", "Insulin Aspart 100U/mL", "Insulin Aspart", "Antidiabetic", "Vial", "vials", 16.20, True, 365, "SUP-010", 14.0, "episodic_high_var", 0.10, 20, 0.90, 0.22, 0.08, 0.011, 1.6, 2.5, 0.0065, 2.5, 0.68, 18.0, 60),

    # --- Respiratory (strong winter seasonality) ---
    ("MED-022", "Salbutamol Inhaler 100mcg", "Albuterol", "Respiratory", "Inhaler", "inhalers", 4.80, True, 730, "SUP-006", 32.0, "seasonal_winter", 0.38, 18, 0.92, 0.21, 0.07, 0.014, 1.6, 2.7, 0.0028, 3.0, 0.74, 21.0, 150),
    ("MED-023", "Budesonide Inhaler 200mcg", "Budesonide", "Respiratory", "Inhaler", "inhalers", 11.40, True, 730, "SUP-008", 16.0, "seasonal_winter", 0.30, 25, 0.88, 0.19, 0.06, 0.010, 1.5, 2.3, 0.0025, 3.0, 0.76, 20.0, 80),
    ("MED-024", "Montelukast 10mg", "Montelukast Sodium", "Respiratory", "Tablet", "units", 0.62, False, 900, "SUP-002", 44.0, "seasonal_summer", 0.25, 165, 0.88, 0.16, 0.04, 0.008, 1.4, 2.1, 0.0014, 4.0, 0.96, 23.0, 200),
    ("MED-025", "Fluticasone Nasal Spray", "Fluticasone Propionate", "Respiratory", "Spray", "bottles", 6.20, False, 730, "SUP-003", 20.0, "seasonal_summer", 0.34, 140, 0.90, 0.20, 0.03, 0.009, 1.5, 2.2, 0.0022, 3.5, 0.86, 21.0, 100),
    ("MED-026", "Dextromethorphan Syrup", "Dextromethorphan", "Respiratory", "Syrup", "bottles", 3.10, False, 540, "SUP-004", 27.0, "seasonal_winter", 0.48, 12, 0.95, 0.25, 0.02, 0.016, 1.8, 3.0, 0.0030, 2.5, 0.76, 19.0, 120),

    # --- Gastrointestinal ---
    ("MED-027", "Omeprazole 20mg", "Omeprazole", "Gastrointestinal", "Capsule", "units", 0.33, True, 900, "SUP-005", 76.0, "steady", 0.08, 110, 0.88, 0.12, 0.05, 0.005, 1.4, 1.9, 0.0013, 4.0, 1.02, 24.0, 350),
    ("MED-028", "Pantoprazole 40mg", "Pantoprazole", "Gastrointestinal", "Tablet", "units", 0.48, True, 900, "SUP-009", 48.0, "steady", 0.09, 130, 0.86, 0.14, 0.06, 0.006, 1.4, 2.0, 0.0014, 3.5, 0.88, 22.0, 220),
    ("MED-029", "Ondansetron 4mg", "Ondansetron", "Gastrointestinal", "Tablet", "units", 0.92, True, 730, "SUP-007", 29.0, "episodic_high_var", 0.14, 230, 0.90, 0.26, 0.04, 0.014, 1.7, 2.8, 0.0018, 2.5, 0.74, 19.0, 140),
    ("MED-030", "ORS Electrolyte Sachet", "Oral Rehydration Salts", "Gastrointestinal", "Powder", "sachets", 0.28, True, 730, "SUP-003", 55.0, "seasonal_summer", 0.42, 190, 0.96, 0.24, 0.05, 0.016, 1.8, 3.0, 0.0020, 3.0, 0.78, 20.0, 250),
    ("MED-031", "Loperamide 2mg", "Loperamide", "Gastrointestinal", "Capsule", "units", 0.22, False, 900, "SUP-001", 34.0, "seasonal_summer", 0.26, 200, 0.93, 0.18, 0.01, 0.008, 1.5, 2.2, 0.0015, 4.0, 1.00, 23.0, 160),

    # --- Allergy / Dermatology ---
    ("MED-032", "Cetirizine 10mg", "Cetirizine HCl", "Allergy", "Tablet", "units", 0.16, False, 1095, "SUP-002", 60.0, "seasonal_summer", 0.36, 155, 0.93, 0.17, 0.04, 0.010, 1.5, 2.3, 0.0012, 3.5, 0.92, 22.0, 300),
    ("MED-033", "Loratadine 10mg", "Loratadine", "Allergy", "Tablet", "units", 0.20, False, 1095, "SUP-005", 45.0, "seasonal_summer", 0.32, 160, 0.92, 0.16, 0.02, 0.008, 1.4, 2.1, 0.0012, 4.5, 1.06, 24.0, 220),
    ("MED-034", "Hydrocortisone Cream 1%", "Hydrocortisone", "Dermatology", "Cream", "tubes", 2.15, False, 730, "SUP-009", 21.0, "seasonal_summer", 0.22, 185, 0.90, 0.19, 0.02, 0.007, 1.5, 2.2, 0.0020, 3.5, 0.90, 22.0, 100),
    ("MED-035", "Mupirocin Ointment 2%", "Mupirocin", "Dermatology", "Ointment", "tubes", 5.40, True, 730, "SUP-004", 15.0, "steady", 0.14, 195, 0.88, 0.22, 0.03, 0.009, 1.5, 2.3, 0.0024, 3.0, 0.80, 20.0, 80),
    ("MED-036", "Clotrimazole Cream 1%", "Clotrimazole", "Dermatology", "Cream", "tubes", 1.95, False, 730, "SUP-001", 24.0, "seasonal_summer", 0.24, 205, 0.91, 0.17, 0.00, 0.006, 1.4, 2.0, 0.0018, 4.0, 1.04, 23.0, 120),

    # --- CNS / Neurology ---
    ("MED-037", "Sertraline 50mg", "Sertraline", "CNS", "Tablet", "units", 0.58, True, 900, "SUP-002", 46.0, "steady", 0.06, 330, 0.87, 0.11, 0.09, 0.004, 1.3, 1.8, 0.0012, 4.0, 0.96, 24.0, 220),
    ("MED-038", "Levetiracetam 500mg", "Levetiracetam", "CNS", "Tablet", "units", 1.65, True, 730, "SUP-006", 20.0, "steady", 0.05, 50, 0.86, 0.15, 0.06, 0.006, 1.4, 2.0, 0.0018, 3.0, 0.74, 20.0, 100),
    ("MED-039", "Gabapentin 300mg", "Gabapentin", "CNS", "Capsule", "units", 0.49, False, 900, "SUP-003", 38.0, "steady", 0.06, 80, 0.86, 0.14, 0.07, 0.005, 1.4, 1.9, 0.0014, 3.5, 0.88, 22.0, 180),
    ("MED-040", "Sumatriptan 50mg", "Sumatriptan", "CNS", "Tablet", "units", 3.10, False, 730, "SUP-007", 11.0, "episodic_high_var", 0.12, 170, 0.88, 0.30, 0.04, 0.012, 1.7, 2.6, 0.0020, 3.0, 0.78, 21.0, 60),
    ("MED-041", "Levothyroxine 50mcg", "Levothyroxine", "Endocrine", "Tablet", "units", 0.25, True, 730, "SUP-005", 54.0, "steady", 0.05, 300, 0.88, 0.10, 0.05, 0.004, 1.3, 1.8, 0.0012, 4.5, 1.05, 25.0, 250),

    # --- Critical / Emergency & Antivirals ---
    ("MED-042", "Oseltamivir 75mg", "Oseltamivir", "Antiviral", "Capsule", "units", 4.60, True, 730, "SUP-010", 14.0, "seasonal_winter", 0.55, 22, 0.94, 0.34, 0.06, 0.018, 2.0, 3.4, 0.0025, 2.5, 0.70, 19.0, 70),
    ("MED-043", "Acyclovir 400mg", "Acyclovir", "Antiviral", "Tablet", "units", 0.98, True, 900, "SUP-004", 19.0, "episodic_high_var", 0.15, 180, 0.86, 0.25, 0.03, 0.011, 1.6, 2.5, 0.0016, 3.0, 0.82, 20.0, 100),
    ("MED-044", "Epinephrine Auto-Injector", "Epinephrine", "Emergency", "Injector", "units", 42.00, True, 365, "SUP-010", 5.5, "slow_mover", 0.18, 175, 0.90, 0.40, 0.05, 0.010, 1.8, 3.0, 0.0045, 2.5, 0.68, 20.0, 30),
    ("MED-045", "Naloxone Nasal Spray 4mg", "Naloxone", "Emergency", "Spray", "units", 28.00, True, 540, "SUP-008", 4.0, "slow_mover", 0.10, 250, 0.92, 0.42, 0.14, 0.011, 1.8, 3.0, 0.0035, 2.5, 0.72, 20.0, 20),

    # --- Slow Movers / Specialty (explicitly include natural zero-demand days!) ---
    ("MED-046", "Warfarin 5mg", "Warfarin Sodium", "Cardiovascular", "Tablet", "units", 0.52, True, 730, "SUP-009", 6.5, "slow_mover", 0.05, 90, 0.80, 0.28, -0.04, 0.005, 1.5, 2.2, 0.0015, 4.0, 0.94, 24.0, 40),
    ("MED-047", "Colchicine 0.5mg", "Colchicine", "Specialty", "Tablet", "units", 1.35, False, 730, "SUP-006", 3.2, "slow_mover", 0.12, 340, 0.82, 0.45, 0.02, 0.009, 1.8, 3.0, 0.0018, 3.0, 0.78, 22.0, 30),
    ("MED-048", "Digoxin 0.25mg", "Digoxin", "Cardiovascular", "Tablet", "units", 0.64, True, 900, "SUP-007", 2.8, "slow_mover", 0.04, 45, 0.78, 0.42, -0.06, 0.004, 1.5, 2.2, 0.0015, 3.5, 0.86, 24.0, 30),
    ("MED-049", "Hydroxychloroquine 200mg", "Hydroxychloroquine", "Specialty", "Tablet", "units", 0.90, True, 900, "SUP-003", 5.0, "slow_mover", 0.08, 120, 0.80, 0.35, -0.02, 0.006, 1.6, 2.5, 0.0018, 3.5, 0.90, 23.0, 40),
    ("MED-050", "Methotrexate 2.5mg", "Methotrexate", "Specialty", "Tablet", "units", 1.80, True, 730, "SUP-001", 2.2, "slow_mover", 0.04, 210, 0.75, 0.46, 0.01, 0.004, 1.5, 2.4, 0.0020, 4.5, 1.05, 25.0, 20),
]

MEDICINES: list[MedicineSpec] = [MedicineSpec(*row) for row in _RAW_MEDICINES]
