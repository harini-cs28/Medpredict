# MedPredict AI

**Intelligent Early Medicine Shortage Prediction and Risk Intelligence System**

> **Academic / Synthetic Data Disclaimer:** All datasets generated in this project are **100% synthetic** simulations created with a fixed random seed for academic AI/ML research. They do **not** represent real hospital, clinic, supplier, or pharmacy observations, and predictions are **not** clinically validated.

## Project Architecture

```text
MedPredict-AI/
├── frontend/          # React + TypeScript + Vite + Tailwind CSS + Recharts (Phase 9)
├── backend/           # FastAPI + SQLAlchemy + PostgreSQL (Psycopg 3) + Alembic
│   ├── app/
│   │   ├── api/       # REST API routers
│   │   ├── core/      # Settings, config, logging
│   │   ├── database/  # Engine, session, SQLAlchemy models, migrations
│   │   ├── schemas/   # Pydantic request/response schemas
│   │   ├── services/  # Business logic, risk engine, recommendations
│   │   └── ml/        # Model artifact loading & inference services
│   ├── tests/         # Pytest test suite
│   ├── requirements.txt
│   └── .env.example
├── ml/                # Isolated ML engine (separate from API services)
│   ├── data/
│   │   ├── raw/
│   │   ├── processed/
│   │   └── generated/ # Reproducible synthetic CSV datasets
│   ├── generators/    # Synthetic pharmacy simulator
│   ├── preprocessing/ # Validation & cleaning pipelines
│   ├── features/      # Leak-free feature engineering
│   ├── training/      # Demand forecasting & shortage classifier training
│   ├── evaluation/    # Metrics, calibration, SHAP analysis
│   ├── artifacts/     # Versioned Joblib model artifacts
│   └── notebooks/
└── docs/              # Architecture, schema, dataset, ML & evaluation docs
```

## Development Phases

- [x] Phase 1: Project structure and environment setup
- [x] Phase 2: Synthetic data generation and validation
- [x] Phase 3: PostgreSQL schema and database integration
- [x] Phase 4: Demand forecasting model
- [ ] Phase 5: Shortage classification model
- [ ] Phase 6: Model evaluation and SHAP explanations
- [ ] Phase 7: Risk intelligence and recommendation engine
- [ ] Phase 8: FastAPI integration
- [ ] Phase 9: React frontend
- [ ] Phase 10: Complete testing and documentation

## Quick Start (Current Phase)

```powershell
# From MedPredict-AI/
python -m ml.generators.generate_synthetic_data --seed 42
python -m ml.preprocessing.validate_data
pytest backend/tests/test_synthetic_data.py -v
```
