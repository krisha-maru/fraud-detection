"""
src/api/server.py

FastAPI REST endpoint for real-time single-transaction fraud scoring.

Usage:
    uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Config & model ────────────────────────────────────────────────────────────

def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)

CFG = load_config()
MODEL_NAME = "xgboost"   # swap to "lightgbm", "random_forest", etc. as needed

model_path = Path(CFG["models"]["saved_dir"]) / f"{MODEL_NAME}.pkl"
if not model_path.exists():
    raise RuntimeError(
        f"Model not found at {model_path}. Run the training pipeline first."
    )
MODEL = joblib.load(model_path)
THRESHOLD = CFG["alerting"]["fraud_threshold"]

FEATURE_ORDER = (
    CFG["features"]["numerical"]
    + CFG["features"]["categorical"]
    + ["log_amount", "hour", "day_of_week", "is_weekend", "month", "composite_risk_score", "is_high_amount"]
)

# ── Request / response schemas ─────────────────────────────────────────────────

class Transaction(BaseModel):
    transaction_id: str
    amount: float = Field(..., gt=0)
    time_since_last_transaction: float = 0.0
    spending_deviation_score: float = 0.0
    velocity_score: float = 0.0
    geo_anomaly_score: float = 0.0
    transaction_type: str = "purchase"
    merchant_category: str = "other"
    location: str = "Unknown"
    device_used: str = "online"
    payment_channel: str = "card"
    hour: int = 12
    day_of_week: int = 1
    is_weekend: int = 0
    month: int = 1
    log_amount: float = 0.0
    composite_risk_score: float = 0.0
    is_high_amount: int = 0


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool
    model_used: str


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Financial Fraud Detection API",
    description="Real-time fraud scoring endpoint powered by an XGBoost classifier.",
    version="1.0.0",
)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/predict", response_model=PredictionResponse)
def predict(txn: Transaction):
    try:
        features = np.array(
            [getattr(txn, f, 0) for f in FEATURE_ORDER]
        ).reshape(1, -1)

        fraud_prob = float(MODEL.predict_proba(features)[0][1])
        is_fraud = fraud_prob >= THRESHOLD

        logger.info(
            f"txn={txn.transaction_id} prob={fraud_prob:.3f} fraud={is_fraud}"
        )

        return PredictionResponse(
            transaction_id=txn.transaction_id,
            fraud_probability=round(fraud_prob, 4),
            is_fraud=is_fraud,
            model_used=MODEL_NAME,
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(transactions: list[Transaction]):
    return [predict(txn) for txn in transactions]
