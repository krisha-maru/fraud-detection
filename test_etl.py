"""
tests/test_etl.py

Unit tests for the ETL preprocessing pipeline.
"""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.etl import handle_missing, engineer_features, encode_categoricals


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3"],
        "timestamp": pd.to_datetime(["2023-01-15 08:00", "2023-06-20 22:30", "2023-12-25 14:00"]),
        "amount": [100.0, 5000.0, 250.0],
        "transaction_type": ["purchase", "withdrawal", "purchase"],
        "merchant_category": ["grocery", "online", "travel"],
        "location": ["New York", "London", "Sydney"],
        "device_used": ["mobile", "atm", "pos"],
        "payment_channel": ["card", "ACH", "wire_transfer"],
        "time_since_last_transaction": [1.5, None, 0.3],
        "spending_deviation_score": [0.2, 3.5, -0.1],
        "velocity_score": [2.0, 8.0, 1.0],
        "geo_anomaly_score": [0.1, 0.9, 0.05],
        "is_fraud": [0, 1, 0],
        "fraud_type": [None, "card_fraud", None],
    })


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_handle_missing_drops_fraud_type(sample_df):
    result = handle_missing(sample_df.copy())
    assert "fraud_type" not in result.columns


def test_handle_missing_fills_time_since_last(sample_df):
    result = handle_missing(sample_df.copy())
    assert result["time_since_last_transaction"].isnull().sum() == 0


def test_engineer_features_temporal(sample_df):
    result = engineer_features(sample_df.copy())
    assert "hour" in result.columns
    assert "day_of_week" in result.columns
    assert "is_weekend" in result.columns
    assert "month" in result.columns
    # Christmas (2023-12-25) is a Monday → not weekend
    assert result.loc[result["transaction_id"] == "T3", "is_weekend"].values[0] == 0


def test_engineer_features_high_amount(sample_df):
    result = engineer_features(sample_df.copy())
    assert "is_high_amount" in result.columns
    # 5000 should be flagged as high amount
    assert result.loc[result["transaction_id"] == "T2", "is_high_amount"].values[0] == 1


def test_engineer_features_composite_score(sample_df):
    result = engineer_features(sample_df.copy())
    assert "composite_risk_score" in result.columns
    assert result["composite_risk_score"].isnull().sum() == 0


def test_encode_categoricals(sample_df):
    cat_cols = ["transaction_type", "merchant_category", "location"]
    result, encoders = encode_categoricals(sample_df.copy(), cat_cols)
    for col in cat_cols:
        assert result[col].dtype in [np.int64, np.int32, object]
    assert set(encoders.keys()) == set(cat_cols)


def test_log_amount_non_negative(sample_df):
    result = engineer_features(sample_df.copy())
    assert (result["log_amount"] >= 0).all()
