"""
src/preprocessing/etl.py

ETL pipeline: load raw CSV → clean → engineer features → store in SQLite.
"""

import sqlite3
import logging
from pathlib import Path

import pandas as pd
import numpy as np
import yaml
from sklearn.preprocessing import LabelEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


# ── 1. Extract ────────────────────────────────────────────────────────────────

def extract(raw_path: str) -> pd.DataFrame:
    """Load raw transaction CSV."""
    logger.info(f"Extracting data from {raw_path}")
    df = pd.read_csv(raw_path, parse_dates=["timestamp"])
    logger.info(f"Loaded {len(df):,} rows, {df.shape[1]} columns")
    return df


# ── 2. Transform ──────────────────────────────────────────────────────────────

def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill or drop missing values."""
    # fraud_type is empty for non-fraud rows — drop it (used only in EDA)
    if "fraud_type" in df.columns:
        df = df.drop(columns=["fraud_type"])

    # time_since_last_transaction: fill with median per account
    col = "time_since_last_transaction"
    if col in df.columns:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

    logger.info(f"Missing values after cleaning:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract temporal and behavioural features."""
    if "timestamp" in df.columns:
        df["hour"] = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
        df["month"] = df["timestamp"].dt.month

    # High-amount flag (above 95th percentile)
    if "amount" in df.columns:
        p95 = df["amount"].quantile(0.95)
        df["is_high_amount"] = (df["amount"] > p95).astype(int)
        df["log_amount"] = np.log1p(df["amount"])

    # Composite risk score
    score_cols = ["spending_deviation_score", "velocity_score", "geo_anomaly_score"]
    available = [c for c in score_cols if c in df.columns]
    if available:
        df["composite_risk_score"] = df[available].mean(axis=1)

    return df


def encode_categoricals(df: pd.DataFrame, cat_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Label-encode categorical columns; return encoders for inference."""
    encoders: dict[str, LabelEncoder] = {}
    for col in cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    return df, encoders


def normalize_numerics(df: pd.DataFrame, num_cols: list[str]) -> tuple[pd.DataFrame, StandardScaler]:
    """Standard-scale numeric features; return scaler for inference."""
    available = [c for c in num_cols if c in df.columns]
    scaler = StandardScaler()
    df[available] = scaler.fit_transform(df[available])
    return df, scaler


def transform(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict, StandardScaler]:
    logger.info("Starting transform step")

    df = handle_missing(df)
    df = engineer_features(df)

    cat_cols = cfg["features"]["categorical"]
    num_cols = cfg["features"]["numerical"] + ["log_amount", "hour", "day_of_week",
                                                "is_weekend", "month", "composite_risk_score"]

    df, encoders = encode_categoricals(df, cat_cols)
    df, scaler = normalize_numerics(df, num_cols)

    # Convert target to int
    df["is_fraud"] = df["is_fraud"].astype(int)

    # Drop columns not needed for modelling
    drop_cols = [c for c in cfg["features"]["drop_cols"] if c in df.columns]
    df = df.drop(columns=drop_cols, errors="ignore")

    logger.info(f"Transform complete. Shape: {df.shape}")
    return df, encoders, scaler


# ── 3. Load ───────────────────────────────────────────────────────────────────

def load_to_sqlite(df: pd.DataFrame, db_path: str, table: str = "transactions") -> None:
    """Persist cleaned DataFrame to SQLite."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    df.to_sql(table, conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()
    logger.info(f"Saved {len(df):,} rows to {db_path} → table '{table}'")


def save_processed_csv(df: pd.DataFrame, out_path: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info(f"Saved processed CSV to {out_path}")


# ── Pipeline entry point ──────────────────────────────────────────────────────

def run_etl(config_path: str = "configs/config.yaml") -> tuple[pd.DataFrame, dict, StandardScaler]:
    cfg = load_config(config_path)

    raw_df = extract(cfg["data"]["raw_path"])
    clean_df, encoders, scaler = transform(raw_df, cfg)

    save_processed_csv(clean_df, cfg["data"]["processed_path"])
    load_to_sqlite(clean_df, cfg["database"]["path"], cfg["database"]["table"])

    logger.info("ETL pipeline complete.")
    return clean_df, encoders, scaler


if __name__ == "__main__":
    run_etl()
