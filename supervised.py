"""
src/models/supervised.py

Train and evaluate supervised fraud-detection classifiers:
  - Logistic Regression
  - Random Forest
  - XGBoost
  - LightGBM
"""

import logging
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
import xgboost as xgb
import lightgbm as lgb

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_data(cfg: dict) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(cfg["data"]["processed_path"])
    target = cfg["features"]["target"]
    X = df.drop(columns=[target])
    y = df[target]
    logger.info(f"Dataset loaded — {len(df):,} rows | fraud rate: {y.mean():.3%}")
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series, cfg: dict):
    return train_test_split(
        X, y,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["data"]["random_state"],
        stratify=y,
    )


def evaluate(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = model.predict(X_test)
    y_prob = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else model.decision_function(X_test)
    )
    roc = roc_auc_score(y_test, y_prob)
    pr = average_precision_score(y_test, y_prob)
    logger.info(f"\n{'='*50}\n{name}\n{classification_report(y_test, y_pred)}")
    logger.info(f"ROC-AUC: {roc:.4f}  |  PR-AUC: {pr:.4f}")
    return {"name": name, "roc_auc": roc, "pr_auc": pr, "confusion_matrix": confusion_matrix(y_test, y_pred)}


def save_model(model, name: str, save_dir: str) -> None:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    path = Path(save_dir) / f"{name}.pkl"
    joblib.dump(model, path)
    logger.info(f"Saved {name} → {path}")


# ── Individual trainers ───────────────────────────────────────────────────────

def train_logistic_regression(X_train, y_train, cfg):
    params = cfg["models"]["logistic_regression"]
    model = LogisticRegression(**params)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, cfg):
    params = cfg["models"]["random_forest"]
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train, cfg):
    params = dict(cfg["models"]["xgboost"])
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_train, y_train)], verbose=False)
    return model


def train_lightgbm(X_train, y_train, cfg):
    params = dict(cfg["models"]["lightgbm"])
    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)
    return model


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_supervised(config_path: str = "configs/config.yaml") -> dict:
    cfg = load_config(config_path)
    X, y = load_data(cfg)
    X_train, X_test, y_train, y_test = split_data(X, y, cfg)

    trainers = {
        "logistic_regression": train_logistic_regression,
        "random_forest": train_random_forest,
        "xgboost": train_xgboost,
        "lightgbm": train_lightgbm,
    }

    results = {}
    for name, trainer in trainers.items():
        logger.info(f"Training {name}...")
        model = trainer(X_train, y_train, cfg)
        metrics = evaluate(name, model, X_test, y_test)
        save_model(model, name, cfg["models"]["saved_dir"])
        results[name] = {"model": model, "metrics": metrics}

    # Log leaderboard
    leaderboard = sorted(results.items(), key=lambda x: x[1]["metrics"]["roc_auc"], reverse=True)
    logger.info("\n=== Leaderboard (ROC-AUC) ===")
    for rank, (name, r) in enumerate(leaderboard, 1):
        logger.info(f"  {rank}. {name}: {r['metrics']['roc_auc']:.4f}")

    return results


if __name__ == "__main__":
    run_supervised()
