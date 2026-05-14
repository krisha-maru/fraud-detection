"""
src/monitoring/kafka_consumer.py

Real-time fraud detection via Kafka stream.
Loads a pre-trained model and scores each incoming transaction.
"""

import json
import logging
import smtplib
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

import joblib
import numpy as np
import yaml
from dotenv import load_dotenv
from kafka import KafkaConsumer

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_model(model_name: str, save_dir: str):
    path = f"{save_dir}/{model_name}.pkl"
    model = joblib.load(path)
    logger.info(f"Loaded model from {path}")
    return model


# ── Alerting ──────────────────────────────────────────────────────────────────

def send_alert(transaction: dict, fraud_probability: float, cfg: dict) -> None:
    """Send an email alert for a flagged transaction."""
    sender = os.getenv(cfg["alerting"]["sender_env_var"])
    password = os.getenv(cfg["alerting"]["password_env_var"])
    recipient = os.getenv(cfg["alerting"]["recipient_env_var"])

    if not all([sender, password, recipient]):
        logger.warning("Alert credentials not set — skipping email alert")
        return

    subject = f"[FRAUD ALERT] Transaction {transaction.get('transaction_id', 'N/A')}"
    body = (
        f"A suspicious transaction has been detected.\n\n"
        f"Transaction ID : {transaction.get('transaction_id', 'N/A')}\n"
        f"Amount         : {transaction.get('amount', 'N/A')}\n"
        f"Location       : {transaction.get('location', 'N/A')}\n"
        f"Device         : {transaction.get('device_used', 'N/A')}\n"
        f"Fraud Probability: {fraud_probability:.2%}\n\n"
        "Please review immediately."
    )

    msg = MIMEMultipart()
    msg["From"] = sender
    msg["To"] = recipient
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    try:
        with smtplib.SMTP(cfg["alerting"]["smtp_host"], cfg["alerting"]["smtp_port"]) as server:
            server.starttls()
            server.login(sender, password)
            server.sendmail(sender, recipient, msg.as_string())
        logger.info(f"Alert sent for transaction {transaction.get('transaction_id')}")
    except Exception as e:
        logger.error(f"Failed to send alert: {e}")


# ── Consumer loop ─────────────────────────────────────────────────────────────

def preprocess_message(transaction: dict, feature_order: list[str]) -> np.ndarray:
    """
    Extract and order features from a raw Kafka message.
    In production, apply the same encoders/scaler used during training.
    """
    features = [transaction.get(f, 0) for f in feature_order]
    return np.array(features).reshape(1, -1)


def run_consumer(
    model_name: str = "xgboost",
    config_path: str = "configs/config.yaml",
) -> None:
    cfg = load_config(config_path)
    model = load_model(model_name, cfg["models"]["saved_dir"])
    threshold = cfg["alerting"]["fraud_threshold"]

    # Feature order must match training
    feature_order = (
        cfg["features"]["numerical"]
        + cfg["features"]["categorical"]
        + ["log_amount", "hour", "day_of_week", "is_weekend", "month", "composite_risk_score", "is_high_amount"]
    )

    consumer = KafkaConsumer(
        cfg["kafka"]["topic"],
        bootstrap_servers=cfg["kafka"]["bootstrap_servers"],
        group_id=cfg["kafka"]["group_id"],
        auto_offset_reset="latest",
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
    )

    logger.info(f"Listening on topic '{cfg['kafka']['topic']}'...")

    for message in consumer:
        transaction = message.value
        try:
            features = preprocess_message(transaction, feature_order)
            fraud_prob = model.predict_proba(features)[0][1]

            if fraud_prob >= threshold:
                logger.warning(
                    f"FRAUD DETECTED | txn={transaction.get('transaction_id')} "
                    f"prob={fraud_prob:.3f}"
                )
                send_alert(transaction, fraud_prob, cfg)
            else:
                logger.debug(
                    f"OK | txn={transaction.get('transaction_id')} prob={fraud_prob:.3f}"
                )

        except Exception as e:
            logger.error(f"Error processing message: {e}")


if __name__ == "__main__":
    run_consumer()
