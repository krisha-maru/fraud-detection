# Financial Fraud Detection System

## Project Structure

```
fraud_detection/
├── configs/
│   └── config.yaml                  # All hyper-parameters, paths, and settings
├── data/
│   ├── raw/                         # Place financial_fraud_detection_dataset.csv here
│   ├── processed/                   # ETL output (auto-created)
│   └── streaming_input/             # Drop mini-batch CSVs here for Spark streaming
├── models_saved/                    # Trained model artifacts (.pkl, .pt)
├── logs/                            # Pipeline logs
├── scripts/
│   └── run_pipeline.py              # End-to-end runner
├── src/
│   ├── preprocessing/
│   │   └── etl.py                   # Extract → Transform → Load
│   ├── models/
│   │   ├── supervised.py            # LR, Random Forest, XGBoost, LightGBM
│   │   └── unsupervised.py          # Isolation Forest, One-Class SVM, Autoencoder
│   ├── monitoring/
│   │   ├── kafka_consumer.py        # Real-time Kafka stream scoring + alerting
│   │   └── spark_streaming.py       # PySpark Structured Streaming job
│   └── api/
│       └── server.py                # FastAPI REST inference endpoint
├── tests/
│   └── test_etl.py                  # ETL unit tests
├── .env.example                     # Email alert credentials template
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Setup

```bash
git clone <repo>
cd fraud_detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # fill in your email credentials
```

### 2. Place the dataset

```
data/raw/financial_fraud_detection_dataset.csv
```

### 3. Run the full pipeline

```bash
python scripts/run_pipeline.py --steps all
```

Or run individual steps:

```bash
python scripts/run_pipeline.py --steps etl
python scripts/run_pipeline.py --steps supervised
python scripts/run_pipeline.py --steps unsupervised
```

### 4. Start the inference API

```bash
uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload
```

Then POST a transaction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"transaction_id": "T999", "amount": 9500.0, "velocity_score": 9.5, "geo_anomaly_score": 0.95}'
```

### 5. Real-time monitoring

**Kafka consumer** (requires a running Kafka broker):
```bash
python -m src.monitoring.kafka_consumer
```

**Spark Streaming** (requires Spark installation):
```bash
spark-submit src/monitoring/spark_streaming.py
```

### 6. Run tests

```bash
pytest tests/ -v --cov=src
```

## Models

| Type         | Model               | Notes                                      |
|--------------|---------------------|--------------------------------------------|
| Supervised   | Logistic Regression | Fast baseline                              |
| Supervised   | Random Forest       | Strong ensemble, handles imbalance         |
| Supervised   | XGBoost             | Best overall performance expected          |
| Supervised   | LightGBM            | Fastest training on large datasets         |
| Unsupervised | Isolation Forest    | No labels required, good for cold-start    |
| Unsupervised | One-Class SVM       | Effective for dense normal-class clusters  |
| Unsupervised | Autoencoder         | Deep anomaly detection via reconstruction  |

## Dataset Features

| Column                        | Description                              |
|-------------------------------|------------------------------------------|
| `transaction_id`              | Unique transaction identifier            |
| `timestamp`                   | Transaction datetime                     |
| `sender_account`              | Source account ID                        |
| `receiver_account`            | Destination account ID                   |
| `amount`                      | Transaction amount (USD)                 |
| `transaction_type`            | withdrawal / deposit / purchase / etc.   |
| `merchant_category`           | Merchant type                            |
| `location`                    | City of transaction                      |
| `device_used`                 | mobile / atm / pos / online              |
| `is_fraud`                    | Target label (0 = legit, 1 = fraud)      |
| `time_since_last_transaction` | Hours since previous transaction         |
| `spending_deviation_score`    | z-score vs. user's spending baseline     |
| `velocity_score`              | Transaction frequency anomaly score      |
| `geo_anomaly_score`           | Geographic deviation score               |
| `payment_channel`             | card / ACH / wire_transfer               |
