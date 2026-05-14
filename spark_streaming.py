"""
src/monitoring/spark_streaming.py

PySpark Structured Streaming job for real-time fraud scoring.
Reads mini-batches of CSV files from a watch directory, engineers features,
loads a pre-trained Spark MLlib LogisticRegressionModel, and writes alerts.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import hour, dayofweek, month, log1p, col, when
from pyspark.sql.types import (
    StructType, StructField,
    IntegerType, StringType, DoubleType, TimestampType,
)
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import LogisticRegressionModel
import yaml


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


# ── Schema ────────────────────────────────────────────────────────────────────

SCHEMA = StructType([
    StructField("transaction_id",              StringType(),    True),
    StructField("timestamp",                   TimestampType(), True),
    StructField("sender_account",              StringType(),    True),
    StructField("receiver_account",            StringType(),    True),
    StructField("amount",                      DoubleType(),    True),
    StructField("transaction_type",            StringType(),    True),
    StructField("merchant_category",           StringType(),    True),
    StructField("location",                    StringType(),    True),
    StructField("device_used",                 StringType(),    True),
    StructField("is_fraud",                    IntegerType(),   True),
    StructField("time_since_last_transaction", DoubleType(),    True),
    StructField("spending_deviation_score",    DoubleType(),    True),
    StructField("velocity_score",              DoubleType(),    True),
    StructField("geo_anomaly_score",           DoubleType(),    True),
    StructField("payment_channel",             StringType(),    True),
    StructField("ip_address",                  StringType(),    True),
    StructField("device_hash",                 StringType(),    True),
])


# ── Feature engineering (mirrors ETL) ────────────────────────────────────────

def engineer_features(df):
    df = df.withColumn("hour",        hour("timestamp"))
    df = df.withColumn("day_of_week", dayofweek("timestamp"))
    df = df.withColumn("month",       month("timestamp"))
    df = df.withColumn("is_weekend",  when(col("day_of_week").isin(6, 7), 1).otherwise(0))
    df = df.withColumn("log_amount",  log1p("amount"))
    df = df.withColumn(
        "composite_risk_score",
        (col("spending_deviation_score") + col("velocity_score") + col("geo_anomaly_score")) / 3,
    )
    return df


def index_categoricals(df, cat_cols: list[str]):
    """StringIndex categorical columns (mirrors LabelEncoder)."""
    for col_name in cat_cols:
        indexer = StringIndexer(
            inputCol=col_name,
            outputCol=f"{col_name}_idx",
            handleInvalid="keep",
        )
        df = indexer.fit(df).transform(df)
    return df


# ── Streaming job ─────────────────────────────────────────────────────────────

def run_spark_streaming(config_path: str = "configs/config.yaml") -> None:
    cfg = load_config(config_path)

    spark = (
        SparkSession.builder
        .appName(cfg["spark"]["app_name"])
        .config("spark.sql.streaming.schemaInference", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    # Read mini-batch stream
    raw_stream = (
        spark.readStream
        .schema(SCHEMA)
        .option("maxFilesPerTrigger", cfg["spark"]["max_files_per_trigger"])
        .csv(cfg["spark"]["streaming_input"])
    )

    # Feature engineering
    featured = engineer_features(raw_stream)

    cat_cols = cfg["features"]["categorical"]
    # Note: StringIndexer.fit() requires a static DF; in production use a
    # pre-fitted PipelineModel saved alongside the classifier.
    idx_cols = [f"{c}_idx" for c in cat_cols]

    num_features = (
        cfg["features"]["numerical"]
        + ["log_amount", "hour", "day_of_week", "is_weekend", "month", "composite_risk_score"]
    )
    all_feature_cols = num_features + idx_cols

    assembler = VectorAssembler(inputCols=all_feature_cols, outputCol="features")
    assembled = assembler.transform(featured)

    # Load pre-trained Spark MLlib model
    model = LogisticRegressionModel.load(f"{cfg['models']['saved_dir']}/spark_lr_model")
    predictions = model.transform(assembled)

    # Write fraudulent transactions to console (swap for Kafka sink in production)
    fraud_stream = predictions.filter(col("prediction") == 1)

    query = (
        fraud_stream
        .select("transaction_id", "amount", "location", "device_used", "probability")
        .writeStream
        .outputMode("append")
        .format("console")
        .trigger(processingTime="10 seconds")
        .start()
    )

    query.awaitTermination()


if __name__ == "__main__":
    run_spark_streaming()
