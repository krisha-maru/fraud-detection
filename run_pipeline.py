"""
scripts/run_pipeline.py

End-to-end pipeline runner:
  1. ETL — clean & feature-engineer the raw dataset
  2. Supervised training — LR, RF, XGBoost, LightGBM
  3. Unsupervised training — Isolation Forest, One-Class SVM, Autoencoder
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.etl import run_etl
from src.models.supervised import run_supervised
from src.models.unsupervised import run_unsupervised

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/pipeline.log"),
    ],
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Fraud Detection Pipeline Runner")
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=["etl", "supervised", "unsupervised", "all"],
        default=["all"],
        help="Pipeline steps to run (default: all)",
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to config YAML (default: configs/config.yaml)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    steps = args.steps
    if "all" in steps:
        steps = ["etl", "supervised", "unsupervised"]

    Path("logs").mkdir(exist_ok=True)

    if "etl" in steps:
        logger.info("=" * 60)
        logger.info("STEP 1: ETL Pipeline")
        logger.info("=" * 60)
        run_etl(args.config)

    if "supervised" in steps:
        logger.info("=" * 60)
        logger.info("STEP 2: Supervised Model Training")
        logger.info("=" * 60)
        results = run_supervised(args.config)
        for name, r in results.items():
            logger.info(f"  {name}: ROC-AUC={r['metrics']['roc_auc']:.4f}")

    if "unsupervised" in steps:
        logger.info("=" * 60)
        logger.info("STEP 3: Unsupervised Model Training")
        logger.info("=" * 60)
        results = run_unsupervised(args.config)
        for name, r in results.items():
            logger.info(f"  {name}: ROC-AUC={r['roc_auc']:.4f}")

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
