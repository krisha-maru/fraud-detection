"""
src/models/unsupervised.py

Unsupervised anomaly-detection models:
  - Isolation Forest
  - One-Class SVM
  - Autoencoder (PyTorch)
"""

import logging
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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
    return X, y


# ── Isolation Forest ──────────────────────────────────────────────────────────

def train_isolation_forest(X_train: pd.DataFrame, cfg: dict) -> IsolationForest:
    params = cfg["models"]["isolation_forest"]
    model = IsolationForest(**params)
    model.fit(X_train)
    logger.info("Isolation Forest trained")
    return model


# ── One-Class SVM ─────────────────────────────────────────────────────────────

def train_one_class_svm(X_train: pd.DataFrame, cfg: dict) -> OneClassSVM:
    params = cfg["models"]["one_class_svm"]
    model = OneClassSVM(**params)
    model.fit(X_train)
    logger.info("One-Class SVM trained")
    return model


# ── Autoencoder ───────────────────────────────────────────────────────────────

class FraudAutoencoder(nn.Module):
    def __init__(self, input_dim: int, encoding_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, encoding_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            recon = self.forward(x)
            return torch.mean((x - recon) ** 2, dim=1)


def train_autoencoder(
    X_train: pd.DataFrame,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    encoding_dim: int = 16,
    device: str = "cpu",
) -> FraudAutoencoder:
    input_dim = X_train.shape[1]
    model = FraudAutoencoder(input_dim, encoding_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    X_tensor = torch.FloatTensor(X_train.values).to(device)
    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for (batch,) in loader:
            optimizer.zero_grad()
            recon = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        if (epoch + 1) % 5 == 0:
            logger.info(f"Epoch {epoch+1}/{epochs}  loss={total_loss/len(X_train):.6f}")

    logger.info("Autoencoder training complete")
    return model


def evaluate_unsupervised(name: str, scores: np.ndarray, y_true: np.ndarray) -> dict:
    """Scores should be anomaly scores (higher = more anomalous)."""
    roc = roc_auc_score(y_true, scores)
    pr = average_precision_score(y_true, scores)
    logger.info(f"{name} → ROC-AUC: {roc:.4f}  |  PR-AUC: {pr:.4f}")
    return {"name": name, "roc_auc": roc, "pr_auc": pr}


def save_model(model, name: str, save_dir: str) -> None:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    path = Path(save_dir) / f"{name}.pkl"
    joblib.dump(model, path)
    logger.info(f"Saved {name} → {path}")


def save_autoencoder(model: FraudAutoencoder, save_dir: str) -> None:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    path = Path(save_dir) / "autoencoder.pt"
    torch.save(model.state_dict(), path)
    logger.info(f"Saved autoencoder → {path}")


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_unsupervised(config_path: str = "configs/config.yaml") -> dict:
    cfg = load_config(config_path)
    X, y = load_data(cfg)

    # Train only on non-fraud (normal) transactions for unsupervised models
    X_normal = X[y == 0]
    logger.info(f"Training on {len(X_normal):,} normal transactions")

    results = {}

    # Isolation Forest
    iso = train_isolation_forest(X_normal, cfg)
    iso_scores = -iso.score_samples(X)   # negate: higher = more anomalous
    results["isolation_forest"] = evaluate_unsupervised("Isolation Forest", iso_scores, y)
    save_model(iso, "isolation_forest", cfg["models"]["saved_dir"])

    # One-Class SVM
    svm = train_one_class_svm(X_normal, cfg)
    svm_scores = -svm.decision_function(X)
    results["one_class_svm"] = evaluate_unsupervised("One-Class SVM", svm_scores, y)
    save_model(svm, "one_class_svm", cfg["models"]["saved_dir"])

    # Autoencoder
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ae = train_autoencoder(X_normal, device=device)
    X_tensor = torch.FloatTensor(X.values).to(device)
    ae_scores = ae.reconstruction_error(X_tensor).cpu().numpy()
    results["autoencoder"] = evaluate_unsupervised("Autoencoder", ae_scores, y)
    save_autoencoder(ae, cfg["models"]["saved_dir"])

    return results


if __name__ == "__main__":
    run_unsupervised()
