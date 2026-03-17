"""
Anomaly Detection Module: Isolation Forest + Autoencoder Hybrid
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings("ignore")


# ============================================================
# AUTOENCODER
# ============================================================
class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            nn.Linear(64, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat

    def reconstruction_error(self, x):
        x_hat = self.forward(x)
        return torch.mean((x - x_hat) ** 2, dim=1)


# ============================================================
# HYBRID ANOMALY DETECTOR
# ============================================================
class HybridAnomalyDetector:
    """
    Combines Isolation Forest (structural outliers) with
    Autoencoder (reconstruction-based anomalies) into a
    unified anomaly score in [0, 1].
    """

    def __init__(self, config):
        self.config = config
        self.scaler = StandardScaler()
        self.iso_forest = IsolationForest(
            n_estimators=config.anomaly.if_n_estimators,
            contamination=config.anomaly.if_contamination,
            random_state=config.seed,
            n_jobs=-1,
        )
        self.autoencoder = None
        self.ae_threshold = None  # 95th percentile of training recon error
        self.is_fitted = False

    def fit(self, X_train):
        """Fit both Isolation Forest and Autoencoder on training data."""
        print("\n  [Anomaly Detector] Fitting on training data...")

        # Scale
        X_scaled = self.scaler.fit_transform(X_train)

        # --- Isolation Forest ---
        print("    Fitting Isolation Forest...")
        self.iso_forest.fit(X_scaled)

        # --- Autoencoder ---
        print("    Training Autoencoder...")
        self._train_autoencoder(X_scaled)

        self.is_fitted = True
        print("    Anomaly detector fitted successfully.")

    def _train_autoencoder(self, X_scaled):
        input_dim = X_scaled.shape[1]
        self.autoencoder = Autoencoder(input_dim, self.config.anomaly.ae_latent_dim)

        X_tensor = torch.FloatTensor(X_scaled)
        dataset = TensorDataset(X_tensor, X_tensor)
        loader = DataLoader(dataset, batch_size=self.config.anomaly.ae_batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.autoencoder.parameters(), lr=self.config.anomaly.ae_lr)
        criterion = nn.MSELoss()

        self.autoencoder.train()
        for epoch in range(self.config.anomaly.ae_epochs):
            total_loss = 0
            for batch_x, _ in loader:
                optimizer.zero_grad()
                x_hat = self.autoencoder(batch_x)
                loss = criterion(x_hat, batch_x)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                avg = total_loss / len(loader)
                print(f"      Epoch {epoch+1}/{self.config.anomaly.ae_epochs}, Loss: {avg:.6f}")

        # Compute threshold from training data
        self.autoencoder.eval()
        with torch.no_grad():
            recon_errors = self.autoencoder.reconstruction_error(X_tensor).numpy()
        self.ae_threshold = np.percentile(recon_errors, 95)
        print(f"    AE reconstruction threshold (95th pct): {self.ae_threshold:.6f}")

    def score(self, X):
        """
        Compute combined anomaly score in [0, 1].
        Higher = more anomalous.
        """
        X_scaled = self.scaler.transform(X)

        # --- Isolation Forest score ---
        # decision_function: more negative = more anomalous
        if_scores_raw = self.iso_forest.decision_function(X_scaled)
        # Normalize to [0, 1] where 1 = anomalous
        if_scores = 1 - (if_scores_raw - if_scores_raw.min()) / (if_scores_raw.max() - if_scores_raw.min() + 1e-8)

        # --- Autoencoder reconstruction error ---
        self.autoencoder.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_scaled)
            ae_errors = self.autoencoder.reconstruction_error(X_tensor).numpy()
        # Normalize using training threshold
        ae_scores = np.clip(ae_errors / (self.ae_threshold * 2), 0, 1)

        # --- Hybrid score (weighted average) ---
        combined = 0.4 * if_scores + 0.6 * ae_scores
        return combined

    def detect(self, X, threshold=None):
        """Return boolean anomaly labels."""
        if threshold is None:
            threshold = self.config.anomaly.anomaly_threshold
        scores = self.score(X)
        return scores > threshold, scores


def fit_anomaly_detector(splits, feature_cols, config, ticker="SPY"):
    """Convenience function to fit detector on a ticker's training data."""
    train_df = splits[ticker]["train"]
    X_train = train_df[feature_cols].values

    detector = HybridAnomalyDetector(config)
    detector.fit(X_train)
    return detector


def add_anomaly_scores(splits, detector, feature_cols, ticker="SPY"):
    """Add anomaly scores to all splits for a ticker."""
    for split_name in ["train", "val", "test", "full"]:
        df = splits[ticker][split_name]
        X = df[feature_cols].values
        scores = detector.score(X)
        splits[ticker][split_name]["anomaly_score"] = scores

    n_anomalies_train = (splits[ticker]["train"]["anomaly_score"] > 0.7).sum()
    n_anomalies_test = (splits[ticker]["test"]["anomaly_score"] > 0.7).sum()
    print(f"\n  Anomalies detected (score > 0.7):")
    print(f"    Train: {n_anomalies_train} / {len(splits[ticker]['train'])}")
    print(f"    Test:  {n_anomalies_test} / {len(splits[ticker]['test'])}")

    return splits
