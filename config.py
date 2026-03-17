"""
Configuration for DRL + Anomaly Detection Trading System

NOTE: Current values are set for a quick demo run (~6 min).
For publication-quality results, use the PRODUCTION values in comments.
"""
from dataclasses import dataclass, field
from typing import List

@dataclass
class DataConfig:
    tickers: List[str] = field(default_factory=lambda: ["SPY", "QQQ", "IWM"])       # PRODUCTION: ["SPY", "QQQ", "IWM"]
    start_date: str = "2010-01-01"                                     # PRODUCTION: "2010-01-01"
    end_date: str = "2024-12-31"
    train_ratio: float = 0.7
    val_ratio: float = 0.15  # remaining 0.15 is test
    lookback_window: int = 30

@dataclass
class AnomalyConfig:
    # Isolation Forest
    if_n_estimators: int = 300                                         # PRODUCTION: 300
    if_contamination: float = 0.05
    # Autoencoder
    ae_hidden_dims: List[int] = field(default_factory=lambda: [64, 32, 16, 32, 64])
    ae_latent_dim: int = 8
    ae_epochs: int = 100                                                # PRODUCTION: 100
    ae_batch_size: int = 64
    ae_lr: float = 1e-3
    # Hybrid threshold
    anomaly_threshold: float = 0.7  # combined score threshold

@dataclass
class TradingEnvConfig:
    initial_balance: float = 1_000_000.0
    transaction_cost_pct: float = 0.001  # 10 bps
    max_position: float = 1.0  # max fraction of portfolio in single asset
    reward_scaling: float = 1.0  # reward now properly scaled inside env

@dataclass
class RQ1Config:
    """RQ1: Anomaly-integrated reward function"""
    anomaly_penalty_lambda: float = 2.0  # penalty multiplier
    baseline_algo: str = "PPO"
    total_timesteps: int = 500000                                      # PRODUCTION: 500_000
    n_eval_episodes: int = 5

@dataclass
class RQ2Config:
    """RQ2: Regime-conditional policy switching"""
    n_regimes: int = 3  # low_vol, normal, high_vol
    hmm_n_iter: int = 100
    regime_algos: List[str] = field(default_factory=lambda: ["PPO", "PPO", "PPO"])
    timesteps_per_regime: int = 300000                                 # PRODUCTION: 300_000

@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    env: TradingEnvConfig = field(default_factory=TradingEnvConfig)
    rq1: RQ1Config = field(default_factory=RQ1Config)
    rq2: RQ2Config = field(default_factory=RQ2Config)
    seed: int = 42
    output_dir: str = "results"
