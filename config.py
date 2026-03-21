"""
Configuration — DRL Risk-Aware Reward Comparison
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class DataConfig:
    tickers: List[str] = field(default_factory=lambda: ["SPY", "QQQ", "IWM"])
    start_date: str = "2010-01-01"
    end_date: str = "2024-12-31"
    train_ratio: float = 0.70
    val_ratio: float = 0.15


@dataclass
class EnvConfig:
    initial_balance: float = 1_000_000.0
    transaction_cost_bps: float = 5.0
    random_start: bool = True
    min_episode_length: int = 120
    reward_scale: float = 100.0
    vol_lookback: int = 20        # rolling window for Sharpe reward
    cvar_lookback: int = 20       # rolling window for CVaR reward
    cvar_lambda: float = 0.15     # CVaR penalty weight


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 256
    n_epochs: int = 5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.02
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch: List[int] = field(default_factory=lambda: [64, 64])
    total_timesteps: int = 1_500_000


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    seed: int = 42
