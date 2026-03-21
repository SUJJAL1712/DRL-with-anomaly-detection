"""
Trading Environment — 3 reward modes for risk-aware comparison.

Actions:  {0: cash (0%), 1: half (50%), 2: full (100%)}
Agent starts FULLY INVESTED (position = 1.0).

Reward modes:
  "raw_profit"   → position * return * scale - turnover
  "sharpe"       → position * return / market_rolling_vol * scale - turnover
  "cvar"         → position * return * scale - turnover
                   - λ * market_tail_risk * |position|

Key: Sharpe and CVaR use MARKET statistics (external signal),
not the agent's own portfolio returns, to avoid feedback loops.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from sklearn.preprocessing import StandardScaler

POSITION_MAP = {0: 0.0, 1: 0.50, 2: 1.0}


class TradingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        df,
        feature_cols,
        initial_balance=1_000_000,
        transaction_cost_bps=5.0,
        reward_mode="raw_profit",
        feature_scaler=None,
        random_start=False,
        min_episode_length=120,
        reward_scale=100.0,
        vol_lookback=20,
        cvar_lookback=20,
        cvar_lambda=0.5,
    ):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.feature_cols = list(feature_cols)
        self.initial_balance = initial_balance
        self.tc_rate = transaction_cost_bps / 10_000
        self.reward_mode = reward_mode
        self.random_start = random_start
        self.min_episode_length = min_episode_length
        self.reward_scale = reward_scale
        self.vol_lookback = vol_lookback
        self.cvar_lookback = cvar_lookback
        self.cvar_lambda = cvar_lambda

        self.prices = self.df["Close"].values.astype(np.float64)

        # Pre-compute market returns for the entire dataset
        self._market_returns = np.zeros(len(self.prices))
        self._market_returns[1:] = np.diff(self.prices) / self.prices[:-1]

        # Pre-compute rolling market volatility (external, not agent-dependent)
        self._market_vol = np.full(len(self.prices), 0.01)
        for i in range(vol_lookback, len(self.prices)):
            self._market_vol[i] = np.std(self._market_returns[i - vol_lookback:i]) + 1e-8

        # Pre-compute rolling market CVaR (5th percentile tail mean)
        self._market_cvar = np.zeros(len(self.prices))
        for i in range(cvar_lookback, len(self.prices)):
            window = self._market_returns[i - cvar_lookback:i]
            var5 = np.percentile(window, 5)
            tail = window[window <= var5]
            if len(tail) > 0:
                self._market_cvar[i] = abs(np.mean(tail))

        if feature_scaler is not None:
            self.scaler = feature_scaler
        else:
            self.scaler = StandardScaler()
            self.scaler.fit(self.df[self.feature_cols].values)

        self._features = np.clip(
            self.scaler.transform(self.df[self.feature_cols].values).astype(np.float32),
            -5, 5,
        )

        # Observation: features + position
        obs_dim = len(feature_cols) + 1
        self.observation_space = spaces.Box(-10, 10, (obs_dim,), np.float32)
        self.action_space = spaces.Discrete(3)

        # State
        self.current_step = 0
        self.end_step = len(self.df) - 1
        self.position = 1.0
        self.portfolio_value = initial_balance
        self.portfolio_history = []
        self.trade_history = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.random_start and len(self.df) > self.min_episode_length + 1:
            hi = len(self.df) - self.min_episode_length - 1
            self.current_step = int(self.np_random.integers(0, max(1, hi)))
        else:
            self.current_step = 0
        self.end_step = len(self.df) - 1
        self.position = 1.0
        self.portfolio_value = self.initial_balance
        self.portfolio_history = [self.portfolio_value]
        self.trade_history = []
        return self._obs(), {}

    def _obs(self):
        parts = [
            self._features[self.current_step],
            np.array([self.position], dtype=np.float32),
        ]
        return np.nan_to_num(np.concatenate(parts), 0.0, 5.0, -5.0)

    def step(self, action):
        target = POSITION_MAP[int(action)]
        pos_change = abs(target - self.position)
        tc = pos_change * self.tc_rate

        self.position = target
        self.current_step += 1
        done = self.current_step >= self.end_step

        pret = self._market_returns[self.current_step] if not done else 0.0

        agent_ret = self.position * pret - tc
        self.portfolio_value *= (1.0 + agent_ret)
        self.portfolio_value = max(self.portfolio_value, 1.0)
        self.portfolio_history.append(self.portfolio_value)

        # ── Reward ──────────────────────────────────────────
        turnover_cost = pos_change * 0.05
        profit_signal = self.position * pret * self.reward_scale

        if self.reward_mode == "sharpe":
            # Divide profit by market volatility — rewards holding in calm
            # markets, penalizes holding in volatile markets
            market_vol = self._market_vol[self.current_step]
            reward = (self.position * pret / market_vol) * self.reward_scale - turnover_cost

        elif self.reward_mode == "cvar":
            # Penalize exposure proportional to current market tail risk
            tail_risk = self._market_cvar[self.current_step]
            cvar_penalty = self.cvar_lambda * tail_risk * abs(self.position) * self.reward_scale
            reward = profit_signal - turnover_cost - cvar_penalty

        else:  # raw_profit
            reward = profit_signal - turnover_cost

        self.trade_history.append({
            "step": self.current_step,
            "action": int(action),
            "position": self.position,
            "price": self.prices[min(self.current_step, len(self.prices) - 1)],
            "portfolio_value": self.portfolio_value,
        })

        return (
            self._obs(),
            float(reward),
            done,
            False,
            {"position": self.position, "portfolio_value": self.portfolio_value},
        )

    def get_portfolio_history(self):
        return np.array(self.portfolio_history)
