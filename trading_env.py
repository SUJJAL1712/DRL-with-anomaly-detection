"""
Custom Gymnasium Trading Environment
Supports both standard and anomaly-integrated reward functions.

Key design decisions:
  - Observations are internally normalized (z-scored from training stats)
  - Reward is scaled to have meaningful magnitude for PPO (~0.01 to 1.0 range)
  - Transaction costs deducted correctly without double-counting
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from sklearn.preprocessing import StandardScaler


class TradingEnv(gym.Env):
    """
    Single-asset trading environment.

    Actions: Continuous [-1, 1]
        -1 = full short, 0 = flat, 1 = full long

    State: [normalized_features..., position, portfolio_value_norm, anomaly_score (optional)]

    Reward modes:
        - 'standard': PnL-based reward with risk penalty
        - 'anomaly_integrated': PnL + anomaly-scaled penalty (RQ1)
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        df,
        feature_cols,
        initial_balance=1_000_000,
        transaction_cost_pct=0.001,
        reward_mode="standard",
        anomaly_penalty_lambda=2.0,
        reward_scaling=1.0,
        lookback=1,
        feature_scaler=None,
    ):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.feature_cols = feature_cols
        self.initial_balance = initial_balance
        self.transaction_cost_pct = transaction_cost_pct
        self.reward_mode = reward_mode
        self.anomaly_penalty_lambda = anomaly_penalty_lambda
        self.reward_scaling = reward_scaling
        self.lookback = lookback

        self.has_anomaly = "anomaly_score" in self.df.columns

        # --- Normalize features internally ---
        if feature_scaler is not None:
            self.feature_scaler = feature_scaler
        else:
            self.feature_scaler = StandardScaler()
            self.feature_scaler.fit(self.df[feature_cols].values)

        self._features_normalized = self.feature_scaler.transform(
            self.df[feature_cols].values
        ).astype(np.float32)
        # Clip extreme values after normalization
        self._features_normalized = np.clip(self._features_normalized, -5.0, 5.0)

        # Observation: normalized features + position + portfolio_norm + anomaly_score
        n_features = len(feature_cols) + 2  # +position, +portfolio_norm
        if self.has_anomaly:
            n_features += 1
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(n_features,), dtype=np.float32
        )

        # Action: target position [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.position = 0.0
        self.portfolio_value = self.initial_balance
        self.portfolio_history = [self.initial_balance]
        self.trade_history = []

        return self._get_obs(), {}

    def _get_obs(self):
        # Use pre-normalized features
        features = self._features_normalized[self.current_step].copy()

        portfolio_norm = np.float32(
            np.clip(self.portfolio_value / self.initial_balance - 1.0, -2.0, 5.0)
        )
        pos = np.float32(self.position)

        obs = np.concatenate([features, [pos, portfolio_norm]])

        if self.has_anomaly:
            anomaly = np.float32(self.df.iloc[self.current_step].get("anomaly_score", 0.0))
            obs = np.concatenate([obs, [anomaly]])

        obs = np.nan_to_num(obs, nan=0.0, posinf=5.0, neginf=-5.0)
        return obs

    def step(self, action):
        target_position = np.clip(action[0], -1.0, 1.0)

        current_price = self.df.iloc[self.current_step]["Close"]
        prev_portfolio = self.portfolio_value

        # Execute trade
        position_change = target_position - self.position
        trade_value = abs(position_change) * self.portfolio_value
        transaction_cost = trade_value * self.transaction_cost_pct

        # Deduct transaction cost from portfolio
        self.portfolio_value -= transaction_cost
        self.position = target_position

        # Move to next step
        self.current_step += 1
        done = self.current_step >= len(self.df) - 1

        if not done:
            next_price = self.df.iloc[self.current_step]["Close"]
            price_return = (next_price - current_price) / current_price

            # PnL from position
            pnl = self.position * self.portfolio_value * price_return
            self.portfolio_value += pnl
            self.portfolio_value = max(self.portfolio_value, 1.0)  # floor at $1
        else:
            price_return = 0.0
            pnl = 0.0

        self.portfolio_history.append(self.portfolio_value)
        self.trade_history.append({
            "step": self.current_step,
            "action": target_position,
            "price": current_price,
            "portfolio_value": self.portfolio_value,
            "position_change": position_change,
            "transaction_cost": transaction_cost,
        })

        # --- Reward calculation ---
        reward = self._compute_reward(pnl, prev_portfolio, position_change, price_return)

        truncated = False
        info = {
            "portfolio_value": self.portfolio_value,
            "position": self.position,
            "pnl": pnl,
        }

        return self._get_obs(), reward, done, truncated, info

    def _compute_reward(self, pnl, prev_portfolio, position_change, price_return):
        """
        Compute reward. Designed to be in a PPO-friendly range (~-1 to +1).

        Core idea: reward = position * price_return (the actual profit signal)
        scaled by a factor that puts it in reasonable range.
        """
        # Direct profit signal: did the position direction match the price move?
        # This is the cleanest signal for the agent to learn from.
        profit_signal = self.position * price_return

        # Scale to PPO-friendly range: daily returns are ~0.001,
        # so multiply by 100 to get ~0.1 magnitude
        reward = profit_signal * 100.0

        # Small turnover penalty to reduce churn
        turnover_penalty = -0.05 * abs(position_change)

        # Transaction cost penalty (already deducted from portfolio, but signal it)
        cost_penalty = -abs(position_change) * self.transaction_cost_pct * 10.0

        if self.reward_mode == "standard":
            reward = reward + turnover_penalty + cost_penalty

        elif self.reward_mode == "anomaly_integrated":
            # RQ1: During anomalous periods, penalize large positions
            anomaly_score = 0.0
            if self.has_anomaly and self.current_step < len(self.df):
                anomaly_score = self.df.iloc[self.current_step].get("anomaly_score", 0.0)

            # Scale down reward during anomalies (be more conservative)
            anomaly_damping = 1.0 - 0.5 * anomaly_score  # reduces reward magnitude
            reward = reward * anomaly_damping

            # Penalize large positions during anomalies
            position_penalty = -self.anomaly_penalty_lambda * anomaly_score * abs(self.position) * 0.1

            # Amplify downside during anomalies
            if reward < 0:
                downside_mult = 1.0 + self.anomaly_penalty_lambda * anomaly_score
                reward *= downside_mult

            reward = reward + turnover_penalty + cost_penalty + position_penalty

        return float(reward * self.reward_scaling)

    def get_portfolio_history(self):
        return np.array(self.portfolio_history)


class RegimeConditionalEnv(TradingEnv):
    """
    RQ2: Trading environment that exposes regime labels in observation.
    """
    def __init__(self, df, feature_cols, regime_labels=None, **kwargs):
        self.regime_labels = regime_labels
        super().__init__(df, feature_cols, **kwargs)

        # Expand observation space for regime one-hot
        n_regimes = 3
        current_size = self.observation_space.shape[0]
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0,
            shape=(current_size + n_regimes,), dtype=np.float32
        )

    def _get_obs(self):
        base_obs = super()._get_obs()

        # Add regime one-hot encoding
        regime_onehot = np.zeros(3, dtype=np.float32)
        if self.regime_labels is not None and self.current_step < len(self.regime_labels):
            regime = self.regime_labels[self.current_step]
            regime_onehot[regime] = 1.0

        return np.concatenate([base_obs, regime_onehot])
