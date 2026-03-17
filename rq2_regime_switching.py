"""
RQ2: Can a regime-conditional DRL framework outperform a single monolithic
DRL agent across varying market conditions?

Experiment:
    1. Fit HMM on volatility/volume/correlation features to classify regimes
    2. Train regime-specific PPO policies
    3. At inference, route each timestep to the appropriate specialist policy
    4. Compare against monolithic agent and buy-hold
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from hmmlearn import hmm
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from trading_env import TradingEnv, RegimeConditionalEnv
from data_pipeline import get_feature_columns


# ============================================================
# REGIME DETECTION (HMM)
# ============================================================
class RegimeDetector:
    """Hidden Markov Model for market regime classification."""

    def __init__(self, n_regimes=3, n_iter=100, seed=42):
        self.n_regimes = n_regimes
        self.scaler = StandardScaler()
        self.model = hmm.GaussianHMM(
            n_components=n_regimes,
            covariance_type="full",
            n_iter=n_iter,
            random_state=seed,
        )
        self.regime_map = {}

    def _extract_regime_features(self, df):
        """Extract features for regime classification."""
        features = pd.DataFrame(index=df.index)
        features["volatility"] = df["volatility_30d"]
        features["vol_change"] = df["volatility_30d"].pct_change(5)
        features["volume_ratio"] = df["volume_ratio"]
        features["momentum"] = df["return_20d"]
        features["rsi"] = df["rsi_14"]
        features["bb_width"] = df["bb_width"]
        features.dropna(inplace=True)
        return features

    def fit(self, df):
        """Fit HMM on training data and assign semantic regime labels."""
        print("\n  [Regime Detector] Fitting HMM...")

        features = self._extract_regime_features(df)
        X = self.scaler.fit_transform(features.values)

        self.model.fit(X)
        states = self.model.predict(X)

        regime_vols = {}
        for s in range(self.n_regimes):
            mask = states == s
            if mask.sum() > 0:
                regime_vols[s] = features.loc[features.index[mask], "volatility"].mean()
            else:
                regime_vols[s] = 0

        sorted_regimes = sorted(regime_vols.keys(), key=lambda s: regime_vols[s])
        labels = ["low_vol", "normal", "high_vol"]
        for i, s in enumerate(sorted_regimes):
            self.regime_map[s] = labels[i]

        print(f"    Regime mapping: {self.regime_map}")
        for s in range(self.n_regimes):
            count = (states == s).sum()
            pct = count / len(states) * 100
            print(f"    Regime {s} ({self.regime_map[s]}): {count} days ({pct:.1f}%)")

        return states, features.index

    def predict(self, df):
        """Predict regime for each row."""
        features = self._extract_regime_features(df)
        X = self.scaler.transform(features.values)
        states = self.model.predict(X)
        return states, features.index

    def get_regime_name(self, state):
        return self.regime_map.get(state, f"regime_{state}")


# ============================================================
# REGIME-CONDITIONAL POLICY TRAINING
# ============================================================
def make_regime_env(df, feature_cols, regime_labels, config, feature_scaler=None):
    def _init():
        env = RegimeConditionalEnv(
            df=df,
            feature_cols=feature_cols,
            regime_labels=regime_labels,
            initial_balance=config.env.initial_balance,
            transaction_cost_pct=config.env.transaction_cost_pct,
            reward_mode="standard",
            reward_scaling=1.0,
            feature_scaler=feature_scaler,
        )
        return env
    return _init


def _make_ppo(env, config, seed_offset=0):
    """Create a PPO model with tuned hyperparams."""
    return PPO(
        "MlpPolicy",
        env,
        verbose=0,
        learning_rate=1e-4,
        n_steps=512,
        batch_size=128,
        n_epochs=15,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        vf_coef=0.5,
        max_grad_norm=0.5,
        seed=config.seed + seed_offset,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 128], vf=[256, 128]),
        ),
    )


def train_regime_policies(train_df, feature_cols, regime_labels_full, config, feature_scaler):
    """Train separate PPO policy for each regime."""
    print("\n  Training regime-specific policies...")

    regime_labels = regime_labels_full[:len(train_df)]
    policies = {}

    for regime_id in range(config.rq2.n_regimes):
        mask = regime_labels == regime_id
        regime_count = mask.sum()

        print(f"    Training policy for Regime {regime_id} ({regime_count} primary samples)...")

        vec_env = DummyVecEnv([make_regime_env(
            train_df, feature_cols, regime_labels, config, feature_scaler
        )])

        model = _make_ppo(vec_env, config, seed_offset=regime_id)
        model.learn(total_timesteps=config.rq2.timesteps_per_regime)
        policies[regime_id] = model
        print(f"      Regime {regime_id} policy trained.")

    return policies


def train_monolithic_policy(train_df, feature_cols, regime_labels, config, feature_scaler):
    """Train a single policy on all data (with regime info in observation)."""
    print("\n  Training monolithic policy (single agent, all regimes)...")

    vec_env = DummyVecEnv([make_regime_env(
        train_df, feature_cols, regime_labels, config, feature_scaler
    )])

    model = _make_ppo(vec_env, config)
    total_steps = config.rq2.timesteps_per_regime * config.rq2.n_regimes
    model.learn(total_timesteps=total_steps)
    print("    Monolithic policy trained.")
    return model


# ============================================================
# REGIME-CONDITIONAL EVALUATION
# ============================================================
def evaluate_regime_switching(policies, test_df, feature_cols, regime_labels, config, feature_scaler):
    """Evaluate regime-switching agent."""
    print("\n  Evaluating Regime-Switching agent...")

    env = RegimeConditionalEnv(
        df=test_df,
        feature_cols=feature_cols,
        regime_labels=regime_labels,
        initial_balance=config.env.initial_balance,
        transaction_cost_pct=config.env.transaction_cost_pct,
        reward_mode="standard",
        reward_scaling=1.0,
        feature_scaler=feature_scaler,
    )

    obs, _ = env.reset()
    done = False
    positions = []
    regimes_used = []

    while not done:
        step = env.current_step
        if step < len(regime_labels):
            current_regime = regime_labels[step]
        else:
            current_regime = 1

        policy = policies.get(current_regime, policies[1])
        action, _ = policy.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        positions.append(info["position"])
        regimes_used.append(current_regime)

    portfolio_history = env.get_portfolio_history()
    ret = (portfolio_history[-1] / portfolio_history[0] - 1) * 100
    print(f"    Regime-Switching final: ${portfolio_history[-1]:,.2f} ({ret:+.2f}%)")

    return {
        "name": "Regime-Switching PPO",
        "portfolio_history": portfolio_history,
        "positions": np.array(positions),
        "regimes_used": np.array(regimes_used),
        "trades": env.trade_history,
    }


def evaluate_monolithic(model, test_df, feature_cols, regime_labels, config, feature_scaler):
    """Evaluate monolithic agent."""
    print("  Evaluating Monolithic agent...")

    env = RegimeConditionalEnv(
        df=test_df,
        feature_cols=feature_cols,
        regime_labels=regime_labels,
        initial_balance=config.env.initial_balance,
        transaction_cost_pct=config.env.transaction_cost_pct,
        reward_mode="standard",
        reward_scaling=1.0,
        feature_scaler=feature_scaler,
    )

    obs, _ = env.reset()
    done = False
    positions = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        positions.append(info["position"])

    portfolio_history = env.get_portfolio_history()
    ret = (portfolio_history[-1] / portfolio_history[0] - 1) * 100
    print(f"    Monolithic final: ${portfolio_history[-1]:,.2f} ({ret:+.2f}%)")

    return {
        "name": "Monolithic PPO",
        "portfolio_history": portfolio_history,
        "positions": np.array(positions),
        "trades": env.trade_history,
    }


# ============================================================
# MAIN RQ2 RUNNER
# ============================================================
def run_rq2(splits, config, ticker="SPY"):
    """Execute RQ2 experiment."""
    print("\n" + "=" * 60)
    print("RQ2: REGIME-CONDITIONAL POLICY SWITCHING")
    print("=" * 60)

    feature_cols = get_feature_columns()
    train_df = splits[ticker]["train"]
    test_df = splits[ticker]["test"]

    # Fit scaler on training data
    feature_scaler = StandardScaler()
    feature_scaler.fit(train_df[feature_cols].values)

    # --- Fit Regime Detector ---
    detector = RegimeDetector(
        n_regimes=config.rq2.n_regimes,
        n_iter=config.rq2.hmm_n_iter,
        seed=config.seed,
    )
    train_regimes, train_idx = detector.fit(train_df)

    train_regime_labels = np.ones(len(train_df), dtype=int)
    offset = len(train_df) - len(train_regimes)
    train_regime_labels[offset:] = train_regimes

    test_regimes, test_idx = detector.predict(test_df)
    test_regime_labels = np.ones(len(test_df), dtype=int)
    test_offset = len(test_df) - len(test_regimes)
    test_regime_labels[test_offset:] = test_regimes

    print(f"\n  Test regime distribution:")
    for r in range(config.rq2.n_regimes):
        count = (test_regime_labels == r).sum()
        print(f"    Regime {r} ({detector.get_regime_name(r)}): {count} days")

    # --- Train Regime-Specific Policies ---
    regime_policies = train_regime_policies(
        train_df, feature_cols, train_regime_labels, config, feature_scaler
    )

    # --- Train Monolithic Policy ---
    monolithic_model = train_monolithic_policy(
        train_df, feature_cols, train_regime_labels, config, feature_scaler
    )

    # --- Evaluate ---
    print("\n  Evaluating on test set...")
    regime_results = evaluate_regime_switching(
        regime_policies, test_df, feature_cols, test_regime_labels, config, feature_scaler
    )
    monolithic_results = evaluate_monolithic(
        monolithic_model, test_df, feature_cols, test_regime_labels, config, feature_scaler
    )

    # Buy & Hold
    prices = test_df["Close"].values
    bnh = config.env.initial_balance * (prices / prices[0])
    bnh_full = np.concatenate([[config.env.initial_balance], bnh])

    benchmark_results = {
        "name": "Buy & Hold",
        "portfolio_history": bnh_full,
        "positions": np.ones(len(prices)),
        "trades": [],
    }

    return {
        "regime_switching": regime_results,
        "monolithic": monolithic_results,
        "benchmark": benchmark_results,
        "regime_detector": detector,
        "test_regime_labels": test_regime_labels,
        "test_df": test_df,
    }
