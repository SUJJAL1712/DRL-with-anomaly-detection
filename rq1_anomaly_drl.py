"""
RQ1: How does embedding real-time anomaly scores into the DRL reward function
affect risk-adjusted returns compared to a standard DRL agent?

Experiment:
    1. Train baseline PPO agent (standard reward)
    2. Train anomaly-integrated PPO agent (anomaly-penalized reward)
    3. Compare on test set: Sharpe, Sortino, Max Drawdown, Calmar, tail metrics
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from trading_env import TradingEnv
from data_pipeline import get_feature_columns


def make_env(df, feature_cols, reward_mode, config, feature_scaler=None):
    """Create a vectorized environment."""
    def _init():
        env = TradingEnv(
            df=df,
            feature_cols=feature_cols,
            initial_balance=config.env.initial_balance,
            transaction_cost_pct=config.env.transaction_cost_pct,
            reward_mode=reward_mode,
            anomaly_penalty_lambda=config.rq1.anomaly_penalty_lambda,
            reward_scaling=1.0,
            feature_scaler=feature_scaler,
        )
        return env
    return _init


def train_agent(df, feature_cols, reward_mode, config, feature_scaler, name="Agent"):
    """Train a PPO agent with tuned hyperparameters."""
    print(f"\n  Training {name} ({reward_mode} reward)...")

    vec_env = DummyVecEnv([make_env(df, feature_cols, reward_mode, config, feature_scaler)])

    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=0,
        learning_rate=1e-4,         # lower LR for stability
        n_steps=512,                 # collect more experience per update
        batch_size=128,
        n_epochs=15,                 # more gradient steps per batch
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,              # moderate exploration
        vf_coef=0.5,
        max_grad_norm=0.5,
        seed=config.seed,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 128], vf=[256, 128]),
        ),
    )

    model.learn(total_timesteps=config.rq1.total_timesteps)
    print(f"    {name} training complete.")
    return model


def evaluate_agent(model, df, feature_cols, reward_mode, config, feature_scaler, name="Agent"):
    """Run agent on test data and collect portfolio trajectory."""
    env = TradingEnv(
        df=df,
        feature_cols=feature_cols,
        initial_balance=config.env.initial_balance,
        transaction_cost_pct=config.env.transaction_cost_pct,
        reward_mode=reward_mode,
        anomaly_penalty_lambda=config.rq1.anomaly_penalty_lambda,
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
    print(f"    {name} final portfolio: ${portfolio_history[-1]:,.2f} ({(portfolio_history[-1]/portfolio_history[0]-1)*100:+.2f}%)")

    return {
        "name": name,
        "portfolio_history": portfolio_history,
        "positions": np.array(positions),
        "trades": env.trade_history,
    }


def run_rq1(splits, config, ticker="SPY"):
    """Execute RQ1 experiment."""
    print("\n" + "=" * 60)
    print("RQ1: ANOMALY-INTEGRATED DRL REWARD FUNCTION")
    print("=" * 60)

    feature_cols = get_feature_columns()
    train_df = splits[ticker]["train"]
    test_df = splits[ticker]["test"]

    # Fit scaler on training data ONLY, reuse for test
    feature_scaler = StandardScaler()
    feature_scaler.fit(train_df[feature_cols].values)

    # --- Train Baseline Agent ---
    baseline_model = train_agent(
        train_df, feature_cols, "standard", config, feature_scaler, name="Baseline PPO"
    )

    # --- Train Anomaly-Integrated Agent ---
    anomaly_model = train_agent(
        train_df, feature_cols, "anomaly_integrated", config, feature_scaler, name="Anomaly PPO"
    )

    # --- Evaluate Both on Test Set ---
    print("\n  Evaluating on test set...")
    baseline_results = evaluate_agent(
        baseline_model, test_df, feature_cols, "standard", config, feature_scaler, name="Baseline PPO"
    )
    anomaly_results = evaluate_agent(
        anomaly_model, test_df, feature_cols, "anomaly_integrated", config, feature_scaler, name="Anomaly PPO"
    )

    # --- Buy & Hold Benchmark ---
    prices = test_df["Close"].values
    bnh_returns = prices / prices[0]
    bnh_portfolio = config.env.initial_balance * bnh_returns
    bnh_full = np.concatenate([[config.env.initial_balance], bnh_portfolio])

    bnh_results = {
        "name": "Buy & Hold",
        "portfolio_history": bnh_full,
        "positions": np.ones(len(prices)),
        "trades": [],
    }

    return {
        "baseline": baseline_results,
        "anomaly": anomaly_results,
        "benchmark": bnh_results,
        "test_df": test_df,
    }
