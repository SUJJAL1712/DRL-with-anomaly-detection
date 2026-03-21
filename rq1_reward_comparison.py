"""
RQ1: Which risk-aware reward formulation produces the best
risk-adjusted returns for a DRL trading agent?

Three agents, identical architecture, different reward functions:
  A) Raw Profit     — position * return
  B) Sharpe-inspired — profit / rolling_vol
  C) CVaR-penalized  — profit - λ * CVaR_tail_penalty
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from trading_env import TradingEnv
from data_pipeline import get_feature_columns


REWARD_MODES = [
    ("Raw Profit PPO", "raw_profit"),
    ("Sharpe PPO", "sharpe"),
    ("CVaR PPO", "cvar"),
]


def _make_ppo(env, config, seed_offset=0):
    c = config.ppo
    return PPO(
        "MlpPolicy", env, verbose=0,
        learning_rate=c.learning_rate, n_steps=c.n_steps,
        batch_size=c.batch_size, n_epochs=c.n_epochs,
        gamma=c.gamma, gae_lambda=c.gae_lambda,
        clip_range=c.clip_range, ent_coef=c.ent_coef,
        vf_coef=c.vf_coef, max_grad_norm=c.max_grad_norm,
        seed=config.seed + seed_offset,
        policy_kwargs=dict(net_arch=dict(pi=list(c.net_arch), vf=list(c.net_arch))),
    )


def _env_factory(df, fcols, config, scaler, reward_mode, random_start):
    def _init():
        return TradingEnv(
            df=df, feature_cols=fcols,
            initial_balance=config.env.initial_balance,
            transaction_cost_bps=config.env.transaction_cost_bps,
            reward_mode=reward_mode,
            feature_scaler=scaler,
            random_start=random_start,
            min_episode_length=config.env.min_episode_length,
            reward_scale=config.env.reward_scale,
            vol_lookback=config.env.vol_lookback,
            cvar_lookback=config.env.cvar_lookback,
            cvar_lambda=config.env.cvar_lambda,
        )
    return _init


def _train(name, df, fcols, config, scaler, reward_mode, seed_offset):
    print(f"  Training {name} (reward={reward_mode})...")
    vec = DummyVecEnv([_env_factory(df, fcols, config, scaler, reward_mode, True)])
    model = _make_ppo(vec, config, seed_offset)
    model.learn(total_timesteps=config.ppo.total_timesteps)
    print(f"    {name} training complete.")
    return model


def _evaluate(name, model, df, fcols, config, scaler, reward_mode):
    env = TradingEnv(
        df=df, feature_cols=fcols,
        initial_balance=config.env.initial_balance,
        transaction_cost_bps=config.env.transaction_cost_bps,
        reward_mode=reward_mode,
        feature_scaler=scaler,
        random_start=False,
        reward_scale=config.env.reward_scale,
        vol_lookback=config.env.vol_lookback,
        cvar_lookback=config.env.cvar_lookback,
        cvar_lambda=config.env.cvar_lambda,
    )
    obs, _ = env.reset()
    done = False
    positions = []
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(action)
        positions.append(info["position"])

    ph = env.get_portfolio_history()
    ret = (ph[-1] / ph[0] - 1) * 100
    print(f"    {name}: ${ph[-1]:,.2f} ({ret:+.2f}%)")
    return {
        "name": name,
        "portfolio_history": ph,
        "positions": np.array(positions),
        "trades": env.trade_history,
    }


def run_rq1(splits, config, ticker="SPY"):
    print("\n" + "=" * 60)
    print("RQ1: RISK-AWARE REWARD FUNCTION COMPARISON")
    print("=" * 60)

    fcols = get_feature_columns()
    train_df = splits[ticker]["train"]
    test_df = splits[ticker]["test"]

    scaler = StandardScaler()
    scaler.fit(train_df[fcols].values)

    # Train all 3 agents
    models = {}
    for i, (name, mode) in enumerate(REWARD_MODES):
        models[mode] = _train(name, train_df, fcols, config, scaler, mode, seed_offset=i)

    # Evaluate all on test set
    print("\n  Evaluating on test set...")
    results = {}
    for i, (name, mode) in enumerate(REWARD_MODES):
        key = mode
        results[key] = _evaluate(name, models[mode], test_df, fcols, config, scaler, mode)

    # Position distribution summary
    print("\n  --- Position Distribution ---")
    for name, mode in REWARD_MODES:
        pos = results[mode]["positions"]
        print(f"  {name}: Cash={np.mean(pos == 0.0) * 100:.1f}%, "
              f"Half={np.mean(pos == 0.5) * 100:.1f}%, "
              f"Full={np.mean(pos == 1.0) * 100:.1f}%")

    # Buy & Hold benchmark
    prices = test_df["Close"].values
    bnh = config.env.initial_balance * (prices / prices[0])
    bnh_full = np.concatenate([[config.env.initial_balance], bnh])

    results["benchmark"] = {
        "name": "Buy & Hold",
        "portfolio_history": bnh_full,
        "positions": np.ones(len(prices)),
        "trades": [],
    }
    results["test_df"] = test_df

    return results
