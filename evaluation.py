"""
Backtesting & Evaluation Framework
Computes standard quant metrics for strategy comparison.
"""
import numpy as np
import pandas as pd


def compute_metrics(portfolio_history, risk_free_rate=0.04, trading_days=252):
    """
    Compute comprehensive trading performance metrics.

    Args:
        portfolio_history: array of portfolio values over time
        risk_free_rate: annual risk-free rate (default 4%)
        trading_days: trading days per year

    Returns:
        dict of metrics
    """
    pv = np.array(portfolio_history, dtype=np.float64)
    pv = pv[pv > 0]  # remove zeros

    if len(pv) < 2:
        return _empty_metrics()

    # Daily returns
    daily_returns = np.diff(pv) / pv[:-1]
    daily_returns = daily_returns[np.isfinite(daily_returns)]

    if len(daily_returns) < 2:
        return _empty_metrics()

    # --- Return metrics ---
    total_return = (pv[-1] / pv[0]) - 1
    n_years = len(daily_returns) / trading_days
    annual_return = (1 + total_return) ** (1 / max(n_years, 0.01)) - 1

    # --- Risk metrics ---
    daily_std = np.std(daily_returns, ddof=1)
    annual_vol = daily_std * np.sqrt(trading_days)

    # Downside deviation (for Sortino)
    downside_returns = daily_returns[daily_returns < 0]
    downside_std = np.std(downside_returns, ddof=1) if len(downside_returns) > 1 else 1e-8
    annual_downside = downside_std * np.sqrt(trading_days)

    # --- Drawdown ---
    running_max = np.maximum.accumulate(pv)
    drawdowns = (pv - running_max) / running_max
    max_drawdown = np.min(drawdowns)

    # Average drawdown
    avg_drawdown = np.mean(drawdowns[drawdowns < 0]) if np.any(drawdowns < 0) else 0

    # --- Ratios ---
    daily_rf = risk_free_rate / trading_days
    excess_returns = daily_returns - daily_rf

    sharpe = np.mean(excess_returns) / (np.std(excess_returns, ddof=1) + 1e-8) * np.sqrt(trading_days)
    sortino = (np.mean(daily_returns) - daily_rf) / (downside_std + 1e-8) * np.sqrt(trading_days)
    calmar = annual_return / (abs(max_drawdown) + 1e-8)

    # --- Tail risk ---
    var_95 = np.percentile(daily_returns, 5)  # 95% VaR
    cvar_95 = np.mean(daily_returns[daily_returns <= var_95]) if np.any(daily_returns <= var_95) else var_95

    # --- Win rate ---
    win_rate = np.mean(daily_returns > 0)
    profit_factor = abs(np.sum(daily_returns[daily_returns > 0])) / (abs(np.sum(daily_returns[daily_returns < 0])) + 1e-8)

    # --- Stability ---
    # R-squared of cumulative returns vs time (higher = more consistent)
    cum_returns = np.cumsum(daily_returns)
    if len(cum_returns) > 1:
        x = np.arange(len(cum_returns))
        correlation = np.corrcoef(x, cum_returns)[0, 1]
        stability = correlation ** 2
    else:
        stability = 0

    return {
        "Total Return (%)": total_return * 100,
        "Annual Return (%)": annual_return * 100,
        "Annual Volatility (%)": annual_vol * 100,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Calmar Ratio": calmar,
        "Max Drawdown (%)": max_drawdown * 100,
        "Avg Drawdown (%)": avg_drawdown * 100,
        "VaR 95% (daily %)": var_95 * 100,
        "CVaR 95% (daily %)": cvar_95 * 100,
        "Win Rate (%)": win_rate * 100,
        "Profit Factor": profit_factor,
        "Stability (R²)": stability,
        "# Trading Days": len(daily_returns),
    }


def _empty_metrics():
    return {k: 0.0 for k in [
        "Total Return (%)", "Annual Return (%)", "Annual Volatility (%)",
        "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio",
        "Max Drawdown (%)", "Avg Drawdown (%)",
        "VaR 95% (daily %)", "CVaR 95% (daily %)",
        "Win Rate (%)", "Profit Factor", "Stability (R²)", "# Trading Days",
    ]}


def compare_strategies(results_dict):
    """
    Compare multiple strategies side-by-side.

    Args:
        results_dict: dict of {name: {"portfolio_history": array, ...}}

    Returns:
        DataFrame with metrics as rows, strategies as columns
    """
    metrics_list = {}
    for name, result in results_dict.items():
        ph = result["portfolio_history"]
        metrics = compute_metrics(ph)
        metrics_list[name] = metrics

    df = pd.DataFrame(metrics_list)

    # Format for display
    print("\n" + "=" * 80)
    print("STRATEGY COMPARISON")
    print("=" * 80)
    print(df.to_string(float_format=lambda x: f"{x:.4f}"))
    print("=" * 80)

    return df


def regime_performance_breakdown(portfolio_history, regime_labels, regime_names=None):
    """
    Break down performance by market regime.
    """
    pv = np.array(portfolio_history)

    # Daily returns (skip first value which is initial balance)
    if len(pv) > len(regime_labels) + 1:
        pv = pv[:len(regime_labels) + 1]
    daily_returns = np.diff(pv) / pv[:-1]

    n_labels = min(len(daily_returns), len(regime_labels))
    daily_returns = daily_returns[:n_labels]
    regime_labels = regime_labels[:n_labels]

    unique_regimes = np.unique(regime_labels)
    breakdown = {}

    for r in unique_regimes:
        mask = regime_labels == r
        r_returns = daily_returns[mask]

        if len(r_returns) < 2:
            continue

        name = regime_names.get(r, f"Regime {r}") if regime_names else f"Regime {r}"
        breakdown[name] = {
            "Count (days)": int(mask.sum()),
            "Mean Return (bps)": np.mean(r_returns) * 10000,
            "Std (bps)": np.std(r_returns) * 10000,
            "Sharpe (ann.)": np.mean(r_returns) / (np.std(r_returns) + 1e-8) * np.sqrt(252),
            "Win Rate (%)": np.mean(r_returns > 0) * 100,
            "Max Loss (bps)": np.min(r_returns) * 10000,
        }

    df = pd.DataFrame(breakdown).T
    print("\n  Regime Performance Breakdown:")
    print(df.to_string(float_format=lambda x: f"{x:.2f}"))
    return df
