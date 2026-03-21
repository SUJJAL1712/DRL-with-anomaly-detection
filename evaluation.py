"""
Evaluation — risk-adjusted metrics and strategy comparison.
"""
import numpy as np
import pandas as pd


def compute_metrics(portfolio_history, risk_free_rate=0.04, trading_days=252):
    pv = np.array(portfolio_history, dtype=np.float64)
    pv = pv[pv > 0]
    if len(pv) < 2:
        return _empty()

    dr = np.diff(pv) / pv[:-1]
    dr = dr[np.isfinite(dr)]
    if len(dr) < 2:
        return _empty()

    total_ret = pv[-1] / pv[0] - 1
    n_years = len(dr) / trading_days
    ann_ret = (1 + total_ret) ** (1 / max(n_years, 0.01)) - 1

    daily_std = np.std(dr, ddof=1)
    ann_vol = daily_std * np.sqrt(trading_days)

    down = dr[dr < 0]
    down_std = np.std(down, ddof=1) if len(down) > 1 else 1e-8

    rm = np.maximum.accumulate(pv)
    dd = (pv - rm) / rm
    max_dd = np.min(dd)
    avg_dd = np.mean(dd[dd < 0]) if np.any(dd < 0) else 0.0

    rfday = risk_free_rate / trading_days
    ex = dr - rfday
    sharpe = np.mean(ex) / (np.std(ex, ddof=1) + 1e-8) * np.sqrt(trading_days)
    sortino = (np.mean(dr) - rfday) / (down_std + 1e-8) * np.sqrt(trading_days)
    calmar = ann_ret / (abs(max_dd) + 1e-8)

    var95 = np.percentile(dr, 5)
    cvar95 = np.mean(dr[dr <= var95]) if np.any(dr <= var95) else var95
    wr = np.mean(dr > 0)
    pf = abs(np.sum(dr[dr > 0])) / (abs(np.sum(dr[dr < 0])) + 1e-8)

    cum = np.cumsum(dr)
    stab = np.corrcoef(np.arange(len(cum)), cum)[0, 1] ** 2 if len(cum) > 1 else 0

    return {
        "Total Return (%)": total_ret * 100,
        "Annual Return (%)": ann_ret * 100,
        "Annual Volatility (%)": ann_vol * 100,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Calmar Ratio": calmar,
        "Max Drawdown (%)": max_dd * 100,
        "Avg Drawdown (%)": avg_dd * 100,
        "VaR 95% (daily %)": var95 * 100,
        "CVaR 95% (daily %)": cvar95 * 100,
        "Win Rate (%)": wr * 100,
        "Profit Factor": pf,
        "Stability (R²)": stab,
        "# Trading Days": float(len(dr)),
    }


def _empty():
    return {k: 0.0 for k in [
        "Total Return (%)", "Annual Return (%)", "Annual Volatility (%)",
        "Sharpe Ratio", "Sortino Ratio", "Calmar Ratio",
        "Max Drawdown (%)", "Avg Drawdown (%)",
        "VaR 95% (daily %)", "CVaR 95% (daily %)",
        "Win Rate (%)", "Profit Factor", "Stability (R²)", "# Trading Days",
    ]}


def compare_strategies(results_dict):
    rows = {}
    for name, r in results_dict.items():
        rows[name] = compute_metrics(r["portfolio_history"])
    df = pd.DataFrame(rows)
    print("\n" + "=" * 80)
    print("STRATEGY COMPARISON")
    print("=" * 80)
    print(df.to_string(float_format=lambda x: f"{x:.4f}"))
    print("=" * 80)
    return df
