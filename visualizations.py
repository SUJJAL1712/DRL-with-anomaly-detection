"""
Visualization Module: Charts for RQ1, RQ2, and combined reporting.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
import os

sns.set_theme(style="whitegrid", font_scale=1.1)
COLORS = {
    "baseline": "#2196F3",
    "anomaly": "#E91E63",
    "benchmark": "#9E9E9E",
    "regime_switch": "#4CAF50",
    "monolithic": "#FF9800",
    "regime_0": "#43A047",
    "regime_1": "#1E88E5",
    "regime_2": "#E53935",
}


def save_fig(fig, path, dpi=150):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    Saved: {path}")


# ============================================================
# RQ1 VISUALIZATIONS
# ============================================================
def plot_rq1_portfolio(rq1_results, test_df, output_dir):
    """Portfolio value comparison for RQ1."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), gridspec_kw={"height_ratios": [3, 1, 1]})

    dates = test_df.index[:len(rq1_results["baseline"]["portfolio_history"])]

    for key, color, label in [
        ("benchmark", COLORS["benchmark"], "Buy & Hold"),
        ("baseline", COLORS["baseline"], "Baseline PPO"),
        ("anomaly", COLORS["anomaly"], "Anomaly-Integrated PPO"),
    ]:
        ph = rq1_results[key]["portfolio_history"]
        n = min(len(dates), len(ph))
        axes[0].plot(dates[:n], ph[:n] / ph[0], color=color, label=label, linewidth=2)

    axes[0].set_title("RQ1: Portfolio Performance — Anomaly-Integrated vs Baseline DRL", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("Normalized Portfolio Value")
    axes[0].legend(loc="upper left", framealpha=0.9)
    axes[0].axhline(y=1.0, color="black", linestyle="--", alpha=0.3)

    # Anomaly scores on test data
    if "anomaly_score" in test_df.columns:
        scores = test_df["anomaly_score"].values
        n = min(len(dates), len(scores))
        axes[1].fill_between(dates[:n], 0, scores[:n], alpha=0.6, color="#FF5722", label="Anomaly Score")
        axes[1].axhline(y=0.7, color="red", linestyle="--", alpha=0.7, label="Threshold (0.7)")
        axes[1].set_ylabel("Anomaly Score")
        axes[1].set_ylim(0, 1.1)
        axes[1].legend(loc="upper right", fontsize=9)

    # Position comparison
    for key, color, label in [
        ("baseline", COLORS["baseline"], "Baseline"),
        ("anomaly", COLORS["anomaly"], "Anomaly-Integrated"),
    ]:
        pos = rq1_results[key]["positions"]
        n = min(len(dates) - 1, len(pos))
        axes[2].plot(dates[:n], pos[:n], color=color, label=label, alpha=0.7, linewidth=1)

    axes[2].set_ylabel("Position")
    axes[2].set_ylim(-1.2, 1.2)
    axes[2].legend(loc="upper right", fontsize=9)
    axes[2].set_xlabel("Date")

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))

    fig.autofmt_xdate()
    plt.tight_layout()
    save_fig(fig, os.path.join(output_dir, "rq1_portfolio_comparison.png"))


def plot_rq1_drawdown(rq1_results, test_df, output_dir):
    """Drawdown comparison for RQ1."""
    fig, ax = plt.subplots(figsize=(14, 5))

    dates = test_df.index

    for key, color, label in [
        ("benchmark", COLORS["benchmark"], "Buy & Hold"),
        ("baseline", COLORS["baseline"], "Baseline PPO"),
        ("anomaly", COLORS["anomaly"], "Anomaly-Integrated PPO"),
    ]:
        ph = rq1_results[key]["portfolio_history"]
        running_max = np.maximum.accumulate(ph)
        drawdown = (ph - running_max) / running_max * 100
        n = min(len(dates), len(drawdown))
        ax.fill_between(dates[:n], 0, drawdown[:n], alpha=0.3, color=color, label=label)
        ax.plot(dates[:n], drawdown[:n], color=color, linewidth=1, alpha=0.8)

    ax.set_title("RQ1: Drawdown Comparison", fontsize=14, fontweight="bold")
    ax.set_ylabel("Drawdown (%)")
    ax.set_xlabel("Date")
    ax.legend(loc="lower left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()
    save_fig(fig, os.path.join(output_dir, "rq1_drawdown.png"))


# ============================================================
# RQ2 VISUALIZATIONS
# ============================================================
def plot_rq2_portfolio(rq2_results, test_df, output_dir):
    """Portfolio value comparison for RQ2."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), gridspec_kw={"height_ratios": [3, 1, 1]})

    dates = test_df.index

    for key, color, label in [
        ("benchmark", COLORS["benchmark"], "Buy & Hold"),
        ("monolithic", COLORS["monolithic"], "Monolithic PPO"),
        ("regime_switching", COLORS["regime_switch"], "Regime-Switching PPO"),
    ]:
        ph = rq2_results[key]["portfolio_history"]
        n = min(len(dates), len(ph))
        axes[0].plot(dates[:n], ph[:n] / ph[0], color=color, label=label, linewidth=2)

    axes[0].set_title("RQ2: Portfolio Performance — Regime-Switching vs Monolithic DRL", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("Normalized Portfolio Value")
    axes[0].legend(loc="upper left", framealpha=0.9)
    axes[0].axhline(y=1.0, color="black", linestyle="--", alpha=0.3)

    # Regime shading
    regime_labels = rq2_results["test_regime_labels"]
    regime_names = rq2_results["regime_detector"].regime_map
    n = min(len(dates), len(regime_labels))

    regime_colors = [COLORS["regime_0"], COLORS["regime_1"], COLORS["regime_2"]]
    for r in range(3):
        mask = regime_labels[:n] == r
        if mask.any():
            name = regime_names.get(r, f"Regime {r}")
            axes[1].fill_between(
                dates[:n], 0, 1,
                where=mask,
                alpha=0.5,
                color=regime_colors[r],
                label=name,
                transform=axes[1].get_xaxis_transform(),
            )
    axes[1].set_ylabel("Regime")
    axes[1].set_yticks([])
    axes[1].legend(loc="upper right", fontsize=9, ncol=3)

    # Position comparison
    for key, color, label in [
        ("monolithic", COLORS["monolithic"], "Monolithic"),
        ("regime_switching", COLORS["regime_switch"], "Regime-Switching"),
    ]:
        pos = rq2_results[key]["positions"]
        n = min(len(dates) - 1, len(pos))
        axes[2].plot(dates[:n], pos[:n], color=color, label=label, alpha=0.7, linewidth=1)

    axes[2].set_ylabel("Position")
    axes[2].set_ylim(-1.2, 1.2)
    axes[2].legend(loc="upper right", fontsize=9)
    axes[2].set_xlabel("Date")

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))

    fig.autofmt_xdate()
    plt.tight_layout()
    save_fig(fig, os.path.join(output_dir, "rq2_portfolio_comparison.png"))


def plot_rq2_regime_breakdown(rq2_results, output_dir):
    """Bar chart showing per-regime Sharpe for each strategy."""
    from evaluation import regime_performance_breakdown

    regime_labels = rq2_results["test_regime_labels"]
    regime_names = rq2_results["regime_detector"].regime_map

    strategies = {
        "Regime-Switching": rq2_results["regime_switching"],
        "Monolithic": rq2_results["monolithic"],
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for idx, (strat_name, result) in enumerate(strategies.items()):
        ph = result["portfolio_history"]
        pv = np.array(ph)
        daily_returns = np.diff(pv) / pv[:-1]

        n_labels = min(len(daily_returns), len(regime_labels))
        dr = daily_returns[:n_labels]
        rl = regime_labels[:n_labels]

        regime_sharpes = []
        regime_names_list = []
        colors = []
        for r in sorted(np.unique(rl)):
            mask = rl == r
            r_rets = dr[mask]
            if len(r_rets) > 1:
                sharpe = np.mean(r_rets) / (np.std(r_rets) + 1e-8) * np.sqrt(252)
                regime_sharpes.append(sharpe)
                regime_names_list.append(regime_names.get(r, f"Regime {r}"))
                colors.append([COLORS["regime_0"], COLORS["regime_1"], COLORS["regime_2"]][r])

        bars = axes[idx].bar(regime_names_list, regime_sharpes, color=colors, edgecolor="white", linewidth=1.5)
        axes[idx].set_title(f"{strat_name}", fontsize=13, fontweight="bold")
        axes[idx].set_ylabel("Annualized Sharpe Ratio")
        axes[idx].axhline(y=0, color="black", linestyle="-", alpha=0.3)

        for bar, val in zip(bars, regime_sharpes):
            axes[idx].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                          f"{val:.2f}", ha="center", fontsize=11, fontweight="bold")

    fig.suptitle("RQ2: Per-Regime Sharpe Ratio Comparison", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, os.path.join(output_dir, "rq2_regime_sharpe_breakdown.png"))


# ============================================================
# COMBINED METRICS TABLE
# ============================================================
def plot_metrics_table(metrics_df, title, output_dir, filename):
    """Render metrics comparison as a styled table image."""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis("off")

    # Format values
    formatted = metrics_df.copy()
    for col in formatted.columns:
        formatted[col] = formatted[col].apply(lambda x: f"{x:.4f}" if isinstance(x, float) else str(x))

    table = ax.table(
        cellText=formatted.values,
        rowLabels=formatted.index,
        colLabels=formatted.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # Style header
    for j, col in enumerate(formatted.columns):
        cell = table[0, j]
        cell.set_facecolor("#1565C0")
        cell.set_text_props(color="white", fontweight="bold")

    # Style row labels
    for i in range(len(formatted.index)):
        cell = table[i + 1, -1]
        cell.set_facecolor("#E3F2FD")
        cell.set_text_props(fontweight="bold")

    # Alternating row colors
    for i in range(len(formatted.index)):
        for j in range(len(formatted.columns)):
            cell = table[i + 1, j]
            if i % 2 == 0:
                cell.set_facecolor("#F5F5F5")
            else:
                cell.set_facecolor("white")

    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()
    save_fig(fig, os.path.join(output_dir, filename))


# ============================================================
# ANOMALY DETECTION VISUALIZATION
# ============================================================
def plot_anomaly_detection(test_df, output_dir):
    """Visualize anomaly scores overlaid on price."""
    if "anomaly_score" not in test_df.columns:
        return

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [2, 1]})

    dates = test_df.index
    prices = test_df["Close"].values
    scores = test_df["anomaly_score"].values

    # Price with anomaly highlighting
    axes[0].plot(dates, prices, color="#333333", linewidth=1.5, label="Close Price")
    anomaly_mask = scores > 0.7
    if anomaly_mask.any():
        axes[0].scatter(dates[anomaly_mask], prices[anomaly_mask],
                       color="red", s=20, alpha=0.7, label="Anomaly Detected", zorder=5)
    axes[0].set_title("Anomaly Detection on Test Period", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("Price ($)")
    axes[0].legend()

    # Score heatmap
    axes[1].fill_between(dates, 0, scores, alpha=0.6, color="#FF5722")
    axes[1].axhline(y=0.7, color="red", linestyle="--", linewidth=1.5, label="Threshold")
    axes[1].set_ylabel("Anomaly Score")
    axes[1].set_xlabel("Date")
    axes[1].set_ylim(0, 1.1)
    axes[1].legend()

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.autofmt_xdate()
    plt.tight_layout()
    save_fig(fig, os.path.join(output_dir, "anomaly_detection_test.png"))


def generate_all_plots(rq1_results, rq2_results, rq1_metrics, rq2_metrics, output_dir):
    """Generate all visualization plots."""
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    print("\n  [RQ1 Plots]")
    plot_rq1_portfolio(rq1_results, rq1_results["test_df"], output_dir)
    plot_rq1_drawdown(rq1_results, rq1_results["test_df"], output_dir)
    plot_anomaly_detection(rq1_results["test_df"], output_dir)
    plot_metrics_table(rq1_metrics, "RQ1: Strategy Metrics Comparison", output_dir, "rq1_metrics_table.png")

    print("\n  [RQ2 Plots]")
    plot_rq2_portfolio(rq2_results, rq2_results["test_df"], output_dir)
    plot_rq2_regime_breakdown(rq2_results, output_dir)
    plot_metrics_table(rq2_metrics, "RQ2: Strategy Metrics Comparison", output_dir, "rq2_metrics_table.png")

    print(f"\n  All plots saved to {output_dir}/")
