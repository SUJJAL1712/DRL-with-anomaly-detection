"""
Visualizations — portfolio curves, position distributions, drawdowns.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def _save(fig, name):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {path}")


def plot_portfolio_curves(results_dict, title, filename):
    fig, ax = plt.subplots(figsize=(12, 5))
    for key, r in results_dict.items():
        ph = r["portfolio_history"]
        ax.plot(ph / ph[0] * 100 - 100, label=r["name"], linewidth=1.5)
    ax.set_title(title)
    ax.set_xlabel("Trading Day")
    ax.set_ylabel("Cumulative Return (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="black", linewidth=0.5)
    _save(fig, filename)


def plot_position_distribution(results_dict, title, filename):
    agents = {k: v for k, v in results_dict.items()
              if "positions" in v and k != "benchmark"}
    n = len(agents)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (key, r) in zip(axes, agents.items()):
        pos = r["positions"]
        labels = ["Cash (0%)", "Half (50%)", "Full (100%)"]
        counts = [np.mean(pos == 0.0), np.mean(pos == 0.5), np.mean(pos == 1.0)]
        bars = ax.bar(labels, [c * 100 for c in counts], color=["#e74c3c", "#f39c12", "#2ecc71"])
        ax.set_title(r["name"])
        ax.set_ylabel("% of Days")
        ax.set_ylim(0, 105)
        for bar, c in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f"{c * 100:.1f}%", ha="center", fontsize=9)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    _save(fig, filename)


def plot_drawdown(results_dict, title, filename):
    fig, ax = plt.subplots(figsize=(12, 4))
    for key, r in results_dict.items():
        ph = np.array(r["portfolio_history"])
        rm = np.maximum.accumulate(ph)
        dd = (ph - rm) / rm * 100
        ax.plot(dd, label=r["name"], linewidth=1.2)
    ax.set_title(title)
    ax.set_xlabel("Trading Day")
    ax.set_ylabel("Drawdown (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _save(fig, filename)


def generate_rq1_plots(rq1_results):
    print("\n  Generating RQ1 plots...")
    plot_dict = {k: v for k, v in rq1_results.items() if k != "test_df"}
    plot_portfolio_curves(plot_dict, "RQ1: Portfolio Curves — Reward Comparison", "rq1_portfolio.png")
    plot_position_distribution(plot_dict, "RQ1: Position Distribution", "rq1_positions.png")
    plot_drawdown(plot_dict, "RQ1: Drawdowns", "rq1_drawdown.png")
