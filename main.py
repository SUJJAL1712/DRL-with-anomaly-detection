"""
Main — RQ1: Risk-Aware Reward Function Comparison
"""
import warnings
warnings.filterwarnings("ignore")

from config import Config
from data_pipeline import run_pipeline
from rq1_reward_comparison import run_rq1
from evaluation import compare_strategies
from visualizations import generate_rq1_plots


def main():
    config = Config()
    ticker = "SPY"

    # 1. Data
    splits = run_pipeline(config)

    # 2. RQ1: Compare reward formulations
    rq1_results = run_rq1(splits, config, ticker)

    # 3. Metrics comparison
    print("\n--- RQ1 ---")
    compare_strategies({
        "Buy & Hold": rq1_results["benchmark"],
        "Raw Profit PPO": rq1_results["raw_profit"],
        "Sharpe PPO": rq1_results["sharpe"],
        "CVaR PPO": rq1_results["cvar"],
    })

    # 4. Plots
    generate_rq1_plots(rq1_results)

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
