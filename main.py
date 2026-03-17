"""
Main Runner: Deep RL with Anomaly Detection for Risk-Aware Stock Trading
=========================================================================
Executes both research questions end-to-end:
    RQ1: Anomaly-integrated DRL reward function
    RQ2: Regime-conditional policy switching
"""
import sys
import os
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")
np.random.seed(42)

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from data_pipeline import prepare_data, get_feature_columns
from anomaly_detector import fit_anomaly_detector, add_anomaly_scores
from rq1_anomaly_drl import run_rq1
from rq2_regime_switching import run_rq2
from evaluation import compare_strategies, regime_performance_breakdown
from visualizations import generate_all_plots


def main():
    t0 = time.time()
    config = Config()
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(output_dir, exist_ok=True)
    config.output_dir = output_dir
    ticker = config.data.tickers[0]  # Primary ticker for experiments

    print("=" * 60)
    print("DEEP RL + ANOMALY DETECTION FOR RISK-AWARE TRADING")
    print("=" * 60)
    print(f"Tickers: {config.data.tickers}")
    print(f"Period: {config.data.start_date} to {config.data.end_date}")
    print(f"Primary ticker: {ticker}")

    # ========================================================
    # STEP 1: DATA PIPELINE
    # ========================================================
    splits = prepare_data(config)
    feature_cols = get_feature_columns()

    # ========================================================
    # STEP 2: ANOMALY DETECTION
    # ========================================================
    print("\n" + "=" * 60)
    print("ANOMALY DETECTION MODULE")
    print("=" * 60)
    detector = fit_anomaly_detector(splits, feature_cols, config, ticker=ticker)
    splits = add_anomaly_scores(splits, detector, feature_cols, ticker=ticker)

    # ========================================================
    # STEP 3: RQ1 — ANOMALY-INTEGRATED DRL
    # ========================================================
    rq1_results = run_rq1(splits, config, ticker=ticker)

    # ========================================================
    # STEP 4: RQ2 — REGIME-CONDITIONAL POLICY SWITCHING
    # ========================================================
    rq2_results = run_rq2(splits, config, ticker=ticker)

    # ========================================================
    # STEP 5: EVALUATION
    # ========================================================
    print("\n" + "=" * 60)
    print("EVALUATION")
    print("=" * 60)

    print("\n--- RQ1 Metrics ---")
    rq1_metrics = compare_strategies({
        "Buy & Hold": rq1_results["benchmark"],
        "Baseline PPO": rq1_results["baseline"],
        "Anomaly PPO": rq1_results["anomaly"],
    })

    print("\n--- RQ2 Metrics ---")
    rq2_metrics = compare_strategies({
        "Buy & Hold": rq2_results["benchmark"],
        "Monolithic PPO": rq2_results["monolithic"],
        "Regime-Switch PPO": rq2_results["regime_switching"],
    })

    # Regime-specific breakdown for RQ2
    print("\n--- RQ2 Regime Breakdown: Regime-Switching Agent ---")
    regime_names = rq2_results["regime_detector"].regime_map
    regime_performance_breakdown(
        rq2_results["regime_switching"]["portfolio_history"],
        rq2_results["test_regime_labels"],
        regime_names=regime_names,
    )

    print("\n--- RQ2 Regime Breakdown: Monolithic Agent ---")
    regime_performance_breakdown(
        rq2_results["monolithic"]["portfolio_history"],
        rq2_results["test_regime_labels"],
        regime_names=regime_names,
    )

    # ========================================================
    # STEP 6: VISUALIZATIONS
    # ========================================================
    generate_all_plots(rq1_results, rq2_results, rq1_metrics, rq2_metrics, output_dir)

    # ========================================================
    # STEP 7: SAVE RESULTS
    # ========================================================
    print("\n" + "=" * 60)
    print("SAVING RESULTS")
    print("=" * 60)

    rq1_metrics.to_csv(os.path.join(output_dir, "rq1_metrics.csv"))
    rq2_metrics.to_csv(os.path.join(output_dir, "rq2_metrics.csv"))

    # Summary
    elapsed = time.time() - t0
    print(f"\n  Results saved to {output_dir}/")
    print(f"  Total runtime: {elapsed:.1f}s ({elapsed/60:.1f}min)")

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)

    return rq1_results, rq2_results, rq1_metrics, rq2_metrics


if __name__ == "__main__":
    main()
