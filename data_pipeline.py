"""
Data Pipeline: Download, feature engineering, train/val/test split
"""
import hashlib
import os
import numpy as np
import pandas as pd
import yfinance as yf
import ta
import time
import warnings
warnings.filterwarnings("ignore")


def _market_cache_path(tickers, start_date, end_date, cache_dir):
    tickers_norm = [t.upper().strip() for t in tickers]
    key_raw = f"{','.join(sorted(tickers_norm))}|{start_date}|{end_date}"
    key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:16]
    return os.path.join(cache_dir, f"yf_{key}.pkl")


def _extract_ticker_frame(batch_df, ticker, expected_cols):
    if batch_df is None or len(batch_df) == 0:
        return None

    # yfinance returns different column layouts depending on ticker count/grouping.
    if isinstance(batch_df.columns, pd.MultiIndex):
        level0 = set(batch_df.columns.get_level_values(0))
        level1 = set(batch_df.columns.get_level_values(1))
        if ticker in level0:
            tdf = batch_df[ticker].copy()
        elif ticker in level1:
            tdf = batch_df.xs(ticker, axis=1, level=1).copy()
        else:
            return None
    else:
        tdf = batch_df.copy()

    missing = [c for c in expected_cols if c not in tdf.columns]
    if missing:
        return None

    tdf = tdf[expected_cols].copy()
    tdf.dropna(inplace=True)
    if len(tdf) == 0:
        return None
    return tdf


def _print_data_summary(all_data):
    for ticker, df in all_data.items():
        print(f"  Downloaded {ticker}: {len(df)} rows ({df.index[0].date()} to {df.index[-1].date()})")


def download_data(tickers, start_date, end_date, max_retries=4, cache_dir=None):
    """Download OHLCV data in one batch call with local disk cache."""
    tickers = [t.upper().strip() for t in tickers]
    expected_cols = ["Open", "High", "Low", "Close", "Volume"]

    if cache_dir is None:
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "market_data")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = _market_cache_path(tickers, start_date, end_date, cache_dir)

    if os.path.exists(cache_path):
        try:
            payload = pd.read_pickle(cache_path)
            all_data = payload.get("data", {})
            if isinstance(all_data, dict) and all(t in all_data for t in tickers):
                print(f"  Loaded cached market data: {cache_path}")
                _print_data_summary(all_data)
                return all_data
            print("  Cache file is incomplete for requested tickers. Re-downloading.")
        except Exception as e:
            print(f"  Cache read failed ({e}). Re-downloading.")

    batch_df = None
    for attempt in range(1, max_retries + 1):
        try:
            # Single batched request for all tickers to reduce call volume to Yahoo.
            batch_df = yf.download(
                tickers=tickers,
                start=start_date,
                end=end_date,
                progress=False,
                group_by="ticker",
                auto_adjust=False,
                threads=False,
            )
            if batch_df is not None and len(batch_df) > 0:
                break
        except Exception as e:
            print(f"  Batch attempt {attempt}/{max_retries} failed: {e}")

        if attempt < max_retries:
            wait = 30 * (2 ** (attempt - 1))
            print(f"  Empty/rate-limited response. Waiting {wait}s before retry ({attempt}/{max_retries})...")
            time.sleep(wait)

    if batch_df is None or len(batch_df) == 0:
        raise RuntimeError(
            "Failed to download market data in batch mode after retries. "
            "Yahoo may be rate-limiting this IP/session."
        )

    all_data = {}
    for ticker in tickers:
        tdf = _extract_ticker_frame(batch_df, ticker, expected_cols)
        if tdf is None:
            print(f"  WARNING: {ticker} missing/empty in batched response. Skipping.")
            continue
        all_data[ticker] = tdf

    if len(all_data) == 0:
        raise RuntimeError(
            "Batch download returned no usable ticker data. "
            "Check network access and Yahoo rate limits."
        )

    payload = {
        "created_utc": pd.Timestamp.utcnow().isoformat(),
        "tickers": tickers,
        "start_date": start_date,
        "end_date": end_date,
        "data": all_data,
    }
    pd.to_pickle(payload, cache_path)
    print(f"  Cached market data: {cache_path}")
    _print_data_summary(all_data)
    return all_data


def add_technical_features(df):
    """Add technical indicators as features."""
    df = df.copy()

    # Returns
    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
    df["return_5d"] = df["Close"].pct_change(5)
    df["return_20d"] = df["Close"].pct_change(20)

    # Volatility
    df["volatility_10d"] = df["log_return"].rolling(10).std()
    df["volatility_30d"] = df["log_return"].rolling(30).std()
    df["vol_ratio"] = df["volatility_10d"] / (df["volatility_30d"] + 1e-8)

    # Moving averages
    df["sma_10"] = df["Close"].rolling(10).mean()
    df["sma_50"] = df["Close"].rolling(50).mean()
    df["ema_12"] = df["Close"].ewm(span=12).mean()
    df["ema_26"] = df["Close"].ewm(span=26).mean()
    df["ma_crossover"] = (df["sma_10"] - df["sma_50"]) / df["Close"]

    # RSI
    df["rsi_14"] = ta.momentum.RSIIndicator(df["Close"], window=14).rsi()

    # MACD
    macd = ta.trend.MACD(df["Close"])
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"] = macd.macd_diff()

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(df["Close"], window=20, window_dev=2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["Close"]
    df["bb_pct"] = (df["Close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-8)

    # ATR
    df["atr_14"] = ta.volatility.AverageTrueRange(df["High"], df["Low"], df["Close"], window=14).average_true_range()

    # Volume features
    df["volume_sma_20"] = df["Volume"].rolling(20).mean()
    df["volume_ratio"] = df["Volume"] / (df["volume_sma_20"] + 1e-8)

    # OBV
    df["obv"] = ta.volume.OnBalanceVolumeIndicator(df["Close"], df["Volume"]).on_balance_volume()
    df["obv_norm"] = df["obv"] / (df["obv"].rolling(20).std() + 1e-8)

    # Price distance from SMA
    df["dist_sma50"] = (df["Close"] - df["sma_50"]) / df["Close"]

    df.dropna(inplace=True)
    return df


def get_feature_columns():
    """Return the list of feature column names used for modeling."""
    return [
        "log_return", "return_5d", "return_20d",
        "volatility_10d", "volatility_30d", "vol_ratio",
        "ma_crossover", "rsi_14",
        "macd", "macd_signal", "macd_hist",
        "bb_width", "bb_pct",
        "atr_14", "volume_ratio", "obv_norm", "dist_sma50"
    ]


def split_data(df, train_ratio=0.7, val_ratio=0.15):
    """Time-series split (no shuffling)."""
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()

    print(f"  Split: Train={len(train)}, Val={len(val)}, Test={len(test)}")
    return train, val, test


def prepare_data(config):
    """Full data preparation pipeline."""
    print("=" * 60)
    print("DATA PIPELINE")
    print("=" * 60)

    print("\n[1] Downloading market data...")
    raw_data = download_data(config.data.tickers, config.data.start_date, config.data.end_date)

    print("\n[2] Engineering features...")
    processed_data = {}
    for ticker, df in raw_data.items():
        processed = add_technical_features(df)
        print(f"  {ticker}: {len(processed)} rows, {len(get_feature_columns())} features")
        processed_data[ticker] = processed

    print("\n[3] Splitting data...")
    splits = {}
    for ticker, df in processed_data.items():
        print(f"  {ticker}:")
        train, val, test = split_data(df, config.data.train_ratio, config.data.val_ratio)
        splits[ticker] = {"train": train, "val": val, "test": test, "full": df}

    return splits


if __name__ == "__main__":
    from config import Config
    cfg = Config()
    splits = prepare_data(cfg)
