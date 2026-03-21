"""
Data Pipeline — download, feature engineering, train/val/test split.
"""
import os
import hashlib
import numpy as np
import pandas as pd
import yfinance as yf

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")


def _cache_path(ticker, start, end):
    key = hashlib.md5(f"{ticker}_{start}_{end}".encode()).hexdigest()[:10]
    return os.path.join(CACHE_DIR, f"{ticker}_{key}.parquet")


def download_data(ticker, start, end):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = _cache_path(ticker, start, end)
    if os.path.exists(path):
        return pd.read_parquet(path)
    df = yf.download(ticker, start=start, end=end, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.to_parquet(path)
    return df


def add_features(df):
    d = df.copy()
    c, v = d["Close"], d["Volume"]

    d["log_return"] = np.log(c / c.shift(1))
    d["return_5d"] = c.pct_change(5)
    d["return_20d"] = c.pct_change(20)

    d["volatility_10d"] = d["log_return"].rolling(10).std()
    d["volatility_30d"] = d["log_return"].rolling(30).std()
    d["vol_ratio"] = d["volatility_10d"] / (d["volatility_30d"] + 1e-8)

    d["ma_crossover"] = (c.rolling(10).mean() / c.rolling(50).mean()) - 1

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi_14"] = 100 - 100 / (1 + gain / (loss + 1e-8))

    ema12 = c.ewm(span=12).mean()
    ema26 = c.ewm(span=26).mean()
    d["macd"] = ema12 - ema26
    d["macd_signal"] = d["macd"].ewm(span=9).mean()
    d["macd_hist"] = d["macd"] - d["macd_signal"]

    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    d["bb_width"] = (2 * std20) / (sma20 + 1e-8)
    d["bb_pct"] = (c - (sma20 - 2 * std20)) / (4 * std20 + 1e-8)

    hl = df["High"] - df["Low"]
    hc = (df["High"] - c.shift(1)).abs()
    lc = (df["Low"] - c.shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    d["atr_14"] = tr.rolling(14).mean() / (c + 1e-8)

    d["volume_ratio"] = v / (v.rolling(20).mean() + 1)
    d["obv_norm"] = (v * np.sign(c.diff())).cumsum()
    d["obv_norm"] = (d["obv_norm"] - d["obv_norm"].rolling(50).mean()) / \
                    (d["obv_norm"].rolling(50).std() + 1e-8)

    d["dist_sma50"] = (c / c.rolling(50).mean()) - 1

    d.dropna(inplace=True)
    return d


def get_feature_columns():
    return [
        "log_return", "return_5d", "return_20d",
        "volatility_10d", "volatility_30d", "vol_ratio",
        "ma_crossover", "rsi_14",
        "macd", "macd_signal", "macd_hist",
        "bb_width", "bb_pct", "atr_14",
        "volume_ratio", "obv_norm", "dist_sma50",
    ]


def split_data(df, train_ratio=0.70, val_ratio=0.15):
    n = len(df)
    t1 = int(n * train_ratio)
    t2 = int(n * (train_ratio + val_ratio))
    return df.iloc[:t1].copy(), df.iloc[t1:t2].copy(), df.iloc[t2:].copy()


def run_pipeline(config):
    print("=" * 60)
    print("DATA PIPELINE")
    print("=" * 60)
    splits = {}
    for ticker in config.data.tickers:
        print(f"\n  [{ticker}] Downloading...")
        raw = download_data(ticker, config.data.start_date, config.data.end_date)
        print(f"    Raw: {len(raw)} rows")
        df = add_features(raw)
        print(f"    After features: {len(df)} rows")
        train, val, test = split_data(df, config.data.train_ratio, config.data.val_ratio)
        print(f"    Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
        splits[ticker] = {"train": train, "val": val, "test": test, "full": df}
    return splits
