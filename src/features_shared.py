# features_shared.py
from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd
import norgatedata as nd

from ta.momentum import ROCIndicator
from ta.trend import SMAIndicator

import config as CFG


# ---- OHLCV utilities ----
def ensure_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for c in df.columns:
        lc = c.lower()
        if lc.startswith("open"):   mapping[c] = "Open"
        elif lc.startswith("high"): mapping[c] = "High"
        elif lc.startswith("low"):  mapping[c] = "Low"
        elif lc.startswith("close"):mapping[c] = "Close"
        elif lc.startswith("volume"):mapping[c] = "Volume"
    if mapping:
        df = df.rename(columns=mapping)
    if "Date" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
    if "Close" in df.columns:
        df = df[pd.notna(df["Close"])]
    return df


def fetch_prices(symbol: str) -> pd.DataFrame:
    df = nd.price_timeseries(
        symbol,
        stock_price_adjustment_setting=CFG.NORGATE_PRICE_ADJUST,
        padding_setting=CFG.NORGATE_PADDING,
        timeseriesformat=CFG.NORGATE_TS_FMT,
    )
    return ensure_ohlcv(df)


# ---- Shared feature builder ----
def compute_features(
    df: pd.DataFrame,
    spy_df: pd.DataFrame,
    ticker: str,
    include_label: bool = False,
) -> pd.DataFrame:
    """
    Hard-coded features to avoid train/serve skew.

    Numeric features:
      - roc_100
      - spy_roc_100 (aligned to df.index, forward-filled)
      - sma_22
      - div_yield

    Categorical:
      - ticker

    Label (if include_label=True):
      - {CFG.LABEL_COL} = next-day simple return

    Returns a DataFrame aligned to df.index with required columns.
    """
    out = df.copy()

    # Stock features
    out["roc_100"] = ROCIndicator(close=out["Close"], window=100).roc()
    out["sma_22"]  = SMAIndicator(close=out["Close"], window=22).sma_indicator()

    # SPY context feature
    spy_roc_100 = ROCIndicator(close=spy_df["Close"], window=100).roc()
    out["spy_roc_100"] = spy_roc_100.reindex(out.index)

    # Dividend yield (unitless, from Norgate)
    dy = nd.dividend_yield_timeseries(
        ticker, timeseriesformat=CFG.NORGATE_TS_FMT, padding_setting=CFG.NORGATE_PADDING
    )
    if isinstance(dy, pd.DataFrame):
        cands = [c for c in dy.columns if pd.api.types.is_numeric_dtype(dy[c])]
        series = dy[cands[0]] if cands else dy.iloc[:, 0]
    else:
        series = dy
    out["div_yield"] = series.reindex(out.index)

    # Categorical
    out["ticker"] = ticker

    # Optional label
    if include_label:
        out[CFG.LABEL_COL] = out["Close"].pct_change().shift(-1)
        out = out.dropna(subset=CFG.METRIC_FEATURES + CFG.CATEGORICAL_FEATURES + [CFG.LABEL_COL])
    else:
        out = out.dropna(subset=CFG.METRIC_FEATURES + CFG.CATEGORICAL_FEATURES)

    return out