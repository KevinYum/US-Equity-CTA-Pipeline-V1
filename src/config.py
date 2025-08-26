# config.py
from __future__ import annotations
import pandas as pd
import norgatedata as nd

# Universe / data source
TICKERS = ["AAPL", "NVDA", "GOOG", "MSFT", "AMZN", "TSLA", "META", "AMGN", "AXP", "BA", "CAT", "CSCO", "CVX", "DIS", "DOW", "GS", "HD", "IBM"]
SPY_TICKER = "SPY"

NORGATE_PRICE_ADJUST = nd.StockPriceAdjustmentType.TOTALRETURN
NORGATE_PADDING = nd.PaddingType.NONE
NORGATE_TS_FMT = "pandas-dataframe"

# columns
### metric features (numeric)
METRIC_FEATURES = ["roc_100", "spy_roc_100", "sma_22", "div_yield"]
### categorical features (one-hot encoded)
CATEGORICAL_FEATURES = ["ticker"]
### label column for training
LABEL_COL = "ret_next"

# Train/Test split
TRAIN_START = pd.Timestamp("2010-01-01")
TRAIN_END   = pd.Timestamp("2020-01-01")
TEST_START  = pd.Timestamp("2020-01-02")
TEST_END    = pd.Timestamp("2025-08-26")

TRAIN_WINDOW_MONTHS = 4
VAL_WINDOW_MONTHS = 1

# Regression hyperparameters
EPOCHS = 10
BATCH_SIZE = 128
L1_ALPHA = 1e-6
L2_ALPHA = 1e-4

# Artifacts
MODEL_FILE   = "output/model_saved.keras"
ENCODER_FILE = "output/encoder.json"

# Backtest trading params
MAX_LOOKBACK_BARS = 200           # loose constraint to fetch bars (make sure first backtest day has enough bars for indicators)
TARGET_WEIGHT_PER_TICKER = 0.10   # 10% equity per symbol
ENTER_THRESHOLD_RAW = 0.0005      # enter if predicted next-day return ≥ 5 bps
EXIT_THRESHOLD_RAW  = 0.0         # exit if predicted next-day return ≤ 0 bps

# Misc
DEBUG = False