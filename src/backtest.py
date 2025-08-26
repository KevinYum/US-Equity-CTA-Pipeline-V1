# backtest.py
from __future__ import annotations

from loguru import logger
import numpy as np
import pandas as pd
import backtrader as bt
from tensorflow import keras

from encoder import Encoder
import config as CFG
from features_shared import fetch_prices, compute_features
from logger import setup_logger


def build_test_frames() -> dict[str, pd.DataFrame]:
    """Build aligned test frames with gap validation."""
    lookback_start = CFG.TEST_START - pd.DateOffset(days=int(CFG.MAX_LOOKBACK_BARS * 2))

    # Fetch and process all symbol data
    spy_full = fetch_prices(CFG.SPY_TICKER)
    spy_subset = spy_full.loc[spy_full.index <= CFG.TEST_END].copy()
    
    raw_feats_by_sym = {}
    for sym in CFG.TICKERS:
        px_full = fetch_prices(sym)
        # Need lookback for technical indicators (100-day ROC, 22-day SMA)
        px_sub = px_full.loc[(px_full.index >= lookback_start) & (px_full.index <= CFG.TEST_END)].copy()
        feats_all = compute_features(px_sub, spy_subset, sym, include_label=False)
        # Filter to test period after computing features
        feats_test = feats_all.loc[(feats_all.index >= CFG.TEST_START) & (feats_all.index <= CFG.TEST_END)].copy()
        raw_feats_by_sym[sym] = feats_test
        logger.info(f"Built test frame for {sym}: {len(feats_test)} rows")

    # Create master calendar from all available dates
    all_dates = set()
    for feats in raw_feats_by_sym.values():
        all_dates.update(feats.index)
    
    master_calendar = sorted([d for d in all_dates if CFG.TEST_START <= d <= CFG.TEST_END])
    logger.info(f"Master calendar: {len(master_calendar)} trading days")

    # Validate gaps and align to master calendar
    aligned_feats_by_sym = {}
    for sym, feats in raw_feats_by_sym.items():
        if len(feats) > 0:
            symbol_dates = sorted(feats.index)
            
            # Check for gaps at start
            if symbol_dates[0] > CFG.TEST_START:
                raise ValueError(f"Gap at start for {sym}: missing data from {CFG.TEST_START.date()}")
            
            # Check for gaps in middle - symbol dates should be subset of master calendar
            master_idx = 0
            for symbol_date in symbol_dates:
                # Find this date in master calendar
                while master_idx < len(master_calendar) and master_calendar[master_idx] != symbol_date:
                    master_idx += 1
                
                if master_idx >= len(master_calendar):
                    raise ValueError(f"Gap detected for {sym}: {symbol_date.date()} not found in master calendar")
                
                master_idx += 1
            
            logger.info(f"{sym}: data from {symbol_dates[0].date()} to {symbol_dates[-1].date()}")

        # Align to master calendar (NaN for missing dates = no signals)
        aligned_feats = feats.reindex(master_calendar)
        aligned_feats_by_sym[sym] = aligned_feats
        logger.info(f"preview for {sym}'s features:\n{aligned_feats_by_sym[sym].tail(5)}")

    return aligned_feats_by_sym


class PandasDataWithFeatures(bt.feeds.PandasData):
    """Expose metric features to Backtrader."""
    lines = tuple(CFG.METRIC_FEATURES)
    params = (
        ("datetime", None),
        ("open", "open"), ("high", "high"), ("low", "low"), 
        ("close", "close"), ("volume", "volume"), ("openinterest", -1)
    ) + tuple((feat, -1) for feat in CFG.METRIC_FEATURES)


class PortfolioModelStrategy(bt.Strategy):
    params = dict(
        target_weight=CFG.TARGET_WEIGHT_PER_TICKER,
        enter_thresh_raw=CFG.ENTER_THRESHOLD_RAW,
        exit_thresh_raw=CFG.EXIT_THRESHOLD_RAW,
        debug=CFG.DEBUG,
        preds_by_ticker=None,
    )

    def __init__(self):
        self.pending = {d: None for d in self.datas}
        self.preds_by_ticker = self.p.preds_by_ticker or {}

    def log(self, txt, d=None, level="DEBUG"):
        data = d or self.datas[0]
        dt = bt.num2date(data.datetime[0])
        logger.log(level, f"{dt:%Y-%m-%d} {txt}")

    def _pred_for_current_row(self, d) -> float:
        sym = getattr(d, "_name", "UNK")
        preds = self.preds_by_ticker.get(sym)
        if preds is None or len(d) == 0:
            return float("nan")
        
        idx = len(d) - 1
        if 0 <= idx < preds.shape[0]:
            pred_val = preds[idx]
            if np.isnan(pred_val):
                if self.p.debug:
                    dt = bt.num2date(d.datetime[0])
                    logger.debug(f"[STRAT] {sym} {dt:%Y-%m-%d}: NO DATA")
                return float("nan")
            return float(pred_val)
        return float("nan")

    def next(self):
        for d in self.datas:
            if self.pending[d]:
                continue

            yhat_raw = self._pred_for_current_row(d)
            if np.isnan(yhat_raw):
                continue

            self.log(f"pred_ret_raw={yhat_raw:.6f} close={d.close[0]:.2f}", d=d)
            pos = self.getposition(d)

            # Entry/Exit logic
            if pos.size == 0 and yhat_raw >= self.p.enter_thresh_raw:
                target_val = self.broker.getvalue() * self.p.target_weight
                self.log(f"BUY target_value={target_val:.2f} @ {d.close[0]:.2f}", d=d)
                self.pending[d] = self.order_target_value(data=d, target=target_val)
            elif pos.size != 0 and yhat_raw <= self.p.exit_thresh_raw:
                self.log(f"SELL to target_value=0 @ {d.close[0]:.2f}", d=d)
                self.pending[d] = self.order_target_value(data=d, target=0.0)

        if len(self) % 50 == 0:
            self.log(f"Portfolio Value: {self.broker.getvalue():.2f}", level="INFO")

    def notify_order(self, order):
        d = order.data
        if order.status in (order.Submitted, order.Accepted):
            return
        if order.status == order.Completed:
            side = "BUY" if order.isbuy() else "SELL"
            self.log(f"{side} EXECUTED, Price: {order.executed.price:.2f}, Value: {order.executed.value:.2f}", d=d)
        elif order.status in (order.Canceled, order.Margin, order.Rejected):
            self.log("Order Canceled/Margin/Rejected", d=d)
        self.pending[d] = None

    def notify_trade(self, trade):
        if trade.isclosed:
            self.log(f"TRADE P&L GROSS {trade.pnl:.2f} NET {trade.pnlcomm:.2f}", d=trade.data)


if __name__ == "__main__":
    setup_logger(file_name="backtest.log", stdout_log_level="INFO", file_log_level="DEBUG")

    # Build aligned test frames
    feats_by_sym = build_test_frames()
    
    # Validate alignment
    lengths = {sym: len(feats) for sym, feats in feats_by_sym.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"Alignment failed! Different lengths: {lengths}")
    
    aligned_length = list(lengths.values())[0]
    logger.info(f"All symbols aligned to {aligned_length} trading days")

    # Load model and encoder
    logger.info("Loading model & encoder...")
    model = keras.models.load_model(CFG.MODEL_FILE)
    encoder: Encoder = Encoder.load(CFG.ENCODER_FILE)
    encoder.debug = bool(CFG.DEBUG)

    # Generate predictions
    logger.info("Generating predictions...")
    preds_by_ticker = {}
    cat_cols = encoder.categorical_features or []

    for sym, feats in feats_by_sym.items():
        feats = feats.copy()
        for c in cat_cols:
            if c not in feats.columns:
                feats[c] = sym

        X = encoder.transform_df(feats)
        y = model.predict(X, verbose=0).flatten()
        
        if encoder.y_mean_ is not None and encoder.y_std_ is not None:
            y = encoder.y_from_std(y)
        
        preds_by_ticker[sym] = y.astype(float)
        
        # Log gap info
        nan_count = np.isnan(y).sum()
        if nan_count > 0:
            logger.info(f"{sym}: {nan_count}/{len(y)} NaN predictions (data gaps)")
        else:
            logger.info(f"{sym}: {len(y)}/{len(y)} valid predictions")

    # Build and run backtest
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(100000.0)

    for sym, feats in feats_by_sym.items():
        bt_df = feats.rename(columns={
            "Open": "open", "High": "high", "Low": "low", 
            "Close": "close", "Volume": "volume"
        })
        datafeed = PandasDataWithFeatures(
            dataname=bt_df,
        )
        cerebro.adddata(datafeed, name=sym)

    cerebro.addstrategy(PortfolioModelStrategy, preds_by_ticker=preds_by_ticker)
    
    logger.info(f"Starting Portfolio Value: {cerebro.broker.getvalue():.2f}")
    cerebro.run(runonce=True, preload=True, oldsync=False)
    logger.info(f"Final Portfolio Value: {cerebro.broker.getvalue():.2f}")