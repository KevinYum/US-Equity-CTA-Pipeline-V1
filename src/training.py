# training.py
from __future__ import annotations

import os
from typing import List, Tuple
from loguru import logger
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, regularizers

from encoder import Encoder
import config as CFG
from features_shared import fetch_prices, compute_features
from logger import setup_logger

# -----------------------------
# Rolling split helpers
# -----------------------------
def create_rolling_splits(df: pd.DataFrame) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Create rolling train/validation splits: train x months, validate y months, repeat."""
    splits: List[Tuple[pd.DataFrame, pd.DataFrame]] = []
    current_date = CFG.TRAIN_START

    while current_date < CFG.TRAIN_END:
        train_start = current_date
        train_end   = min(train_start + pd.DateOffset(months=CFG.TRAIN_WINDOW_MONTHS), CFG.TRAIN_END)

        val_start = train_end
        val_end   = min(val_start + pd.DateOffset(months=CFG.VAL_WINDOW_MONTHS), CFG.TRAIN_END)

        if train_end < CFG.TRAIN_END and val_end <= CFG.TRAIN_END:
            train_data = df.loc[(df.index >= train_start) & (df.index < train_end)].copy()
            val_data   = df.loc[(df.index >= val_start)   & (df.index < val_end)].copy()
            if len(train_data) > 0 and len(val_data) > 0:
                splits.append((train_data, val_data))

        current_date = val_end

    return splits


def train_test_split_by_date(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = df.loc[(df.index >= CFG.TRAIN_START) & (df.index <= CFG.TRAIN_END)].copy()
    test  = df.loc[(df.index >= CFG.TEST_START)  & (df.index <= CFG.TEST_END)].copy()
    return train, test


def make_full_frame(tickers: List[str]) -> pd.DataFrame:
    spy = fetch_prices(CFG.SPY_TICKER)
    frames = []
    for sym in tickers:
        px = fetch_prices(sym)
        feats = compute_features(px, spy, sym, include_label=True)
        logger.info(f"preview for {sym}'s features:\n{feats.tail(5)}")
        frames.append(feats)
    return pd.concat(frames, axis=0).sort_index()


# -----------------------------
# Train (Linear regression with L1/L2) + rolling validation
# -----------------------------
def main():
    setup_logger(
        file_name="training.log",
        stdout_log_level="INFO",
        file_log_level="DEBUG",
    )

    out_dir = os.path.dirname(CFG.MODEL_FILE) or "."
    os.makedirs(out_dir, exist_ok=True)

    # 1) Data assembly and split
    full_df = make_full_frame(CFG.TICKERS)
    train_df, test_df = train_test_split_by_date(full_df)

    # 2) Rolling splits (x months train, y months val), then combine
    rolling = create_rolling_splits(train_df)
    logger.info(f"Created {len(rolling)} rolling train/validation splits")

    tr_parts = [tr for tr, _ in rolling]
    va_parts = [va for _, va in rolling]

    combined_train_df = pd.concat(tr_parts, axis=0).sort_index()
    combined_val_df   = pd.concat(va_parts, axis=0).sort_index()

    logger.info(f"Combined training:   {combined_train_df.index.min().date()} → {combined_train_df.index.max().date()}")
    logger.info(f"Combined validation: {combined_val_df.index.min().date()} → {combined_val_df.index.max().date()}")
    logger.info(f"Training samples: {len(combined_train_df):,} | Validation samples: {len(combined_val_df):,}")

    # 3) Encoder (fit on combined training)
    enc = Encoder(
        metric_features=CFG.METRIC_FEATURES,
        categorical_features=CFG.CATEGORICAL_FEATURES,
        debug=CFG.DEBUG,
    ).fit(
        combined_train_df,
        standardize_features=True,
        standardize_target=True,
        target_col=CFG.LABEL_COL,
    )

    # 4) Transform
    X_train = enc.transform_df(combined_train_df)
    X_val   = enc.transform_df(combined_val_df)
    X_test  = enc.transform_df(test_df)

    y_train_raw = combined_train_df[CFG.LABEL_COL].astype(np.float32).values
    y_val_raw   = combined_val_df[CFG.LABEL_COL].astype(np.float32).values
    y_test_raw  = test_df[CFG.LABEL_COL].astype(np.float32).values

    y_train = enc.y_to_std(y_train_raw)
    y_val   = enc.y_to_std(y_val_raw)
    y_test  = enc.y_to_std(y_test_raw)

    # 5) Linear regression with L1/L2
    model = tf.keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(1, activation="linear",
                     kernel_regularizer=regularizers.l1_l2(l1=CFG.L1_ALPHA, l2=CFG.L2_ALPHA)),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])

    logger.info("\n--- Training (rolling-train combined) / Validating (rolling-val combined) ---")
    model.fit(
        X_train, y_train,
        epochs=CFG.EPOCHS, batch_size=CFG.BATCH_SIZE,
        verbose=1,
        validation_data=(X_val, y_val),
    )

    # 6) Final evaluation
    tr = model.evaluate(X_train, y_train, verbose=0)
    va = model.evaluate(X_val,   y_val,   verbose=0)
    te = model.evaluate(X_test,  y_test,  verbose=0)

    train_mae_std = float(tr[1]); val_mae_std = float(va[1]); test_mae_std = float(te[1])
    train_mae_raw = train_mae_std * (enc.y_std_ or 1.0)
    val_mae_raw   = val_mae_std   * (enc.y_std_ or 1.0)
    test_mae_raw  = test_mae_std  * (enc.y_std_ or 1.0)

    logger.info("\n--- Final Evaluation ---")
    logger.info(f"Training MAE (std): {train_mae_std:.6f} | Raw: {train_mae_raw:.6f}")
    logger.info(f"Validation MAE (std): {val_mae_std:.6f} | Raw: {val_mae_raw:.6f}")
    logger.info(f"Test      MAE (std): {test_mae_std:.6f} | Raw: {test_mae_raw:.6f}")

    # 7) Save artifacts
    model.save(CFG.MODEL_FILE)
    enc.save(CFG.ENCODER_FILE)
    logger.info(f"\nSaved model  -> {CFG.MODEL_FILE}")
    logger.info(f"Saved encoder-> {CFG.ENCODER_FILE}")
    total_categorical_dim = sum(len(vocab) for vocab in enc.categorical_vocabs.values())
    logger.info(f"Input dim = {X_test.shape[1]} ({len(CFG.METRIC_FEATURES)} numeric + {total_categorical_dim} categorical)")
    logger.info(f"Target scaling: mean={enc.y_mean_:.8f}, std={enc.y_std_:.8f}")

if __name__ == "__main__":
    main()