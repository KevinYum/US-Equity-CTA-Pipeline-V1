# encoder.py
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any
import json, math
from loguru import logger
import numpy as np
import pandas as pd

@dataclass
class Encoder:
    """
    Minimal shared encoder.

    Numeric features (fixed order):
        ["roc_100", "spy_roc_100", "sma_22", "div_yield"]
    One-hot categorical:
        Multiple columns specified in categorical_features

    Also stores optional target scaling stats (y mean/std) for regression.
    """
    metric_features: List[str] = None
    categorical_features: List[str] = None
    mean_: Optional[List[float]] = None
    std_: Optional[List[float]] = None
    categorical_vocabs: Dict[str, List[str]] = None
    y_mean_: Optional[float] = None
    y_std_: Optional[float] = None
    debug: bool = False

    def __post_init__(self):
        if self.metric_features is None:
            raise ValueError("metric_features is required")
        if self.categorical_features is None:
            self.categorical_features = []
        if self.categorical_vocabs is None:
            self.categorical_vocabs = {}

    # ---- debug ----
    def _debug_frame(self, df: pd.DataFrame, title: str):
        if not self.debug: return
        cols = [c for c in self.metric_features + self.categorical_features if c in df.columns]
        logger.debug(f"\n[ENCODER] {title}: {cols}")
        logger.debug(df[cols].tail(8).round(6))

    # ---- fit on TRAIN data ----
    def fit(
        self,
        df: pd.DataFrame,
        standardize_features: bool = True,
        standardize_target: bool = True,
        target_col: Optional[str] = None,
    ) -> "Encoder":
        self._debug_frame(df, "FIT INPUT DF")

        # Validate required columns exist
        missing_metric = [col for col in self.metric_features if col not in df.columns]
        missing_categorical = [col for col in self.categorical_features if col not in df.columns]
        
        if missing_metric:
            raise ValueError(f"Missing required metric features: {missing_metric}")
        if missing_categorical:
            raise ValueError(f"Missing required categorical features: {missing_categorical}")

        # categorical vocabs
        for cat_col in self.categorical_features:
            if cat_col in df.columns:
                vocab = []
                for val in df[cat_col].astype(str).tolist():
                    if val not in vocab:
                        vocab.append(val)
                self.categorical_vocabs[cat_col] = vocab
                if self.debug:
                    logger.debug(f"[ENCODER] {cat_col}_vocab={vocab}")

        # feature scaling
        if standardize_features:
            X_num = self._numeric_matrix(df, apply_standardization=False)
            mu = np.nanmean(X_num, axis=0).tolist()
            sd = np.nanstd(X_num, axis=0).tolist()
            sd = [s if s and not math.isclose(s, 0.0) else 1.0 for s in sd]
            self.mean_, self.std_ = mu, sd
            if self.debug:
                logger.debug(f"[ENCODER] mean_={np.around(self.mean_, 6)}")
                logger.debug(f"[ENCODER] std_ ={np.around(self.std_, 6)}")
        else:
            self.mean_, self.std_ = None, None

        # target scaling
        if standardize_target and target_col is not None and target_col in df.columns:
            y = df[target_col].astype(float).values
            self.y_mean_ = float(np.nanmean(y))
            y_std = float(np.nanstd(y))
            self.y_std_ = y_std if not math.isclose(y_std, 0.0) else 1.0
            if self.debug:
                logger.debug(f"[ENCODER] y_mean_={self.y_mean_:.8f} y_std_={self.y_std_:.8f}")
        else:
            self.y_mean_, self.y_std_ = None, None

        return self

    # ---- transforms ----
    def _numeric_vector_from_row(self, row_like: Dict[str, Any]) -> np.ndarray:
        vals = []
        for name in self.metric_features:
            v = row_like.get(name, np.nan)
            vals.append(float(v) if v is not None else np.nan)
        x = np.array(vals, dtype=np.float32).reshape(1, -1)
        if self.mean_ is not None and self.std_ is not None:
            mu = np.array(self.mean_, dtype=np.float32).reshape(1, -1)
            sd = np.array(self.std_, dtype=np.float32).reshape(1, -1)
            x = (x - mu) / sd
        return x

    def _onehot_vector_from_categorical(self, row_like: Dict[str, Any]) -> np.ndarray:
        """Create one-hot encoding for all categorical features"""
        onehot_vectors = []
        
        for cat_col in self.categorical_features:
            if cat_col not in self.categorical_vocabs:
                continue
                
            vocab = self.categorical_vocabs[cat_col]
            one = np.zeros((1, len(vocab)), dtype=np.float32)
            
            try:
                val = str(row_like.get(cat_col, "UNK"))
                idx = vocab.index(val)
                one[0, idx] = 1.0
            except ValueError:
                # Handle unseen values by appending to vocab
                vocab.append(val)
                idx = len(vocab) - 1
                one = np.zeros((1, len(vocab)), dtype=np.float32)
                one[0, idx] = 1.0
                if self.debug:
                    logger.debug(f"[ENCODER] unseen {cat_col} '{val}' appended at {idx}")
            
            onehot_vectors.append(one)
        
        if onehot_vectors:
            return np.concatenate(onehot_vectors, axis=1)
        else:
            return np.empty((1, 0), dtype=np.float32)

    def transform_row(self, row_like: Dict[str, Any]) -> np.ndarray:
        # Validate required features exist
        missing_metric = [col for col in self.metric_features if col not in row_like]
        missing_categorical = [col for col in self.categorical_features if col not in row_like]
        
        if missing_metric:
            raise ValueError(f"Missing required metric features: {missing_metric}")
        if missing_categorical:
            raise ValueError(f"Missing required categorical features: {missing_categorical}")
        
        x_num = self._numeric_vector_from_row(row_like)
        x_cat = self._onehot_vector_from_categorical(row_like)
        X = np.concatenate([x_num, x_cat], axis=1)
        if self.debug:
            compact = {k: row_like.get(k) for k in self.metric_features + self.categorical_features}
            logger.debug("[ENCODER] ROW ->", compact)
            logger.debug("[ENCODER] X   ->", np.around(X, 6), "shape=", X.shape)
        return X

    def _numeric_matrix(self, df: pd.DataFrame, apply_standardization: bool) -> np.ndarray:
        rows = []
        for _, r in df.iterrows():
            row_dict = {k: r.get(k, np.nan) for k in self.metric_features}
            rows.append(self._numeric_vector_from_row(row_dict)[0].tolist())
        X = np.array(rows, dtype=np.float32)
        if apply_standardization and self.mean_ is not None and self.std_ is not None:
            mu = np.array(self.mean_, dtype=np.float32)
            sd = np.array(self.std_, dtype=np.float32)
            X = (X - mu) / sd
        return X

    def transform_df(self, df: pd.DataFrame) -> np.ndarray:
        self._debug_frame(df, "TRANSFORM_DF INPUT")
        
        # Validate required columns exist
        missing_metric = [col for col in self.metric_features if col not in df.columns]
        missing_categorical = [col for col in self.categorical_features if col not in df.columns]
        
        if missing_metric:
            raise ValueError(f"Missing required metric features: {missing_metric}")
        if missing_categorical:
            raise ValueError(f"Missing required categorical features: {missing_categorical}")
        
        X_num = self._numeric_matrix(df, apply_standardization=True)
        
        # Handle categorical features
        X_cat_list = []
        for cat_col in self.categorical_features:
            if cat_col not in df.columns:
                continue
                
            vocab = self.categorical_vocabs.get(cat_col, [])
            if not vocab:
                continue
                
            tickers = df[cat_col].astype(str).tolist()
            X_cat = np.zeros((len(tickers), len(vocab)), dtype=np.float32)
            vocab_index = {t: i for i, t in enumerate(vocab)}
            
            for i, t in enumerate(tickers):
                j = vocab_index.get(t)
                if j is None:
                    # Handle unseen values
                    vocab.append(t)
                    j = len(vocab) - 1
                    X_cat = np.pad(X_cat, ((0, 0), (0, 1)), mode="constant")
                    if self.debug:
                        logger.debug(f"[ENCODER] unseen {cat_col} '{t}' appended at {j}")
                X_cat[i, j] = 1.0
            
            X_cat_list.append(X_cat)
        
        if X_cat_list:
            X_cat_combined = np.concatenate(X_cat_list, axis=1)
        else:
            X_cat_combined = np.empty((len(df), 0), dtype=np.float32)
            
        X = np.concatenate([X_num, X_cat_combined], axis=1)
        if self.debug:
            logger.debug("[ENCODER] TRANSFORM_DF ->", X.shape)
            logger.debug(np.around(X[-3:], 6))
        return X

    # ---- target scaling helpers ----
    def y_to_std(self, y_raw: np.ndarray) -> np.ndarray:
        if self.y_mean_ is None or self.y_std_ is None:
            return y_raw
        return (y_raw - self.y_mean_) / self.y_std_

    def y_from_std(self, y_std: np.ndarray) -> np.ndarray:
        if self.y_mean_ is None or self.y_std_ is None:
            return y_std
        return y_std * self.y_std_ + self.y_mean_

    # ---- persistence ----
    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(s: str) -> "Encoder":
        obj = json.loads(s)
        return Encoder(
            metric_features=obj.get("metric_features"),
            categorical_features=obj.get("categorical_features"),
            mean_=obj.get("mean_"),
            std_=obj.get("std_"),
            categorical_vocabs=obj.get("categorical_vocabs", {}),
            y_mean_=obj.get("y_mean_"),
            y_std_=obj.get("y_std_"),
            debug=obj.get("debug", False),
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    @staticmethod
    def load(path: str) -> "Encoder":
        with open(path, "r", encoding="utf-8") as f:
            return Encoder.from_json(f.read())