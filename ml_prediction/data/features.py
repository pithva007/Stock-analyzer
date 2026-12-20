"""
Feature Engineering for Stock Prediction
Generates strictly causal (no backfill / no future leakage) technical indicators,
returns, volatility, and lag features, plus training and inference sequence builders.
"""

import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Columns never fed directly to ML models (non-stationary levels, dates, or targets)
NON_FEATURE_COLS = {
    'Open', 'High', 'Low', 'Close', 'Volume', 'Adj Close',
    'Date', 'Datetime', 'target', 'next_return',
    'SMA_5', 'SMA_10', 'SMA_20', 'SMA_50', 'SMA_200',
    'EMA_5', 'EMA_10', 'EMA_20', 'EMA_50', 'EMA_200',
    'BB_middle', 'BB_upper', 'BB_lower', 'Volume_SMA_20',
    'volume_lag_1', 'volume_lag_2', 'volume_lag_3',
    'cumulative_return',
}


class FeatureEngineer:
    """
    Causal feature engineering for stock prediction.
    Uses forward-fill only (never backfill) to prevent future-to-past data leakage.
    """

    def __init__(self, config=None):
        self.config = config

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create stationary technical, return, volatility, and lag features."""
        df = df.copy()
        df = self._add_returns(df)
        df = self._add_technical_indicators(df)
        df = self._add_volatility_features(df)
        df = self._add_lag_features(df)

        # Replace infinities with NaN; forward-fill ONLY (bfill leaks future data!)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
        df[numeric_cols] = df[numeric_cols].ffill()

        return df

    def _add_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'Close' in df.columns:
            close = df['Close'].astype(float)
            ratio = (close / close.shift(1)).replace([0.0, np.inf, -np.inf], np.nan)
            df['log_return'] = np.log(ratio)
            df['simple_return'] = close.pct_change()
        return df

    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df['Close'].astype(float)

        for period in [5, 10, 20, 50, 200]:
            df[f'SMA_{period}'] = close.rolling(window=period).mean()
            df[f'EMA_{period}'] = close.ewm(span=period, adjust=False).mean()

        df['RSI_14'] = self._calculate_rsi(close, period=14)
        df['MACD'], df['MACD_signal'], df['MACD_hist'] = self._calculate_macd(close)
        df['MACD_pct'] = df['MACD'] / (close + 1e-9)
        df['MACD_signal_pct'] = df['MACD_signal'] / (close + 1e-9)
        df['MACD_hist_pct'] = df['MACD_hist'] / (close + 1e-9)

        df['BB_middle'], df['BB_upper'], df['BB_lower'] = self._calculate_bollinger_bands(close, period=20, std_dev=2)
        bb_span = (df['BB_upper'] - df['BB_lower']).replace(0.0, np.nan)
        df['BB_position'] = (close - df['BB_lower']) / bb_span
        df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / (close + 1e-9)

        df['ATR'] = self._calculate_atr(df, period=14)
        df['ATR_pct'] = df['ATR'] / (close + 1e-9)

        if 'Volume' in df.columns:
            vol = df['Volume'].astype(float)
            df['Volume_SMA_20'] = vol.rolling(window=20).mean()
            df['Volume_ratio'] = np.where(df['Volume_SMA_20'] > 0, vol / df['Volume_SMA_20'], 1.0)

        # Stationary price-to-MA ratios (centered around 0)
        df['Price_to_SMA20'] = (close / (df['SMA_20'] + 1e-9)) - 1.0
        df['Price_to_SMA50'] = (close / (df['SMA_50'] + 1e-9)) - 1.0
        df['Price_to_SMA200'] = (close / (df['SMA_200'] + 1e-9)) - 1.0
        df['SMA50_to_SMA200'] = (df['SMA_50'] / (df['SMA_200'] + 1e-9)) - 1.0

        return df

    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'log_return' in df.columns:
            for period in [5, 10, 20, 30]:
                df[f'volatility_{period}'] = df['log_return'].rolling(window=period).std()
            df['volatility_annualized'] = df['volatility_20'] * np.sqrt(252)

        if 'High' in df.columns and 'Low' in df.columns:
            df['high_low_range'] = (df['High'].astype(float) - df['Low'].astype(float)) / (df['Close'].astype(float) + 1e-9)
            df['high_low_range_sma'] = df['high_low_range'].rolling(window=20).mean()

        return df

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'log_return' in df.columns:
            for lag in [1, 2, 3, 5, 10]:
                df[f'return_lag_{lag}'] = df['log_return'].shift(lag)

        if 'Volume_ratio' in df.columns:
            for lag in [1, 2, 3]:
                df[f'volume_ratio_lag_{lag}'] = df['Volume_ratio'].shift(lag)

        return df

    @staticmethod
    def _calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.where(delta > 0, 0.0).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(window=period).mean()
        rs = gain / loss.replace(0.0, np.nan)
        rsi = np.where(loss == 0, np.where(gain > 0, 100.0, 50.0), 100.0 - (100.0 / (1.0 + rs)))
        return pd.Series(rsi, index=series.index)

    @staticmethod
    def _calculate_macd(series: pd.Series, fast=12, slow=26, signal=9):
        ema_fast = series.ewm(span=fast, adjust=False).mean()
        ema_slow = series.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram

    @staticmethod
    def _calculate_bollinger_bands(series: pd.Series, period: int = 20, std_dev: int = 2):
        middle = series.rolling(window=period).mean()
        std = series.rolling(window=period).std()
        upper = middle + (std_dev * std)
        lower = middle - (std_dev * std)
        return middle, upper, lower

    @staticmethod
    def _calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        high = df['High'].astype(float)
        low = df['Low'].astype(float)
        close = df['Close'].astype(float)
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ], axis=1).max(axis=1)
        return tr.rolling(window=period).mean()

    def get_feature_names(self, df: pd.DataFrame, include_sentiment: bool = True) -> List[str]:
        """Return stationary numeric feature columns only."""
        raw_macd = {'MACD', 'MACD_signal', 'MACD_hist', 'ATR'}
        cols = []
        for col in df.columns:
            if col in NON_FEATURE_COLS or col in raw_macd:
                continue
            if not include_sentiment and (
                'sentiment' in col.lower() or 'finbert' in col.lower() or 'news' in col.lower()
            ):
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                cols.append(col)
        return cols

    def create_target(self, df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
        """Create forward simple return target over `horizon` trading days."""
        df = df.copy()
        if 'Close' in df.columns:
            close = df['Close'].astype(float)
            df['target'] = (close.shift(-horizon) - close) / close
        return df


def _resolve_feature_cols(df: pd.DataFrame, feature_cols: Optional[List[str]]) -> List[str]:
    if feature_cols is not None:
        return list(feature_cols)
    return FeatureEngineer().get_feature_names(df)


def create_ml_dataset(
    df: pd.DataFrame,
    sequence_length: int = 60,
    feature_cols: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create strictly causal training/evaluation sequences for LSTM/time-series models.

    For each valid row `i` (with target observed forward from row `i`), the sequence
    window covers rows `[i - sequence_length + 1 : i + 1]` (inclusive of `i`, never past `i`).
    Returns dates aligned to the exact filtered `data` frame (fixing the old `df.iloc[i]` bug).
    """
    cols = _resolve_feature_cols(df, feature_cols)
    if 'target' not in df.columns:
        raise ValueError("DataFrame must contain 'target' column for create_ml_dataset()")

    keep_cols = list(cols) + ['target']
    has_date_col = 'Date' in df.columns
    has_dt_col = 'Datetime' in df.columns
    if has_date_col:
        keep_cols.append('Date')
    elif has_dt_col:
        keep_cols.append('Datetime')

    data = df[keep_cols].replace([np.inf, -np.inf], np.nan).dropna()

    if len(data) < sequence_length:
        logger.warning(f"Insufficient data: {len(data)} rows, need at least {sequence_length}")
        return np.array([]), np.array([]), np.array([])

    feature_matrix = data[cols].to_numpy(dtype=np.float32)
    targets = data['target'].to_numpy(dtype=np.float32)

    if has_date_col:
        date_values = data['Date'].to_numpy()
    elif has_dt_col:
        date_values = data['Datetime'].to_numpy()
    else:
        date_values = data.index.to_numpy()

    X_list = []
    y_list = []
    dates_list = []

    for i in range(sequence_length - 1, len(data)):
        X_list.append(feature_matrix[i - sequence_length + 1 : i + 1])
        y_list.append(targets[i])
        dates_list.append(date_values[i])

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.float32)
    dates = np.asarray(dates_list)

    logger.info(f"Created ML dataset: X shape {X.shape}, y shape {y.shape}")
    return X, y, dates


def create_inference_sequence(
    df: pd.DataFrame,
    sequence_length: int = 60,
    feature_cols: Optional[List[str]] = None,
) -> Tuple[np.ndarray, Optional[object]]:
    """
    Build the latest inference sequence `(1, sequence_length, n_features)` without
    requiring or dropping on the `target` column (so the most recent trading day is kept).
    """
    cols = _resolve_feature_cols(df, feature_cols)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required inference feature columns: {missing}")

    clean = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < sequence_length:
        logger.warning(
            f"Insufficient valid feature rows for inference sequence: {len(clean)} < {sequence_length}"
        )
        return np.array([]), None

    window = clean.iloc[-sequence_length:]
    X_seq = window.to_numpy(dtype=np.float32)[np.newaxis, :, :]
    last_idx = window.index[-1]
    if 'Date' in df.columns and last_idx in df.index:
        last_date = df.loc[last_idx, 'Date']
    else:
        last_date = last_idx
    return X_seq, last_date
