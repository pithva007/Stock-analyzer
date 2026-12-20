"""
Data Collection Module
Fetches real OHLCV data, aligns past/same-day news sentiment safely (timezone-aware,
no lookahead bias), and provides purged chronological train/val/test splitting.
"""

from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ml_prediction.config import config

logger = logging.getLogger(__name__)


def _to_naive_utc(series_or_val):
    dt = pd.to_datetime(series_or_val, utc=True, errors='coerce')
    if isinstance(dt, pd.Series):
        return dt.dt.tz_convert(None)
    if pd.isna(dt):
        return pd.NaT
    return dt.tz_convert(None)


class DataCollector:
    """Collects real OHLCV price data and aligns news sentiment causally."""

    def __init__(
        self,
        ticker: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ):
        self.ticker = ticker
        self.start_date = start_date or config.data.default_start_date
        self.end_date = end_date or config.data.default_end_date
        self.start_dt = pd.to_datetime(self.start_date)
        self.end_dt = pd.to_datetime(self.end_date)

    def fetch_price_data(self) -> pd.DataFrame:
        """Fetch validated real OHLCV price data from yfinance."""
        logger.info(f"Fetching price data for {self.ticker} from {self.start_date} to {self.end_date}")
        try:
            stock = yf.Ticker(self.ticker)
            df = stock.history(
                start=self.start_date,
                end=self.end_date,
                interval=config.data.frequency,
            )
            if df is None or df.empty:
                logger.error(f"No data returned for {self.ticker}")
                return pd.DataFrame()

            df = df.reset_index()
            if 'Datetime' in df.columns and 'Date' not in df.columns:
                df = df.rename(columns={'Datetime': 'Date'})

            required_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
            missing_cols = set(required_cols) - set(df.columns)
            if missing_cols:
                logger.error(f"Missing required columns: {missing_cols}")
                return pd.DataFrame()

            df = df[required_cols].copy()
            df['Date'] = _to_naive_utc(df['Date'])
            for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=['Date', 'Open', 'High', 'Low', 'Close'])
            df = df[(df['Close'] > 0) & (df['Open'] > 0) & (df['High'] > 0) & (df['Low'] > 0)]
            df['Volume'] = df['Volume'].fillna(0.0).clip(lower=0.0)
            df = df.sort_values('Date').reset_index(drop=True)

            logger.info(f"Fetched {len(df)} valid rows of price data for {self.ticker}")
            return df
        except Exception as e:
            logger.error(f"Error fetching price data for {self.ticker}: {e}")
            return pd.DataFrame()

    def add_sentiment_features(
        self,
        price_df: pd.DataFrame,
        news_data: Optional[List[Dict]] = None,
    ) -> pd.DataFrame:
        """
        Align news sentiment strictly causally: for each trading day `trade_date`,
        include only articles published in `(trade_date - 1 day, trade_date]`.
        """
        df = price_df.copy()
        df['Date'] = _to_naive_utc(df['Date'])

        if not news_data:
            df['sentiment_score'] = 0.0
            df['sentiment_positive'] = 0.0
            df['sentiment_negative'] = 0.0
            df['news_count'] = 0
            return df

        news_df = pd.DataFrame(news_data)
        date_col = 'date' if 'date' in news_df.columns else ('published_date' if 'published_date' in news_df.columns else None)
        if date_col is None:
            logger.warning("News data has no date column; using zero sentiment coverage")
            df['sentiment_score'] = 0.0
            df['sentiment_positive'] = 0.0
            df['sentiment_negative'] = 0.0
            df['news_count'] = 0
            return df

        news_df['parsed_date'] = _to_naive_utc(news_df[date_col])
        news_df = news_df.dropna(subset=['parsed_date'])

        sentiment_features = []
        for trade_date in df['Date']:
            prev_cutoff = trade_date - timedelta(days=1)
            day_news = news_df[(news_df['parsed_date'] > prev_cutoff) & (news_df['parsed_date'] <= trade_date)]

            if day_news.empty:
                sentiment_features.append({
                    'sentiment_score': 0.0,
                    'sentiment_positive': 0.0,
                    'sentiment_negative': 0.0,
                    'news_count': 0,
                })
            else:
                avg_sentiment = (
                    float(pd.to_numeric(day_news['sentiment_score'], errors='coerce').mean())
                    if 'sentiment_score' in day_news.columns
                    else 0.0
                )
                if not np.isfinite(avg_sentiment):
                    avg_sentiment = 0.0

                if 'sentiment_label' in day_news.columns:
                    total_count = len(day_news)
                    pos_ratio = float((day_news['sentiment_label'] == 'Positive').sum()) / total_count
                    neg_ratio = float((day_news['sentiment_label'] == 'Negative').sum()) / total_count
                else:
                    pos_ratio = 0.0
                    neg_ratio = 0.0

                sentiment_features.append({
                    'sentiment_score': avg_sentiment,
                    'sentiment_positive': pos_ratio,
                    'sentiment_negative': neg_ratio,
                    'news_count': int(len(day_news)),
                })

        sentiment_df = pd.DataFrame(sentiment_features, index=df.index)
        return pd.concat([df, sentiment_df], axis=1)

    def save_to_parquet(self, df: pd.DataFrame, filename: Optional[str] = None):
        if filename is None:
            start_str = self.start_date.replace('-', '')
            end_str = self.end_date.replace('-', '')
            filename = f"{self.ticker.replace('.', '_')}_{start_str}_{end_str}.parquet"

        filepath = config.data.storage_dir / filename
        try:
            df.to_parquet(filepath, index=False)
            logger.info(f"Saved data to {filepath}")
        except Exception as e:
            logger.error(f"Error saving to Parquet: {e}")

    def load_from_parquet(self, filename: str) -> pd.DataFrame:
        filepath = config.data.storage_dir / filename
        try:
            df = pd.read_parquet(filepath)
            logger.info(f"Loaded {len(df)} rows from {filepath}")
            return df
        except Exception as e:
            logger.error(f"Error loading from Parquet: {e}")
            return pd.DataFrame()

    def collect_full_dataset(
        self,
        news_data: Optional[List[Dict]] = None,
        save: bool = True,
        include_target: bool = True,
    ) -> pd.DataFrame:
        from ml_prediction.data.features import FeatureEngineer

        price_df = self.fetch_price_data()
        if price_df.empty:
            return pd.DataFrame()

        data_df = self.add_sentiment_features(price_df, news_data)
        engineer = FeatureEngineer(config=config.data)
        data_df = engineer.create_features(data_df)
        if include_target:
            data_df = engineer.create_target(data_df, horizon=config.model.prediction_horizon)

        if save:
            self.save_to_parquet(data_df)

        logger.info(f"Collected full dataset: {len(data_df)} rows, {len(data_df.columns)} columns")
        return data_df


def get_purged_train_val_test_split(
    df: pd.DataFrame,
    purge_gap: int = 1,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split chronologically into train / validation / test sets with `purge_gap` rows
    dropped between splits so overlapping forward targets cannot leak across boundaries.
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) >= 1e-6:
        raise ValueError("Ratios must sum to 1.0")
    if purge_gap < 0:
        raise ValueError("purge_gap must be non-negative")

    n = len(df)
    usable = n - (2 * purge_gap)
    if usable <= 0:
        raise ValueError(f"Insufficient rows ({n}) for purge_gap={purge_gap}")

    train_end = int(usable * train_ratio)
    val_size = int(usable * val_ratio)
    val_start = train_end + purge_gap
    val_end = val_start + val_size
    test_start = val_end + purge_gap

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[val_start:val_end].copy()
    test_df = df.iloc[test_start:].copy()

    logger.info(
        f"Purged split (gap={purge_gap}): train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )
    return train_df, val_df, test_df


def get_train_val_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    purge_gap: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Backward-compatible wrapper using purged chronological split."""
    gap = config.model.prediction_horizon if purge_gap is None else purge_gap
    return get_purged_train_val_test_split(
        df,
        purge_gap=gap,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
