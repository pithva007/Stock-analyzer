"""
Data Collection Module
Fetches OHLCV data and aligns with news/sentiment data from existing Stock1 infrastructure
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
from pathlib import Path
import yfinance as yf

# Import from parent Stock1 project
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ml_prediction.config import config

logger = logging.getLogger(__name__)


class DataCollector:
    """
    Collects and aligns stock price data with news sentiment.
    Integrates with existing Stock1 infrastructure.
    """
    
    def __init__(self, ticker: str, start_date: Optional[str] = None, 
                 end_date: Optional[str] = None):
        """
        Args:
            ticker: Stock ticker symbol (e.g., 'RELIANCE.NS')
            start_date: Start date (YYYY-MM-DD), defaults to config
            end_date: End date (YYYY-MM-DD), defaults to config
        """
        self.ticker = ticker
        self.start_date = start_date or config.data.default_start_date
        self.end_date = end_date or config.data.default_end_date
        
        # Parse dates
        self.start_dt = pd.to_datetime(self.start_date)
        self.end_dt = pd.to_datetime(self.end_date)
    
    def fetch_price_data(self) -> pd.DataFrame:
        """
        Fetch OHLCV price data using yfinance.
        
        Returns:
            DataFrame with columns: Date, Open, High, Low, Close, Volume, Adj Close
        """
        logger.info(f"Fetching price data for {self.ticker} from {self.start_date} to {self.end_date}")
        
        try:
            # Use yfinance (same as main.py)
            stock = yf.Ticker(self.ticker)
            df = stock.history(
                start=self.start_date,
                end=self.end_date,
                interval=config.data.frequency
            )
            
            if df.empty:
                logger.error(f"No data returned for {self.ticker}")
                return pd.DataFrame()
            
            # Reset index to make Date a column
            df = df.reset_index()
            
            # Rename columns to standard format
            column_mapping = {
                'Date': 'Date',
                'Open': 'Open',
                'High': 'High',
                'Low': 'Low',
                'Close': 'Close',
                'Volume': 'Volume'
            }
            
            # Handle 'Adj Close' if it exists
            if 'Adj Close' in df.columns:
                column_mapping['Adj Close'] = 'Adj Close'
            
            df = df.rename(columns=column_mapping)
            
            # Ensure we have the required columns
            required_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
            missing_cols = set(required_cols) - set(df.columns)
            if missing_cols:
                logger.error(f"Missing required columns: {missing_cols}")
                return pd.DataFrame()
            
            # Sort by date
            df = df.sort_values('Date').reset_index(drop=True)
            
            logger.info(f"Fetched {len(df)} rows of price data for {self.ticker}")
            
            return df[required_cols]
        
        except Exception as e:
            logger.error(f"Error fetching price data for {self.ticker}: {e}")
            return pd.DataFrame()
    
    def add_sentiment_features(self, price_df: pd.DataFrame, 
                               news_data: Optional[List[Dict]] = None) -> pd.DataFrame:
        """
        Add sentiment features to price data.
        
        Args:
            price_df: DataFrame with price data
            news_data: Optional list of news items from Stock1's news fetcher
                      Format: [{'title': str, 'date': datetime, 'sentiment_score': float}, ...]
        
        Returns:
            DataFrame with sentiment features added
        """
        df = price_df.copy()
        
        if news_data is None or len(news_data) == 0:
            # No news data, add placeholder sentiment features
            logger.warning("No news data provided, using neutral sentiment")
            df['sentiment_score'] = 0.0
            df['sentiment_positive'] = 0.5
            df['sentiment_negative'] = 0.5
            df['news_count'] = 0
            return df
        
        # Convert news data to DataFrame
        news_df = pd.DataFrame(news_data)
        
        # Ensure date column exists and is datetime
        if 'date' in news_df.columns:
            news_df['date'] = pd.to_datetime(news_df['date'])
        elif 'published_date' in news_df.columns:
            news_df['date'] = pd.to_datetime(news_df['published_date'])
        else:
            logger.warning("News data has no date column, using neutral sentiment")
            df['sentiment_score'] = 0.0
            df['sentiment_positive'] = 0.5
            df['sentiment_negative'] = 0.5
            df['news_count'] = 0
            return df
        
        # Align news with trading days
        df['Date'] = pd.to_datetime(df['Date'])
        
        # Aggregate sentiment per day
        sentiment_features = []
        
        for idx, row in df.iterrows():
            trade_date = row['Date']
            
            # Get news from previous day close to current day close
            # (to avoid lookahead bias)
            prev_close = trade_date - timedelta(days=1)
            
            # Filter news within the window
            day_news = news_df[
                (news_df['date'] >= prev_close) & 
                (news_df['date'] <= trade_date)
            ]
            
            if len(day_news) == 0:
                # No news for this day
                sentiment_features.append({
                    'sentiment_score': 0.0,
                    'sentiment_positive': 0.5,
                    'sentiment_negative': 0.5,
                    'news_count': 0
                })
            else:
                # Aggregate sentiment
                if 'sentiment_score' in day_news.columns:
                    avg_sentiment = day_news['sentiment_score'].mean()
                else:
                    avg_sentiment = 0.0
                
                # Count positive/negative news
                if 'sentiment_label' in day_news.columns:
                    positive_count = (day_news['sentiment_label'] == 'Positive').sum()
                    negative_count = (day_news['sentiment_label'] == 'Negative').sum()
                    total_count = len(day_news)
                    
                    positive_ratio = positive_count / total_count if total_count > 0 else 0.5
                    negative_ratio = negative_count / total_count if total_count > 0 else 0.5
                else:
                    positive_ratio = 0.5
                    negative_ratio = 0.5
                
                sentiment_features.append({
                    'sentiment_score': avg_sentiment,
                    'sentiment_positive': positive_ratio,
                    'sentiment_negative': negative_ratio,
                    'news_count': len(day_news)
                })
        
        # Add sentiment features to DataFrame
        sentiment_df = pd.DataFrame(sentiment_features)
        df = pd.concat([df, sentiment_df], axis=1)
        
        logger.info(f"Added sentiment features: avg score = {df['sentiment_score'].mean():.3f}")
        
        return df
    
    def save_to_parquet(self, df: pd.DataFrame, filename: Optional[str] = None):
        """
        Save DataFrame to Parquet format for efficient storage.
        
        Args:
            df: DataFrame to save
            filename: Optional custom filename (default: ticker_startdate_enddate.parquet)
        """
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
        """
        Load DataFrame from Parquet file.
        
        Args:
            filename: Name of the Parquet file
        
        Returns:
            DataFrame loaded from file
        """
        filepath = config.data.storage_dir / filename
        
        try:
            df = pd.read_parquet(filepath)
            logger.info(f"Loaded {len(df)} rows from {filepath}")
            return df
        except Exception as e:
            logger.error(f"Error loading from Parquet: {e}")
            return pd.DataFrame()
    
    def collect_full_dataset(self, news_data: Optional[List[Dict]] = None,
                            save: bool = True) -> pd.DataFrame:
        """
        Collect complete dataset: price + sentiment + features.
        
        Args:
            news_data: Optional news data to integrate
            save: Whether to save to Parquet
        
        Returns:
            Complete DataFrame ready for ML models
        """
        from ml_prediction.data.features import FeatureEngineer
        
        # Step 1: Fetch price data
        price_df = self.fetch_price_data()
        if price_df.empty:
            return pd.DataFrame()
        
        # Step 2: Add sentiment features
        data_df = self.add_sentiment_features(price_df, news_data)
        
        # Step 3: Engineer features
        engineer = FeatureEngineer(config=config.data)
        data_df = engineer.create_features(data_df)
        
        # Step 4: Create target variable
        data_df = engineer.create_target(data_df, horizon=config.model.prediction_horizon)
        
        # Step 5: Save if requested
        if save:
            self.save_to_parquet(data_df)
        
        logger.info(f"Collected full dataset: {len(data_df)} rows, {len(data_df.columns)} columns")
        
        return data_df


def get_train_val_test_split(df: pd.DataFrame, 
                             train_ratio: float = 0.7,
                             val_ratio: float = 0.15,
                             test_ratio: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data into train/validation/test sets chronologically.
    
    Args:
        df: DataFrame to split
        train_ratio: Proportion for training
        val_ratio: Proportion for validation
        test_ratio: Proportion for testing
    
    Returns:
        train_df, val_df, test_df
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    
    logger.info(f"Split data: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    
    return train_df, val_df, test_df
