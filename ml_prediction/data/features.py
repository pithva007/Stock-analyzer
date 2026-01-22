"""
Feature Engineering for Stock Prediction
Generates technical indicators, returns, volatility, and lag features
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Feature engineering for stock data.
    Creates technical indicators, returns, volatility, and lag features.
    """
    
    def __init__(self, config=None):
        """
        Args:
            config: DataConfig instance (optional)
        """
        self.config = config
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create all features from OHLCV data.
        
        Args:
            df: DataFrame with OHLCV columns (Open, High, Low, Close, Volume)
        
        Returns:
            DataFrame with original data + engineered features
        """
        df = df.copy()
        
        # Returns
        df = self._add_returns(df)
        
        # Technical indicators
        df = self._add_technical_indicators(df)
        
        # Volatility
        df = self._add_volatility_features(df)
        
        # Lag features
        df = self._add_lag_features(df)
        
        # Forward fill any missing values (from initial periods)
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        return df
    
    def _add_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate returns (log and simple)"""
        if 'Close' in df.columns:
            # Log returns
            df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))
            
            # Simple returns
            df['simple_return'] = df['Close'].pct_change()
            
            # Cumulative returns
            df['cumulative_return'] = (1 + df['simple_return']).cumprod() - 1
        
        return df
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators"""
        
        # Moving Averages
        for period in [5, 10, 20, 50, 200]:
            df[f'SMA_{period}'] = df['Close'].rolling(window=period).mean()
            df[f'EMA_{period}'] = df['Close'].ewm(span=period, adjust=False).mean()
        
        # Relative Strength Index (RSI)
        df['RSI_14'] = self._calculate_rsi(df['Close'], period=14)
        
        # MACD
        df['MACD'], df['MACD_signal'], df['MACD_hist'] = self._calculate_macd(df['Close'])
        
        # Bollinger Bands
        df['BB_middle'], df['BB_upper'], df['BB_lower'] = self._calculate_bollinger_bands(
            df['Close'], period=20, std_dev=2
        )
        
        # Average True Range (ATR)
        df['ATR'] = self._calculate_atr(df, period=14)
        
        # Volume-based features
        if 'Volume' in df.columns:
            df['Volume_SMA_20'] = df['Volume'].rolling(window=20).mean()
            df['Volume_ratio'] = df['Volume'] / (df['Volume_SMA_20'] + 1e-9)
        
        # Price position relative to moving averages
        df['Price_to_SMA20'] = df['Close'] / (df['SMA_20'] + 1e-9)
        df['Price_to_SMA50'] = df['Close'] / (df['SMA_50'] + 1e-9)
        
        return df
    
    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volatility-based features"""
        
        # Rolling standard deviation of returns
        if 'log_return' in df.columns:
            for period in [5, 10, 20, 30]:
                df[f'volatility_{period}'] = df['log_return'].rolling(window=period).std()
            
            # Annualized volatility (assuming 252 trading days)
            df['volatility_annualized'] = df['volatility_20'] * np.sqrt(252)
        
        # High-Low range
        if 'High' in df.columns and 'Low' in df.columns:
            df['high_low_range'] = (df['High'] - df['Low']) / (df['Close'] + 1e-9)
            df['high_low_range_sma'] = df['high_low_range'].rolling(window=20).mean()
        
        return df
    
    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add lagged features"""
        
        # Lag features for returns
        if 'log_return' in df.columns:
            for lag in [1, 2, 3, 5, 10]:
                df[f'return_lag_{lag}'] = df['log_return'].shift(lag)
        
        # Lag features for volume
        if 'Volume' in df.columns:
            for lag in [1, 2, 3]:
                df[f'volume_lag_{lag}'] = df['Volume'].shift(lag)
        
        return df
    
    @staticmethod
    def _calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Relative Strength Index"""
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-9)
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def _calculate_macd(series: pd.Series, fast=12, slow=26, signal=9):
        """Calculate MACD"""
        ema_fast = series.ewm(span=fast, adjust=False).mean()
        ema_slow = series.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    @staticmethod
    def _calculate_bollinger_bands(series: pd.Series, period: int = 20, std_dev: int = 2):
        """Calculate Bollinger Bands"""
        middle = series.rolling(window=period).mean()
        std = series.rolling(window=period).std()
        upper = middle + (std_dev * std)
        lower = middle - (std_dev * std)
        return middle, upper, lower
    
    @staticmethod
    def _calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range"""
        high = df['High']
        low = df['Low']
        close = df['Close']
        
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        
        return atr
    
    def get_feature_names(self, df: pd.DataFrame) -> List[str]:
        """
        Get list of feature column names (excluding original OHLCV and target).
        
        Args:
            df: DataFrame with features
        
        Returns:
            List of feature column names
        """
        exclude_cols = {'Open', 'High', 'Low', 'Close', 'Volume', 'Adj Close', 
                       'Date', 'Datetime', 'target', 'next_return'}
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        return feature_cols
    
    def create_target(self, df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
        """
        Create prediction target (next-day return).
        
        Args:
            df: DataFrame with price data
            horizon: Number of days ahead to predict (default 1)
        
        Returns:
            DataFrame with 'target' column added
        """
        df = df.copy()
        
        if 'Close' in df.columns:
            # Target is the future return
            df['target'] = df['Close'].pct_change(horizon).shift(-horizon)
        
        return df


def create_ml_dataset(df: pd.DataFrame, sequence_length: int = 60, 
                     feature_cols: Optional[List[str]] = None) -> tuple:
    """
    Create sequences for LSTM/time series models.
    
    Args:
        df: DataFrame with features and target
        sequence_length: Number of time steps in each sequence
        feature_cols: List of feature columns to use (if None, auto-detect)
    
    Returns:
        X: Array of shape (n_samples, sequence_length, n_features)
        y: Array of shape (n_samples,) - targets
        dates: Array of dates for each sample
    """
    if feature_cols is None:
        # Auto-detect features (all numeric columns except target/date)
        exclude_cols = {'target', 'next_return', 'Date', 'Datetime'}
        feature_cols = [col for col in df.columns 
                       if col not in exclude_cols and pd.api.types.is_numeric_dtype(df[col])]
    
    # Drop rows with NaN in features or target
    data = df[feature_cols + ['target']].dropna()
    
    if len(data) < sequence_length + 1:
        logger.warning(f"Insufficient data: {len(data)} rows, need {sequence_length + 1}")
        return np.array([]), np.array([]), np.array([])
    
    X_list = []
    y_list = []
    dates_list = []
    
    for i in range(sequence_length, len(data)):
        # Get sequence of features
        X_sequence = data[feature_cols].iloc[i - sequence_length:i].values
        
        # Get target
        y_target = data['target'].iloc[i]
        
        # Get date (if available)
        if 'Date' in df.columns:
            date = df['Date'].iloc[i]
        elif 'Datetime' in df.columns:
            date = df['Datetime'].iloc[i]
        else:
            date = i
        
        X_list.append(X_sequence)
        y_list.append(y_target)
        dates_list.append(date)
    
    X = np.array(X_list)
    y = np.array(y_list)
    dates = np.array(dates_list)
    
    logger.info(f"Created ML dataset: X shape {X.shape}, y shape {y.shape}")
    
    return X, y, dates
