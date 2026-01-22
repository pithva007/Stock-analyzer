"""
Configuration for ML Prediction Module
Centralized settings for models, training, and data processing
"""

import os
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field


# Get the root directory of the ml_prediction module
ML_PREDICTION_ROOT = Path(__file__).parent
STOCK1_ROOT = ML_PREDICTION_ROOT.parent


@dataclass
class DataConfig:
    """Data collection and storage configuration"""
    
    # Storage paths
    storage_dir: Path = ML_PREDICTION_ROOT / "data" / "storage"
    cache_dir: Path = ML_PREDICTION_ROOT / "data" / "cache"
    
    # Data collection
    default_start_date: str = "2021-01-01"
    default_end_date: str = "2024-12-31"
    frequency: str = "1d"  # Daily data
    
    # News data
    news_lookback_days: int = 30  # Only use news from last 30 days
    max_headlines_per_day: int = 50
    
    # Feature engineering
    technical_indicators: List[str] = field(default_factory=lambda: [
        "SMA_5", "SMA_10", "SMA_20", "SMA_50",
        "EMA_12", "EMA_26",
        "RSI_14", "MACD", "BB_UPPER", "BB_LOWER", "ATR"
    ])
    lag_periods: List[int] = field(default_factory=lambda: [1, 2, 3, 5, 10])
    
    def __post_init__(self):
        # Create directories if they don't exist
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelConfig:
    """Model architecture and hyperparameters"""
    
    # Checkpoint storage
    checkpoint_dir: Path = ML_PREDICTION_ROOT / "models" / "checkpoints"
    
    # Common settings
    random_seed: int = 42
    device: str = "cpu"  # Will auto-detect GPU if available
    
    # Sequence models (LSTM, TFT)
    sequence_length: int = 60  # 60 days of history
    prediction_horizon: int = 1  # Predict 1 day ahead
    
    # XGBoost
    xgb_params: Dict = field(default_factory=lambda: {
        "n_estimators": 100,
        "max_depth": 5,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42
    })
    
    # LSTM
    lstm_params: Dict = field(default_factory=lambda: {
        "hidden_size": 128,
        "num_layers": 2,
        "dropout": 0.2,
        "batch_size": 32,
        "learning_rate": 1e-3,
        "weight_decay": 1e-5,
        "max_epochs": 100,
        "patience": 15
    })
    
    # TFT (for future implementation)
    tft_params: Dict = field(default_factory=lambda: {
        "hidden_size": 128,
        "attention_head_size": 4,
        "dropout": 0.1,
        "learning_rate": 1e-4,
        "batch_size": 64,
        "max_epochs": 50
    })
    
    def __post_init__(self):
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class NLPConfig:
    """NLP and FinBERT configuration"""
    
    # FinBERT model
    finbert_model_name: str = "yiyanghkust/finbert-tone"
    finbert_cache_dir: Path = ML_PREDICTION_ROOT / "nlp" / "cache"
    
    # Embedding settings
    embedding_dim: int = 768  # FinBERT output dimension
    reduce_dim: bool = True
    reduced_dim: int = 32  # PCA reduction target
    
    # Text processing
    max_length: int = 512  # Max tokens for FinBERT
    batch_size: int = 16  # For batch embedding generation
    
    # Aggregation
    aggregation_method: str = "mean"  # Options: mean, attention, weighted
    
    def __post_init__(self):
        self.finbert_cache_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class BacktestConfig:
    """Backtesting configuration"""
    
    # Trading costs
    commission_pct: float = 0.001  # 0.1% commission per trade
    slippage_pct: float = 0.0005  # 0.05% slippage
    
    # Position sizing
    position_sizing: str = "fixed"  # Options: fixed, volatility_target
    fixed_position_size: float = 1.0  # 100% of capital
    volatility_target: Optional[float] = 0.15  # 15% annualized for vol targeting
    
    # Risk management
    max_drawdown_limit: float = 0.25  # Stop trading after 25% drawdown
    stop_loss_pct: Optional[float] = None  # None = no stop loss
    
    # Signal generation
    signal_threshold: float = 0.001  # 0.1% predicted return to trigger trade
    
    # Walk-forward validation
    train_period_years: int = 2
    validation_period_months: int = 3
    test_period_months: int = 3
    rolling_window: bool = True


@dataclass
class ServingConfig:
    """Model serving and API configuration"""
    
    # Caching
    cache_ttl_seconds: int = 300  # 5 minutes
    max_cache_size: int = 1000  # Maximum cached predictions
    
    # Prediction settings
    ensemble_weights: Dict[str, float] = field(default_factory=lambda: {
        "xgboost": 0.3,
        "lstm": 0.4,
        "tft": 0.3
    })
    
    # Response settings
    include_interpretability: bool = True
    confidence_threshold: float = 0.5  # Minimum confidence to return prediction


class Config:
    """Master configuration class"""
    
    def __init__(self):
        self.data = DataConfig()
        self.model = ModelConfig()
        self.nlp = NLPConfig()
        self.backtest = BacktestConfig()
        self.serving = ServingConfig()
    
    @property
    def root_dir(self) -> Path:
        """Get the Stock1 root directory"""
        return STOCK1_ROOT
    
    @property
    def ml_root_dir(self) -> Path:
        """Get the ml_prediction root directory"""
        return ML_PREDICTION_ROOT
    
    def __repr__(self) -> str:
        return (
            f"Config(\n"
            f"  Data: {self.data}\n"
            f"  Model: {self.model}\n"
            f"  NLP: {self.nlp}\n"
            f"  Backtest: {self.backtest}\n"
            f"  Serving: {self.serving}\n"
            f")"
        )


# Global config instance
config = Config()
