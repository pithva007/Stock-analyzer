"""
Configuration for ML Prediction Module
Centralized, versioned, reproducible settings for models, training, and serving.
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field


ML_PREDICTION_ROOT = Path(__file__).parent
PROJECT_ROOT = ML_PREDICTION_ROOT.parent
STOCK1_ROOT = PROJECT_ROOT  # Backward-compatible alias
MODULE_VERSION = "2.0.0"


def _default_start_date() -> str:
    return (datetime.now() - timedelta(days=5 * 365)).strftime("%Y-%m-%d")


def _default_end_date() -> str:
    return datetime.now().strftime("%Y-%m-%d")


@dataclass
class DataConfig:
    """Data collection and storage configuration."""

    storage_dir: Path = ML_PREDICTION_ROOT / "data" / "storage"
    cache_dir: Path = ML_PREDICTION_ROOT / "data" / "cache"

    # Dynamic rolling 5-year window (no stale hardcoded end date)
    default_start_date: str = field(default_factory=_default_start_date)
    default_end_date: str = field(default_factory=_default_end_date)
    frequency: str = "1d"

    news_lookback_days: int = 30
    max_headlines_per_day: int = 50

    technical_indicators: List[str] = field(default_factory=lambda: [
        "SMA_5", "SMA_10", "SMA_20", "SMA_50", "SMA_200",
        "EMA_12", "EMA_26",
        "RSI_14", "MACD", "BB_upper", "BB_lower", "ATR",
    ])
    lag_periods: List[int] = field(default_factory=lambda: [1, 2, 3, 5, 10])

    def __post_init__(self):
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelConfig:
    """Model architecture, versioning, and reproducible hyperparameters."""

    checkpoint_dir: Path = ML_PREDICTION_ROOT / "models" / "checkpoints"
    model_version: str = MODULE_VERSION
    schema_version: int = 2

    random_seed: int = 42
    device: str = "cpu"  # Auto-detects GPU in LSTMPredictor

    sequence_length: int = 60
    prediction_horizon: int = 1
    purge_gap_days: Optional[int] = None  # Defaults to prediction_horizon when None

    # XGBoost 2.x params (early_stopping_rounds belongs on constructor)
    xgb_params: Dict = field(default_factory=lambda: {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "tree_method": "hist",
    })

    # LSTM PyTorch 2.x params
    lstm_params: Dict = field(default_factory=lambda: {
        "hidden_size": 64,
        "num_layers": 2,
        "dropout": 0.2,
        "batch_size": 32,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "max_epochs": 40,
        "patience": 8,
    })

    def __post_init__(self):
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class NLPConfig:
    """NLP and FinBERT configuration."""

    finbert_model_name: str = "yiyanghkust/finbert-tone"
    finbert_cache_dir: Path = ML_PREDICTION_ROOT / "nlp" / "cache"

    embedding_dim: int = 768
    reduce_dim: bool = True
    reduced_dim: int = 32

    max_length: int = 512
    batch_size: int = 16
    aggregation_method: str = "mean"

    def __post_init__(self):
        self.finbert_cache_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class BacktestConfig:
    """Backtesting configuration."""

    commission_pct: float = 0.001
    slippage_pct: float = 0.0005
    position_sizing: str = "fixed"
    fixed_position_size: float = 1.0
    volatility_target: Optional[float] = 0.15
    max_drawdown_limit: float = 0.25
    stop_loss_pct: Optional[float] = None
    signal_threshold: float = 0.001
    train_period_years: int = 2
    validation_period_months: int = 3
    test_period_months: int = 3
    rolling_window: bool = True


@dataclass
class ServingConfig:
    """Model serving and API configuration."""

    cache_ttl_seconds: int = 300
    max_cache_size: int = 1000

    # Weights cover implemented model families only
    ensemble_weights: Dict[str, float] = field(default_factory=lambda: {
        "xgboost": 0.4,
        "lstm": 0.6,
    })

    include_interpretability: bool = True
    confidence_threshold: float = 0.5


class Config:
    """Master configuration class."""

    def __init__(self):
        self.data = DataConfig()
        self.model = ModelConfig()
        self.nlp = NLPConfig()
        self.backtest = BacktestConfig()
        self.serving = ServingConfig()

    @property
    def root_dir(self) -> Path:
        return PROJECT_ROOT

    @property
    def ml_root_dir(self) -> Path:
        return ML_PREDICTION_ROOT

    def __repr__(self) -> str:
        return (
            f"Config(\n"
            f"  version={MODULE_VERSION}\n"
            f"  Data: {self.data}\n"
            f"  Model: {self.model}\n"
            f"  NLP: {self.nlp}\n"
            f"  Backtest: {self.backtest}\n"
            f"  Serving: {self.serving}\n"
            f")"
        )


config = Config()
