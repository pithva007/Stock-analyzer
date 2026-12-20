import io
import math
import re
import base64
import pdfplumber
import nltk
import ssl
import logging
import pandas as pd
import numpy as np
import yfinance as yf
import time
from functools import lru_cache
from datetime import datetime, timedelta

# --- MATPLOTLIB SETUP (THE FIX) ---
import matplotlib
matplotlib.use('Agg') # Essential for running on a server/background
import matplotlib.pyplot as plt

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, File, UploadFile, HTTPException, WebSocket, WebSocketDisconnect, Depends
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from sqlalchemy.orm import Session
from typing import Optional, List, Dict
import asyncio
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Import configuration, database, and authentication
from config import settings
from database import init_db
from models import UserPortfolioHolding
from auth.routes import router as auth_router
from auth.security import get_current_user, get_db
from auth.models import AuthUser
from auth.rate_limiter import limiter, rate_limit_exceeded_handler, GENERAL_RATE_LIMIT, ML_RATE_LIMIT, CHATBOT_RATE_LIMIT
from auth.validators import FileUploadValidator
from slowapi.errors import RateLimitExceeded

# Import analytics modules
from analytics.trading_signals import TradingSignalEngine
from analytics.risk_volatility import RiskAnalyzer
from analytics.portfolio_optimizer import PortfolioOptimizer
from analytics.goal_planner import GoalPlanner
from analytics.comparison_engine import StockComparator
from analytics.sentiment_analyzer import SentimentAnalyzer, fetch_yahoo_news, parse_yahoo_news_items
from analytics.market_regime import MarketRegimeDetector
from analytics.backtest_engine import BacktestEngine
from analytics.live_data import LiveDataEngine, get_market_status, get_live_price, get_intraday_indicators
from analytics.intraday_signals import IntradaySignalEngine, get_intraday_signals
from explainability.explainer import ExplainabilityEngine
from schemas import (
    PortfolioOptimizationRequest, 
    StockComparisonRequest, 
    GoalPlanningRequest, 
    BacktestRequest
)

# Import chatbot modules
from chatbot.orchestrator import ChatOrchestrator

# Import Indian market routers
from routers.indices_router import router as indices_router

# --- LOGGING SETUP ---
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --- CONFIG ---
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# --- CONFIGURE YFINANCE SESSION TO BYPASS RATE LIMITING ---
try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    
    # Create a session with retry logic and custom headers
    yf_session = requests.Session()
    
    # Configure retry strategy
    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET", "OPTIONS"]
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    yf_session.mount("https://", adapter)
    yf_session.mount("http://", adapter)
    
    # Set headers to mimic browser
    yf_session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
        'Connection': 'keep-alive',
    })
    
    # Set as default yfinance session
    yf.set_tz_cache_location("/tmp/yfinance_cache")
    
    logger.info("✅ yfinance session configured with retry logic")
except Exception as e:
    logger.warning(f"⚠️ Could not configure yfinance session: {e}")

try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)
vader = SentimentIntensityAnalyzer()

# --- ATTEMPT XGBOOST (Hybrid Fallback) ---
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
    logger.info("✅ XGBoost detected. Using High-Precision Model.")
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("⚠️ XGBoost not found. Falling back to Random Forest.")
except Exception as e:
    XGBOOST_AVAILABLE = False
    logger.warning(f"⚠️ XGBoost Error ({e}). Falling back to Random Forest.")

@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.validate_security()
    init_db()
    logger.info("✅ Database initialized and security settings validated")
    yield

app = FastAPI(
    title="Zenith Pro AI", 
    description="High-Performance Financial Dashboard with AI-Powered Analytics",
    version="2.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=lifespan
)
templates = Jinja2Templates(directory="templates")

# --- RATE LIMITING SETUP ---
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)

# --- CHATBOT INITIALIZATION (will be initialized after analytics engines) ---
chatbot_orchestrator = None

# --- CORS SETUP ---
allow_wildcard_origin = "*" in settings.ALLOWED_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=not allow_wildcard_origin,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- INCLUDE AUTHENTICATION ROUTES ---
app.include_router(auth_router)

# --- INCLUDE INDIAN MARKET ROUTES ---
app.include_router(indices_router, prefix="/api/v1")

# --- MOUNT STATIC FILES (for chatbot.js and other assets) ---
app.mount("/templates", StaticFiles(directory="templates"), name="templates")

# --- CACHE SETUP ---
analysis_cache = {}
CACHE_TTL = 300  # 5 minutes

# --- ENHANCED SYMBOL MAPPING ---
SYMBOL_MAP = {
    "WAAREEENERGIES": "WAAREEENER.NS", "RELIANCE INDUSTR": "RELIANCE.NS",
    "TATA TECHNOLOGIES": "TATATECH.NS", "IRB INFRA": "IRB.NS", 
    "JIO FINANCIAL": "JIOFIN.NS", "NHPC LIMITED": "NHPC.NS",
    "HDFC BANK": "HDFCBANK.NS", "BAJAJ FINANCE": "BAJFINANCE.NS",
    "AVANTEL": "AVANTEL.NS", "IREDA": "IREDA.NS", "ZOMATO": "ZOMATO.NS",
    "TATA STEEL": "TATASTEEL.NS", "INFOSYS": "INFY.NS", "TCS": "TCS.NS",
    "ICICI BANK": "ICICIBANK.NS", "WIPRO": "WIPRO.NS", "BHARTI AIRTEL": "BHARTIARTL.NS",
    "ITC": "ITC.NS", "HINDALCO": "HINDALCO.NS", "TATA MOTORS": "TATAMOTORS.NS",
    "MARUTI": "MARUTI.NS", "NTPC": "NTPC.NS", "POWERGRID": "POWERGRID.NS",
    "ONGC": "ONGC.NS", "COAL INDIA": "COALINDIA.NS", "SBI": "SBIN.NS"
}

# Common suffixes to remove
COMMON_SUFFIXES = ['LTD', 'LIMITED', 'INDIA', 'EQ', 'INDUSTRIES', 'CORPORATION', 'CORP', 'PVT', 'PRIVATE']

# --- DATA MODELS ---
class AnalysisRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=50)
    buy_price: Optional[float] = Field(0.0, ge=0.0)
    
    @validator('ticker')
    def validate_ticker(cls, v):
        return v.upper().strip()

# --- HELPERS ---
def _safe_finite_float(val) -> Optional[float]:
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None

def fmt_cr(val):
    num = _safe_finite_float(val)
    if num is None or num == 0:
        return "-"
    return f"₹{num/1e7:,.2f} Cr"

def fmt_pct(val):
    """Format a decimal ratio (e.g., 0.0876 -> '8.76%')."""
    num = _safe_finite_float(val)
    if num is None:
        return "-"
    return f"{num*100:.2f}%"

def fmt_pct_points(val):
    """Format a value already expressed in percentage points (e.g., 0.48 -> '0.48%')."""
    num = _safe_finite_float(val)
    if num is None:
        return "N/A"
    return f"{num:.2f}%"

def fmt_currency(val):
    num = _safe_finite_float(val)
    if num is None or num == 0:
        return "₹0"
    if abs(num) >= 1e7:
        return f"₹{num/1e7:.2f} Cr"
    if abs(num) >= 1e5:
        return f"₹{num/1e5:.2f} L"
    return f"₹{num:,.2f}"

def _latest_statement_value(df: Optional[pd.DataFrame], row_names: List[str]) -> Optional[float]:
    """Extract the most recent finite value for the first matching row label."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    for col_idx in range(df.shape[1]):
        col = df.iloc[:, col_idx]
        for label in row_names:
            if label in col.index:
                val = _safe_finite_float(col.loc[label])
                if val is not None:
                    return val
    return None

def compute_dividend_yield_pct(info: Dict, current_price: Optional[float]) -> Optional[float]:
    """
    Compute annualized dividend yield in percentage points (e.g. 0.48 means 0.48%).
    Prefers dividendRate / current_price * 100 when available; otherwise uses
    yfinance 1.x `dividendYield` directly (already expressed in percentage points).
    Returns None when data is missing or invalid.
    """
    if not isinstance(info, dict):
        return None
    price = _safe_finite_float(current_price)
    if price is None or price <= 0:
        price = _safe_finite_float(info.get('currentPrice') or info.get('regularMarketPrice'))

    div_rate = _safe_finite_float(info.get('dividendRate'))
    if div_rate is not None and div_rate >= 0 and price is not None and price > 0:
        if div_rate == 0:
            raw_dy = _safe_finite_float(info.get('dividendYield'))
            return raw_dy if (raw_dy is not None and raw_dy >= 0) else 0.0
        return (div_rate / price) * 100.0

    # In yfinance 1.x, dividendYield is already in percentage points (e.g., 0.48 for 0.48%).
    raw_dy = _safe_finite_float(info.get('dividendYield'))
    if raw_dy is not None and raw_dy >= 0:
        return raw_dy
    return None

def compute_roce_pct(
    info: Dict,
    financials: Optional[pd.DataFrame],
    balance_sheet: Optional[pd.DataFrame],
) -> Optional[float]:
    """
    Compute Return on Capital Employed (ROCE) in percentage points:
        ROCE = EBIT / (Total Assets - Current Liabilities) * 100
    Never substitutes ROA (`returnOnAssets`). Returns None when unavailable.
    """
    ebit = _latest_statement_value(financials, ['EBIT', 'Operating Income'])
    total_assets = _latest_statement_value(balance_sheet, ['Total Assets'])
    current_liabilities = _latest_statement_value(balance_sheet, ['Current Liabilities'])

    if ebit is None or total_assets is None or current_liabilities is None:
        return None

    capital_employed = total_assets - current_liabilities
    if capital_employed <= 0:
        return None

    roce = (ebit / capital_employed) * 100.0
    return roce if math.isfinite(roce) else None

def compute_face_value(info: Dict, balance_sheet: Optional[pd.DataFrame]) -> Optional[float]:
    """
    Compute Face Value (par value) per share from balance sheet equity share capital:
        Face Value = Capital Stock / Share Issued
    Only returns a value when trading currency and financialCurrency match so a
    foreign-currency balance sheet (e.g., USD) is never mislabeled in INR.
    """
    if not isinstance(info, dict):
        return None
    trade_currency = str(info.get('currency') or '').strip().upper()
    fin_currency = str(info.get('financialCurrency') or '').strip().upper()
    if not trade_currency or not fin_currency or trade_currency != fin_currency:
        return None

    share_capital = _latest_statement_value(balance_sheet, ['Capital Stock', 'Common Stock'])
    shares = _latest_statement_value(balance_sheet, ['Share Issued', 'Ordinary Shares Number'])
    if share_capital is None or shares is None or share_capital <= 0 or shares <= 0:
        return None

    fv = share_capital / shares
    if not math.isfinite(fv) or fv <= 0:
        return None
    return fv

def format_face_value(fv: Optional[float], currency: Optional[str]) -> str:
    if fv is None or not math.isfinite(fv) or fv <= 0:
        return "N/A"
    sym = "₹" if str(currency or "INR").upper() == "INR" else f"{str(currency).upper()} "
    rounded = round(fv)
    if rounded > 0 and abs(fv - rounded) / rounded <= 0.02:
        return f"{sym}{rounded}"
    return f"{sym}{fv:.2f}"

def compute_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """Standard On-Balance Volume: +volume on up days, -volume on down days, 0 on flat."""
    close_s = close.astype(float)
    vol_s = volume.astype(float).fillna(0.0)
    direction = np.sign(close_s.diff()).fillna(0.0)
    return (vol_s * direction).cumsum()

# --- CACHE HELPERS ---
def get_cache_key(ticker: str, buy_price: float) -> str:
    return f"{ticker}_{buy_price}"

def get_cached_analysis(ticker: str, buy_price: float):
    key = get_cache_key(ticker, buy_price)
    if key in analysis_cache:
        cached_data, timestamp = analysis_cache[key]
        if time.time() - timestamp < CACHE_TTL:
            logger.info(f"Cache hit for {ticker}")
            return cached_data
    return None

def set_cached_analysis(ticker: str, buy_price: float, data: dict):
    key = get_cache_key(ticker, buy_price)
    analysis_cache[key] = (data, time.time())

# --- ML PIPELINE CONSTANTS (Single source of truth for evaluation & live inference) ---
ENSEMBLE_XGB_WEIGHT = 0.6
ENSEMBLE_RF_WEIGHT = 0.4
PREDICTION_HORIZON_SHORT = 7
PREDICTION_HORIZON_LONG = 30
MIN_OHLCV_ROWS_FOR_ANALYSIS = 320

MODEL_FEATURES = [
    'RSI', 'MACD_Pct', 'MACD_Signal_Pct',
    'Price_to_SMA10', 'Price_to_SMA50', 'Price_to_SMA200',
    'BB_Position', 'BB_Width', 'ATR_Pct',
    'Stoch_K', 'Stoch_D', 'ADX', 'Volume_Ratio',
    'Momentum', 'ROC', 'Price_Change', 'Price_Change_5', 'Volatility_Ratio',
    'Price_vs_Resistance', 'Price_vs_Support', 'Williams_R', 'Price_Position',
    'Return_1d', 'Return_3d', 'Return_5d', 'Return_20d',
    'Trend_Strength', 'Long_Trend', 'Distance_from_BB_Mid',
    'OBV_Change', 'Body_Size', 'Upper_Shadow', 'Lower_Shadow',
]


def validate_price_history(hist: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Validate OHLCV DataFrame, removing invalid/non-positive price rows."""
    required_cols = {'Open', 'High', 'Low', 'Close', 'Volume'}
    if hist is None or not isinstance(hist, pd.DataFrame) or hist.empty:
        return pd.DataFrame()
    if not required_cols.issubset(set(hist.columns)):
        return pd.DataFrame()

    df = hist.copy()
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=['Open', 'High', 'Low', 'Close'])
    df = df[(df['Close'] > 0) & (df['Open'] > 0) & (df['High'] > 0) & (df['Low'] > 0)]
    df['Volume'] = df['Volume'].fillna(0.0).clip(lower=0.0)
    df = df.sort_index()
    return df


def build_feature_frame(hist: pd.DataFrame) -> pd.DataFrame:
    """Build stationary technical indicators and corrected OBV from validated OHLCV data."""
    df = hist.copy()
    close = df['Close'].astype(float)
    high = df['High'].astype(float)
    low = df['Low'].astype(float)
    open_p = df['Open'].astype(float)
    volume = df['Volume'].astype(float)

    # Moving Averages
    df['SMA_10'] = close.rolling(window=10).mean()
    df['SMA_50'] = close.rolling(window=50).mean()
    df['SMA_200'] = close.rolling(window=200).mean()

    # Relative ratios to moving averages (stationary)
    df['Price_to_SMA10'] = (close / df['SMA_10']) - 1.0
    df['Price_to_SMA50'] = (close / df['SMA_50']) - 1.0
    df['Price_to_SMA200'] = (close / df['SMA_200']) - 1.0

    # RSI (safe division when loss == 0)
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    df['RSI'] = np.where(
        loss == 0,
        np.where(gain > 0, 100.0, 50.0),
        100.0 - (100.0 / (1.0 + rs)),
    )

    # MACD (both raw for display and normalized % for ML)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    df['MACD'] = ema_12 - ema_26
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Pct'] = df['MACD'] / close
    df['MACD_Signal_Pct'] = df['MACD_Signal'] / close

    # Bollinger Bands
    df['BB_Mid'] = close.rolling(window=20).mean()
    df['BB_Std'] = close.rolling(window=20).std()
    df['BB_Up'] = df['BB_Mid'] + (2.0 * df['BB_Std'])
    df['BB_Low'] = df['BB_Mid'] - (2.0 * df['BB_Std'])
    bb_range = (df['BB_Up'] - df['BB_Low']).replace(0.0, np.nan)
    df['BB_Position'] = ((close - df['BB_Low']) / bb_range).fillna(0.5)
    df['BB_Width'] = (df['BB_Up'] - df['BB_Low']) / close
    df['Distance_from_BB_Mid'] = (close - df['BB_Mid']) / close * 100.0

    # ATR
    high_low = high - low
    high_close = (high - close.shift(1)).abs()
    low_close = (low - close.shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['ATR'] = true_range.rolling(14).mean()
    df['ATR_Pct'] = df['ATR'] / close

    # Stochastic Oscillator & Williams %R (safe when range == 0)
    low_14 = low.rolling(window=14).min()
    high_14 = high.rolling(window=14).max()
    range_14 = (high_14 - low_14).replace(0.0, np.nan)
    df['Stoch_K'] = (100.0 * ((close - low_14) / range_14)).fillna(50.0)
    df['Stoch_D'] = df['Stoch_K'].rolling(window=3).mean()
    df['Williams_R'] = (((high_14 - close) / range_14) * -100.0).fillna(-50.0)
    df['Price_Position'] = (100.0 * ((close - low_14) / range_14)).fillna(50.0)

    # ADX (safe division)
    plus_dm = high.diff().clip(lower=0.0)
    minus_dm = (-low.diff()).clip(lower=0.0)
    atr_safe = df['ATR'].replace(0.0, np.nan)
    plus_di = 100.0 * (plus_dm.rolling(14).mean() / atr_safe)
    minus_di = 100.0 * (minus_dm.rolling(14).mean() / atr_safe)
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / di_sum).fillna(0.0)
    df['ADX'] = dx.rolling(14).mean()

    # Volume indicators (safe when volume SMA == 0)
    df['Volume_SMA'] = volume.rolling(window=20).mean()
    df['Volume_Ratio'] = np.where(df['Volume_SMA'] > 0, volume / df['Volume_SMA'], 1.0)

    # Corrected On-Balance Volume (+vol on up, -vol on down, 0 on flat)
    df['OBV'] = compute_obv(close, volume)
    obv_prev = df['OBV'].shift(5)
    df['OBV_Change'] = np.where(
        obv_prev.abs() > 0,
        (df['OBV'] - obv_prev) / obv_prev.abs(),
        0.0,
    )

    # Returns & momentum
    df['Return_1d'] = close.pct_change(1)
    df['Return_3d'] = close.pct_change(3)
    df['Return_5d'] = close.pct_change(5)
    df['Return_20d'] = close.pct_change(20)
    df['Momentum'] = close.pct_change(10)
    df['ROC'] = df['Momentum'] * 100.0
    df['Price_Change'] = df['Return_1d']
    df['Price_Change_5'] = df['Return_5d']

    # Volatility & support/resistance
    df['Volatility'] = close.rolling(20).std()
    df['Volatility_Ratio'] = df['Volatility'] / close
    df['Resistance'] = high.rolling(20).max()
    df['Support'] = low.rolling(20).min()
    df['Price_vs_Resistance'] = (close - df['Resistance']) / df['Resistance']
    df['Price_vs_Support'] = (close - df['Support']) / df['Support']

    # Trend strength
    df['Trend_Strength'] = (close - df['SMA_50']) / df['SMA_50'] * 100.0
    df['Long_Trend'] = (df['SMA_50'] - df['SMA_200']) / df['SMA_200'] * 100.0

    # Candlestick features
    df['Body_Size'] = (close - open_p).abs() / close * 100.0
    df['Upper_Shadow'] = (high - df[['Close', 'Open']].max(axis=1)) / close * 100.0
    df['Lower_Shadow'] = (df[['Close', 'Open']].min(axis=1) - low) / close * 100.0

    # Forward simple return targets (stationary, scale-invariant)
    df['Target_7D_Ret'] = (close.shift(-PREDICTION_HORIZON_SHORT) - close) / close
    df['Target_30D_Ret'] = (close.shift(-PREDICTION_HORIZON_LONG) - close) / close

    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def purged_chronological_split(
    n_samples: int,
    purge_gap: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Dict[str, slice]:
    """
    Create chronological train / validation / test slices with purge gaps of `purge_gap`
    rows between splits so overlapping H-day forward return labels never leak across boundaries.
    Allocates proportions from `usable = n_samples - 2 * purge_gap` so the test split is not
    starved by the purge gaps.
    """
    if purge_gap < 0:
        raise ValueError("purge_gap must be non-negative")
    usable = n_samples - (2 * purge_gap)
    if usable <= 0:
        raise ValueError(
            f"Insufficient samples ({n_samples}) for purged split with purge_gap={purge_gap}."
        )
    train_end = int(usable * train_ratio)
    val_size = int(usable * val_ratio)
    val_start = train_end + purge_gap
    val_end = val_start + val_size
    test_start = val_end + purge_gap
    test_size = n_samples - test_start

    if train_end < 60 or val_size < 20 or test_size < 20:
        raise ValueError(
            f"Insufficient samples ({n_samples}) for purged split with purge_gap={purge_gap}."
        )

    return {
        'train': slice(0, train_end),
        'val': slice(val_start, val_end),
        'test': slice(test_start, n_samples),
    }


def _predict_ensemble(model_bundle, X: pd.DataFrame) -> np.ndarray:
    """Apply the exact same ensemble weights for test evaluation and live prediction."""
    if isinstance(model_bundle, dict) and model_bundle.get('ensemble'):
        xgb_pred = model_bundle['xgb'].predict(X)
        rf_pred = model_bundle['rf'].predict(X)
        return (ENSEMBLE_XGB_WEIGHT * xgb_pred) + (ENSEMBLE_RF_WEIGHT * rf_pred)
    return model_bundle.predict(X)


def train_and_evaluate_return_model(
    df: pd.DataFrame,
    feature_cols: List[str],
    horizon_days: int,
    target_col: str,
    current_features: pd.DataFrame,
) -> Dict:
    """
    Train XGBoost + RandomForest (or RF fallback) on forward return target using a
    purged chronological train/val/test split. `X_test` is NEVER used for early stopping,
    and out-of-sample directional accuracy is NEVER clamped.
    """
    valid = df.dropna(subset=feature_cols + [target_col])
    splits = purged_chronological_split(len(valid), purge_gap=horizon_days)

    X = valid[feature_cols]
    y = valid[target_col]

    X_train, y_train = X.iloc[splits['train']], y.iloc[splits['train']]
    X_val, y_val = X.iloc[splits['val']], y.iloc[splits['val']]
    X_test, y_test = X.iloc[splits['test']], y.iloc[splits['test']]

    model_bundle = None
    used_model = "RandomForest"

    if XGBOOST_AVAILABLE:
        try:
            xgb_model = XGBRegressor(
                n_estimators=400,
                learning_rate=0.03,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=5,
                reg_alpha=0.1,
                reg_lambda=1.0,
                n_jobs=-1,
                random_state=42,
                tree_method='hist',
                early_stopping_rounds=30,
            )
            # Early stopping uses VALIDATION set only — never held-out test set!
            xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

            rf_model = RandomForestRegressor(
                n_estimators=300,
                max_depth=10,
                min_samples_split=6,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1,
            )
            rf_model.fit(X_train, y_train)

            model_bundle = {'xgb': xgb_model, 'rf': rf_model, 'ensemble': True}
            used_model = "Ensemble (XGBoost+RF)"
        except Exception as exc:
            logger.warning(f"Ensemble training failed for {horizon_days}D horizon: {exc}")
            model_bundle = None

    if model_bundle is None:
        rf_model = RandomForestRegressor(
            n_estimators=400,
            max_depth=10,
            min_samples_split=6,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        )
        rf_model.fit(X_train, y_train)
        model_bundle = rf_model
        used_model = "RandomForest"

    # Held-out out-of-sample evaluation (single shared ensemble weight function)
    pred_test = _predict_ensemble(model_bundle, X_test)
    actual_vals = y_test.to_numpy(dtype=float)

    actual_dir = (actual_vals > 0).astype(int)
    pred_dir = (pred_test > 0).astype(int)
    directional_accuracy = float((actual_dir == pred_dir).mean() * 100.0)
    baseline_up_rate = float(actual_dir.mean() * 100.0)

    mae_ret = float(mean_absolute_error(actual_vals, pred_test))
    rmse_ret = float(np.sqrt(np.mean((actual_vals - pred_test) ** 2)))
    r2 = float(r2_score(actual_vals, pred_test)) if len(actual_vals) > 1 and np.std(actual_vals) > 0 else 0.0
    residual_std = float(np.std(actual_vals - pred_test))

    # Live forward return prediction using the exact same ensemble weights
    pred_return = float(_predict_ensemble(model_bundle, current_features)[0])

    # Honest confidence bucket based on actual out-of-sample directional accuracy
    if directional_accuracy >= 65.0 and len(X_test) >= 50:
        confidence_label = "HIGH"
    elif directional_accuracy >= 52.0:
        confidence_label = "MEDIUM"
    else:
        confidence_label = "LOW"

    weights_used = (
        {"xgboost": ENSEMBLE_XGB_WEIGHT, "random_forest": ENSEMBLE_RF_WEIGHT}
        if isinstance(model_bundle, dict) and model_bundle.get('ensemble')
        else {"random_forest": 1.0}
    )

    return {
        "predicted_return": pred_return,
        "residual_std": residual_std,
        "directional_accuracy": directional_accuracy,
        "confidence_label": confidence_label,
        "model_type": used_model,
        "weights": weights_used,
        "metrics": {
            "directional_accuracy_pct": round(directional_accuracy, 2),
            "baseline_up_rate_pct": round(baseline_up_rate, 2),
            "mae_return_pct": round(mae_ret * 100.0, 2),
            "rmse_return_pct": round(rmse_ret * 100.0, 2),
            "r2": round(r2, 4) if math.isfinite(r2) else None,
            "train_samples": int(len(X_train)),
            "val_samples": int(len(X_val)),
            "test_samples": int(len(X_test)),
            "purge_gap_days": int(horizon_days),
        },
    }


# --- REAL STOCK DATA FETCHER (NO SYNTHETIC FALLBACK) ---
def fetch_stock_data_with_status(ticker: str, max_retries: int = 3):
    """
    Fetch real historical stock data from yfinance with retries and .NS/.BO suffix fallback.
    Never fabricates synthetic or random-walk prices.

    Returns:
        (stock, hist_df, status, message) where status is 'ok', 'insufficient_data', or 'unavailable'.
    """
    last_error = None
    candidates = [ticker]
    if ticker.endswith('.NS'):
        candidates.append(ticker.replace('.NS', '.BO'))
    elif ticker.endswith('.BO'):
        candidates.append(ticker.replace('.BO', '.NS'))

    for attempt in range(max_retries):
        had_provider_error = False
        for candidate in candidates:
            try:
                stock = yf.Ticker(candidate)
                hist = stock.history(period="5y")
                validated = validate_price_history(hist)
                if not validated.empty and len(validated) >= 50:
                    return stock, validated, "ok", None
                if candidate != ticker:
                    logger.info(f"Tried alternative exchange {candidate}: insufficient valid rows ({len(validated)})")
            except Exception as e:
                had_provider_error = True
                last_error = str(e)
                logger.warning(f"yfinance attempt {attempt + 1} failed for {candidate}: {last_error}")

        if not had_provider_error:
            return None, None, "insufficient_data", (
                f"Insufficient real historical market data for {ticker}. "
                "Symbol may be invalid, delisted, or too newly listed."
            )
        if attempt < max_retries - 1:
            time.sleep(1)

    return None, None, "unavailable", (
        f"Real market data provider is currently unavailable for {ticker}. Please try again later."
    )


def fetch_stock_data(ticker: str, max_retries: int = 3):
    """Backward-compatible wrapper returning (stock, hist) from real market data only."""
    stock, hist, _status, _msg = fetch_stock_data_with_status(ticker, max_retries=max_retries)
    return stock, hist


# --- CORE LOGIC ---
def run_analysis_logic(ticker: str, buy_price: float):
    buy_price_val = _safe_finite_float(buy_price)
    if buy_price_val is None or buy_price_val < 0:
        return {"status": "invalid_data", "error": "buy_price must be a finite non-negative number."}

    # Check cache first
    cached_result = get_cached_analysis(ticker, buy_price_val)
    if cached_result:
        return cached_result

    try:
        logger.info(f"Analyzing {ticker}...")

        # Fetch REAL market data (no synthetic/random-walk fallback)
        stock, hist, fetch_status, fetch_msg = fetch_stock_data_with_status(ticker)

        if stock is None or hist is None or fetch_status != "ok":
            return {
                "status": fetch_status if fetch_status != "ok" else "insufficient_data",
                "error": fetch_msg or f"Insufficient real historical data for {ticker}.",
            }

        try:
            info = stock.info
        except Exception as exc:
            logger.warning(f"Failed to fetch info for {ticker}: {exc}")
            info = {}
        if not isinstance(info, dict):
            info = {}

        df = validate_price_history(hist)
        if len(df) < MIN_OHLCV_ROWS_FOR_ANALYSIS:
            return {
                "status": "insufficient_data",
                "error": (
                    f"Insufficient real price history for {ticker}: {len(df)} valid trading days available. "
                    f"Return-based ML evaluation with purged train/validation/test splits requires at least "
                    f"{MIN_OHLCV_ROWS_FOR_ANALYSIS} trading days."
                ),
            }

        curr_price = _safe_finite_float(df['Close'].iloc[-1])
        if curr_price is None or curr_price <= 0:
            return {
                "status": "invalid_data",
                "error": f"Invalid latest closing price for {ticker}.",
            }

        buy_price = buy_price_val if buy_price_val > 0 else curr_price

        # --- A. FEATURE ENGINEERING (STATIONARY FEATURES + CORRECTED OBV) ---
        df = build_feature_frame(df)

        # Validate latest row has all finite ML features
        latest_features = df[MODEL_FEATURES].iloc[[-1]]
        if latest_features.isna().any(axis=None):
            return {
                "status": "insufficient_data",
                "error": f"Insufficient valid indicator history for {ticker} to compute ML features.",
            }

        # --- B & C. RETURN-BASED ENSEMBLE TRAINING (PURGED CHRONOLOGICAL SPLITS) ---
        try:
            res_7d = train_and_evaluate_return_model(
                df=df,
                feature_cols=MODEL_FEATURES,
                horizon_days=PREDICTION_HORIZON_SHORT,
                target_col='Target_7D_Ret',
                current_features=latest_features,
            )
            res_30d = train_and_evaluate_return_model(
                df=df,
                feature_cols=MODEL_FEATURES,
                horizon_days=PREDICTION_HORIZON_LONG,
                target_col='Target_30D_Ret',
                current_features=latest_features,
            )
        except ValueError as ve:
            return {
                "status": "insufficient_data",
                "error": f"Insufficient history for {ticker} after purging overlapping targets: {ve}",
            }

        used_model = res_7d['model_type']
        accuracy_7d = res_7d['directional_accuracy']
        accuracy_30d = res_30d['directional_accuracy']

        # --- D. RECONSTRUCT PRICE TARGETS & 95% INTERVALS FROM RETURN FORECASTS ---
        pred_ret_7d = res_7d['predicted_return']
        pred_ret_30d = res_30d['predicted_return']
        std_ret_7d = res_7d['residual_std']
        std_ret_30d = res_30d['residual_std']

        pred_price_7d = max(0.0, curr_price * (1.0 + pred_ret_7d))
        pred_price_30d = max(0.0, curr_price * (1.0 + pred_ret_30d))

        pred_price_7d_upper = max(0.0, curr_price * (1.0 + pred_ret_7d + 1.96 * std_ret_7d))
        pred_price_7d_lower = max(0.0, curr_price * (1.0 + pred_ret_7d - 1.96 * std_ret_7d))
        pred_price_30d_upper = max(0.0, curr_price * (1.0 + pred_ret_30d + 1.96 * std_ret_30d))
        pred_price_30d_lower = max(0.0, curr_price * (1.0 + pred_ret_30d - 1.96 * std_ret_30d))

        upside_pct_7d = pred_ret_7d * 100.0
        upside_pct_30d = pred_ret_30d * 100.0

        # Use clean non-NaN tail for scoring/charting
        df_plot_base = df.dropna(subset=['SMA_50', 'SMA_200', 'BB_Up', 'BB_Low', 'RSI', 'MACD', 'MACD_Signal', 'Stoch_K', 'ADX', 'Volume_Ratio'])
        if df_plot_base.empty:
            return {
                "status": "insufficient_data",
                "error": f"Insufficient technical indicator history for {ticker}.",
            }
        df = df_plot_base

        # --- E. SCORING SYSTEM ---
        score = 50
        pros, cons = [], []
        
        # 1. Trend (Weight: 15)
        if df['SMA_50'].iloc[-1] > df['SMA_200'].iloc[-1]:
            score += 15
            pros.append("Long-term Uptrend (Golden Cross)")
        else:
            score -= 15
            cons.append("Long-term Downtrend (Death Cross)")
            
        # 2. Position (Weight: 10)
        if curr_price > df['SMA_50'].iloc[-1]:
            score += 10
            pros.append("Price > 50-Day SMA")
        else:
            score -= 10
            cons.append("Price < 50-Day SMA")
            
        # 3. Momentum (Weight: 10)
        if df['MACD'].iloc[-1] > df['MACD_Signal'].iloc[-1]:
            score += 10
            pros.append("MACD Buy Signal")
        else:
            score -= 10
            cons.append("MACD Sell Signal")
            
        # 4. RSI (Weight: 15)
        rsi_val = df['RSI'].iloc[-1]
        if rsi_val < 30:
            score += 15
            pros.append(f"Oversold (RSI {rsi_val:.0f})")
        elif rsi_val > 70:
            score -= 15
            cons.append(f"Overbought (RSI {rsi_val:.0f})")
            
        # 5. Stochastic (Weight: 5)
        stoch_k = df['Stoch_K'].iloc[-1]
        if stoch_k < 20:
            score += 5
            pros.append(f"Oversold (Stoch {stoch_k:.0f})")
        elif stoch_k > 80:
            score -= 5
            cons.append(f"Overbought (Stoch {stoch_k:.0f})")
        
        # 6. ADX Trend Strength (Weight: 5)
        adx_val = df['ADX'].iloc[-1]
        if adx_val > 25:
            score += 5
            pros.append(f"Strong Trend (ADX {adx_val:.0f})")
        elif adx_val < 20:
            score -= 5
            cons.append(f"Weak Trend (ADX {adx_val:.0f})")
        
        # 7. Volume Analysis (Weight: 5)
        vol_ratio = df['Volume_Ratio'].iloc[-1]
        if vol_ratio > 1.5:
            score += 5
            pros.append(f"High Volume ({vol_ratio:.1f}x avg)")
        elif vol_ratio < 0.5:
            score -= 5
            cons.append(f"Low Volume ({vol_ratio:.1f}x avg)")
        
        # 8. AI Prediction (Weight: 20)
        if upside_pct_7d > 3:
            score += 20
            pros.append(f"AI 7D ({used_model}): +{upside_pct_7d:.1f}% Upside")
        elif upside_pct_7d < -2:
            score -= 20
            cons.append(f"AI 7D ({used_model}): {upside_pct_7d:.1f}% Downside")
        
        if upside_pct_30d > 5:
            score += 5
            pros.append(f"AI 30D: +{upside_pct_30d:.1f}% Upside")
        elif upside_pct_30d < -5:
            score -= 5
            cons.append(f"AI 30D: {upside_pct_30d:.1f}% Downside")
            
        score = max(5, min(95, score))
        if score >= 65: verdict, v_cls = "STRONG BUY 🚀", "buy"
        elif score <= 35: verdict, v_cls = "EXIT NOW ❌", "sell"
        else: verdict, v_cls = "HOLD ✋", "wait"

        # --- F. PROFESSIONAL TRADINGVIEW-STYLE CHART ---
        img = io.BytesIO()
        try:
            # Use dark theme like TradingView
            plt.style.use('dark_background')
            
            # Create figure with 2 subplots: Price (larger) + Volume (smaller)
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), dpi=120, 
                                           gridspec_kw={'height_ratios': [4, 1]}, sharex=True)
            fig.patch.set_facecolor('#131722')  # TradingView dark background
            ax1.set_facecolor('#131722')
            ax2.set_facecolor('#131722')
            
            plot_df = df.iloc[-120:]  # Last 120 days for cleaner view
            dates = plot_df.index
            
            # --- CANDLESTICK CHART ---
            # Calculate candlestick colors
            colors = ['#26a69a' if c >= o else '#ef5350' for o, c in zip(plot_df['Open'], plot_df['Close'])]
            
            # Draw candlestick wicks (high-low lines)
            for i, (date, row) in enumerate(plot_df.iterrows()):
                color = '#26a69a' if row['Close'] >= row['Open'] else '#ef5350'
                ax1.plot([date, date], [row['Low'], row['High']], color=color, linewidth=0.8)
            
            # Draw candlestick bodies
            width = pd.Timedelta(days=0.6)
            for i, (date, row) in enumerate(plot_df.iterrows()):
                color = '#26a69a' if row['Close'] >= row['Open'] else '#ef5350'
                bottom = min(row['Open'], row['Close'])
                height = abs(row['Close'] - row['Open'])
                ax1.bar(date, height, bottom=bottom, width=width, color=color, edgecolor=color, linewidth=0.5)
            
            # Moving Averages (smooth lines, no dots)
            ax1.plot(dates, plot_df['SMA_50'], color='#f59e0b', linewidth=1.5, label='MA 50', alpha=0.9)
            ax1.plot(dates, plot_df['SMA_200'], color='#8b5cf6', linewidth=1.5, label='MA 200', alpha=0.9)
            
            # Bollinger Bands (subtle fill)
            ax1.fill_between(dates, plot_df['BB_Up'], plot_df['BB_Low'], color='#3b82f6', alpha=0.1)
            ax1.plot(dates, plot_df['BB_Up'], color='#3b82f6', linewidth=0.8, linestyle='--', alpha=0.5)
            ax1.plot(dates, plot_df['BB_Low'], color='#3b82f6', linewidth=0.8, linestyle='--', alpha=0.5)
            
            # Forecast lines (clean, no dots/markers)
            last_date = dates[-1]
            future_date_7d = last_date + pd.Timedelta(days=7)
            future_date_30d = last_date + pd.Timedelta(days=30)
            color_7d = '#26a69a' if upside_pct_7d > 0 else '#ef5350'
            color_30d = '#26a69a' if upside_pct_30d > 0 else '#ef5350'
            ax1.plot([last_date, future_date_7d], [curr_price, pred_price_7d], color=color_7d, 
                    linewidth=2, linestyle='--', label=f'7D Target: ₹{pred_price_7d:.2f}')
            ax1.plot([last_date, future_date_30d], [curr_price, pred_price_30d], color=color_30d, 
                    linewidth=1.5, linestyle=':', alpha=0.7, label=f'30D Target: ₹{pred_price_30d:.2f}')
            
            # Current price line (horizontal dashed)
            ax1.axhline(y=curr_price, color='#ffffff', linewidth=0.8, linestyle='--', alpha=0.5)
            
            # Price label on right side
            ax1.annotate(f'₹{curr_price:.2f}', xy=(dates[-1], curr_price), 
                        xytext=(5, 0), textcoords='offset points',
                        fontsize=10, fontweight='bold', color='#ffffff',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='#2563eb', edgecolor='none'))
            
            # OHLC info box (top left)
            ohlc_text = f"O: ₹{plot_df['Open'].iloc[-1]:.2f}  H: ₹{plot_df['High'].iloc[-1]:.2f}  L: ₹{plot_df['Low'].iloc[-1]:.2f}  C: ₹{plot_df['Close'].iloc[-1]:.2f}"
            ax1.text(0.01, 0.97, ohlc_text, transform=ax1.transAxes, fontsize=9, 
                    color='#94a3b8', verticalalignment='top', fontfamily='monospace')
            
            # Legend (compact)
            ax1.legend(loc='upper right', fontsize=8, framealpha=0.3, facecolor='#1e293b')
            
            # Title
            ax1.set_title(f'{ticker}  •  {used_model}', fontweight='bold', loc='left', 
                         fontsize=14, color='#ffffff', pad=10)
            
            # Grid
            ax1.grid(True, which='major', color='#2d3748', linewidth=0.5, alpha=0.5)
            ax1.tick_params(colors='#94a3b8', labelsize=8)
            ax1.spines['top'].set_visible(False)
            ax1.spines['right'].set_visible(False)
            ax1.spines['bottom'].set_color('#2d3748')
            ax1.spines['left'].set_color('#2d3748')
            
            # --- VOLUME CHART ---
            # Volume bars colored by price movement
            vol_colors = ['#26a69a' if c >= o else '#ef5350' for o, c in zip(plot_df['Open'], plot_df['Close'])]
            ax2.bar(dates, plot_df['Volume'], width=width, color=vol_colors, alpha=0.7)
            
            # Volume moving average
            vol_ma = plot_df['Volume'].rolling(20).mean()
            ax2.plot(dates, vol_ma, color='#f59e0b', linewidth=1, label='Vol MA 20')
            
            # Volume label
            vol_val = plot_df['Volume'].iloc[-1]
            vol_text = f"Vol: {vol_val/1e6:.2f}M" if vol_val > 1e6 else f"Vol: {vol_val/1e3:.0f}K"
            ax2.text(0.01, 0.85, vol_text, transform=ax2.transAxes, fontsize=9, 
                    color='#94a3b8', verticalalignment='top')
            
            ax2.set_ylabel('Volume', fontsize=9, color='#94a3b8')
            ax2.grid(True, which='major', color='#2d3748', linewidth=0.5, alpha=0.5)
            ax2.tick_params(colors='#94a3b8', labelsize=8)
            ax2.spines['top'].set_visible(False)
            ax2.spines['right'].set_visible(False)
            ax2.spines['bottom'].set_color('#2d3748')
            ax2.spines['left'].set_color('#2d3748')
            
            # Format x-axis dates
            fig.autofmt_xdate()
            plt.tight_layout()
            plt.subplots_adjust(hspace=0.05)
            
            plt.savefig(img, format='png', bbox_inches='tight', facecolor='#131722', edgecolor='none')
            img.seek(0)
            chart_b64 = base64.b64encode(img.getvalue()).decode()
            plt.close(fig)
        except Exception as e:
            logger.error(f"Chart error: {e}")
            chart_b64 = ""

        # --- G. FUNDAMENTALS (VERIFIED DEFINITIONS & SAFE MISSING-VALUE HANDLING) ---
        try:
            annual_financials = stock.financials
        except Exception as exc:
            logger.warning(f"Failed to fetch financials for {ticker}: {exc}")
            annual_financials = pd.DataFrame()
        try:
            balance_sheet = stock.balance_sheet
        except Exception as exc:
            logger.warning(f"Failed to fetch balance sheet for {ticker}: {exc}")
            balance_sheet = pd.DataFrame()

        pe_val = _safe_finite_float(info.get('trailingPE'))
        bv_val = _safe_finite_float(info.get('bookValue'))
        hi52_val = _safe_finite_float(info.get('fiftyTwoWeekHigh'))
        lo52_val = _safe_finite_float(info.get('fiftyTwoWeekLow'))
        div_yield_pct = compute_dividend_yield_pct(info, curr_price)
        roce_pct = compute_roce_pct(info, annual_financials, balance_sheet)
        face_value = compute_face_value(info, balance_sheet)

        overview = {
            "Market Cap": fmt_cr(info.get('marketCap')),
            "Current Price": f"₹{curr_price:.2f}",
            "High / Low": (
                f"₹{hi52_val:.2f} / ₹{lo52_val:.2f}"
                if (hi52_val is not None and lo52_val is not None)
                else "N/A"
            ),
            "Stock P/E": f"{pe_val:.2f}" if pe_val is not None else "N/A",
            "Book Value": f"₹{bv_val:.2f}" if bv_val is not None else "N/A",
            "Div Yield": fmt_pct_points(div_yield_pct),
            "ROCE": fmt_pct_points(roce_pct),
            "ROA": fmt_pct(info.get('returnOnAssets')),
            "ROE": fmt_pct(info.get('returnOnEquity')),
            "Face Value": format_face_value(face_value, info.get('currency')),
        }

        prom_raw = _safe_finite_float(info.get('heldPercentInsiders'))
        fiis_raw = _safe_finite_float(info.get('heldPercentInstitutions'))
        if prom_raw is not None and fiis_raw is not None:
            prom = prom_raw * 100.0
            fiis = fiis_raw * 100.0
            pub = max(0.0, 100.0 - (prom + fiis))
            shareholding = {"Promoters": f"{prom:.2f}%", "FIIs/DIIs": f"{fiis:.2f}%", "Public": f"{pub:.2f}%"}
        else:
            shareholding = {
                "Promoters": f"{prom_raw * 100.0:.2f}%" if prom_raw is not None else "N/A",
                "FIIs/DIIs": f"{fiis_raw * 100.0:.2f}%" if fiis_raw is not None else "N/A",
                "Public": "N/A",
            }

        q_data = {k: "-" for k in ["Sales", "Expenses", "Op. Profit", "OPM", "PBT", "Net Profit", "EPS"]}
        try:
            q = stock.quarterly_financials
            if q is not None and not q.empty:
                latest = q.iloc[:, 0]
                sales = _safe_finite_float(latest.get('Total Revenue'))
                op = _safe_finite_float(latest.get('Operating Income'))
                expenses = _safe_finite_float(latest.get('Total Expenses'))
                if expenses is None and sales is not None and op is not None:
                    expenses = sales - op
                eps = _safe_finite_float(latest.get('Basic EPS'))
                q_data = {
                    "Sales": fmt_cr(sales),
                    "Expenses": fmt_cr(expenses),
                    "Op. Profit": fmt_cr(op),
                    "OPM": f"{(op / sales) * 100:.1f}%" if (op is not None and sales is not None and sales > 0) else "-",
                    "PBT": fmt_cr(latest.get('Pretax Income')),
                    "Net Profit": fmt_cr(latest.get('Net Income')),
                    "EPS": f"₹{eps:.2f}" if eps is not None else "-",
                }
        except Exception as exc:
            logger.warning(f"Failed to parse quarterly financials for {ticker}: {exc}")

        pnl = ((curr_price - buy_price) / buy_price) * 100.0
        prev_close = _safe_finite_float(info.get('previousClose'))
        if prev_close is None and len(df) >= 2:
            prev_close = _safe_finite_float(df['Close'].iloc[-2])
        day_change = (curr_price - prev_close) if prev_close is not None else 0.0

        # --- G1. FETCH AND ANALYZE NEWS WITH SENTIMENT (LAST 30 DAYS) ---
        news = []
        sentiment_summary = None
        try:
            news_result = fetch_yahoo_news(
                ticker,
                days=30,
                raw_fetcher=lambda _sym: stock.get_news() if hasattr(stock, 'get_news') else (stock.news or []),
            )
            status = news_result['status']
            recent_news = news_result['news']

            logger.info(
                f"Yahoo Finance news status={status}, total_fetched={news_result['total_fetched']}, "
                f"recent={len(recent_news)} for {ticker}"
            )

            if status == 'unavailable':
                sentiment_summary = {
                    "status": "unavailable",
                    "label": "News Service Unavailable",
                    "class": "neutral",
                    "score": None,
                    "total_news": 0,
                    "positive": 0,
                    "negative": 0,
                    "neutral": 0,
                    "period": "Last 30 days",
                    "message": "Yahoo Finance news service is currently unavailable. Try again later.",
                }
            elif status == 'no_data':
                sentiment_summary = {
                    "status": "no_data",
                    "label": "No News Data Available",
                    "class": "neutral",
                    "score": None,
                    "total_news": 0,
                    "positive": 0,
                    "negative": 0,
                    "neutral": 0,
                    "period": "Last 30 days",
                    "message": "Yahoo Finance does not have news data for this stock.",
                }
            elif status == 'no_recent_news':
                sentiment_summary = {
                    "status": "no_recent_news",
                    "label": "No Recent News",
                    "class": "neutral",
                    "score": None,
                    "total_news": 0,
                    "positive": 0,
                    "negative": 0,
                    "neutral": 0,
                    "period": "Last 30 days",
                    "message": "No news articles published in the last 30 days.",
                }
            else:
                sentiment_scores = []
                for n in recent_news:
                    title = n.get('title', '')
                    s = vader.polarity_scores(title)['compound']
                    sentiment_scores.append(s)
                    if len(news) < 3:
                        news.append({
                            "title": title,
                            "label": "🟢" if s > 0.05 else "🔴" if s < -0.05 else "⚪",
                            "link": n.get('link', ''),
                            "publisher": n.get('publisher', ''),
                            "date": n.get('date', ''),
                        })

                avg_sentiment = sum(sentiment_scores) / len(sentiment_scores)
                positive_count = sum(1 for s in sentiment_scores if s > 0.05)
                negative_count = sum(1 for s in sentiment_scores if s < -0.05)

                if avg_sentiment > 0.2:
                    sentiment_label = "Highly Positive"
                    sentiment_class = "positive"
                elif avg_sentiment > 0.05:
                    sentiment_label = "Positive"
                    sentiment_class = "positive"
                elif avg_sentiment < -0.2:
                    sentiment_label = "Highly Negative"
                    sentiment_class = "negative"
                elif avg_sentiment < -0.05:
                    sentiment_label = "Negative"
                    sentiment_class = "negative"
                else:
                    sentiment_label = "Neutral"
                    sentiment_class = "neutral"

                sentiment_summary = {
                    "status": "ok",
                    "label": sentiment_label,
                    "class": sentiment_class,
                    "score": round(avg_sentiment, 3),
                    "total_news": len(recent_news),
                    "positive": positive_count,
                    "negative": negative_count,
                    "neutral": len(recent_news) - positive_count - negative_count,
                    "period": "Last 30 days",
                }
        except Exception as e:
            logger.warning(f"News sentiment analysis failed for {ticker}: {e}")
            sentiment_summary = {
                "status": "unavailable",
                "label": "News Service Unavailable",
                "class": "neutral",
                "score": None,
                "total_news": 0,
                "positive": 0,
                "negative": 0,
                "neutral": 0,
                "period": "Last 30 days",
                "message": "Unable to retrieve news right now.",
            }

        # --- G2. PREPARE HISTORICAL DATA FOR INTERACTIVE CHART ---
        history_data = []
        try:
            # Use original historical data (before feature engineering dropped rows)
            hist_for_chart = hist.copy()
            for idx, row in hist_for_chart.iterrows():
                history_data.append({
                    "date": idx.strftime("%Y-%m-%d"),
                    "open": float(row['Open']),
                    "high": float(row['High']),
                    "low": float(row['Low']),
                    "close": float(row['Close']),
                    "volume": int(row['Volume']) if pd.notna(row['Volume']) else 0
                })
        except Exception as e:
            logger.warning(f"Failed to prepare history data: {e}")
            history_data = []

        # Optional non-breaking integration of trained ml_prediction checkpoints
        ml_module_prediction = {"status": "unavailable", "predictions": {}}
        if ML_PREDICTION_AVAILABLE:
            try:
                predictor = get_predictor()
                if predictor.models:
                    ml_module_prediction = predictor.predict_from_price_df(
                        ticker=ticker,
                        price_df=hist,
                        news_data=news if sentiment_summary and sentiment_summary.get("status") == "ok" else None,
                        news_status=sentiment_summary.get("status", "unavailable") if sentiment_summary else "unavailable",
                    )
                else:
                    ml_module_prediction = {"status": "no_models_loaded", "predictions": {}}
            except Exception as exc:
                logger.warning(f"ML module inference skipped for {ticker}: {exc}")
                ml_module_prediction = {"status": "error", "error": str(exc), "predictions": {}}

        result = {
            "data_status": "ok",
            "ticker": ticker, "current_price": f"₹{curr_price:.2f}", "buy_price": f"₹{buy_price:.2f}",
            "pnl": f"{pnl:+.2f}%", "day_change": day_change,
            "verdict": verdict, "verdict_class": v_cls, "confidence": score,
            "ml_module_prediction": ml_module_prediction,
            "predictions": {
                "Target_7D": f"₹{pred_price_7d:.2f}",
                "Return_7D": f"{upside_pct_7d:+.2f}%",
                "Target_7D_Upper": f"₹{pred_price_7d_upper:.2f}",
                "Target_7D_Lower": f"₹{pred_price_7d_lower:.2f}",
                "Target_30D": f"₹{pred_price_30d:.2f}",
                "Return_30D": f"{upside_pct_30d:+.2f}%",
                "Target_30D_Upper": f"₹{pred_price_30d_upper:.2f}",
                "Target_30D_Lower": f"₹{pred_price_30d_lower:.2f}",
                "Action": "BUY" if upside_pct_7d > 2 else "SELL" if upside_pct_7d < -2 else "HOLD",
                "Long_Term": "BULLISH" if curr_price > df['SMA_200'].iloc[-1] else "BEARISH",
                "Model_Accuracy_7D": f"{accuracy_7d:.1f}%",
                "Model_Accuracy_30D": f"{accuracy_30d:.1f}%",
                "Model_Type": used_model,
                "Target_Type": "forward_return",
                "Ensemble_Weights": res_7d['weights'],
                "Confidence_7D": res_7d['confidence_label'],
                "Confidence_30D": res_30d['confidence_label'],
                "Validation_Metrics": {
                    "7D": res_7d['metrics'],
                    "30D": res_30d['metrics'],
                },
            },
            "technical_indicators": {
                "RSI": f"{rsi_val:.1f}",
                "MACD": f"{df['MACD'].iloc[-1]:.2f}",
                "Stochastic_K": f"{stoch_k:.1f}",
                "ADX": f"{adx_val:.1f}",
                "Volume_Ratio": f"{vol_ratio:.2f}x",
                "OBV": f"{df['OBV'].iloc[-1]:.0f}",
            },
            "overview": overview, "shareholding": shareholding, "quarterly": q_data,
            "news": news,
            "sentiment_summary": sentiment_summary,
            "pros": pros, "cons": cons, "chart_image": chart_b64,
            "history": history_data,
            "timestamp": datetime.now().isoformat()
        }
        
        result = _sanitize_json_value(result)
        # Cache the result
        set_cached_analysis(ticker, buy_price_val, result)
        return result
    except Exception as e:
        logger.error(f"Error in analysis: {e}", exc_info=True)
        return {"status": "error", "error": f"Analysis failed: {str(e)}"}

# --- ROUTES ---

# Middleware to add disclaimer header to all responses
@app.middleware("http")
async def add_disclaimer_header(request: Request, call_next):
    """Add financial disclaimer to response headers"""
    response = await call_next(request)
    response.headers["X-Financial-Disclaimer"] = (
        "For educational purposes only. Not financial advice. See /disclaimer for full terms."
    )
    return response

@app.get("/", response_class=HTMLResponse)
@limiter.limit(GENERAL_RATE_LIMIT)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")

@app.get("/disclaimer")
@limiter.limit(GENERAL_RATE_LIMIT)
async def get_disclaimer(request: Request):
    """
    Financial Disclaimer Endpoint
    
    Returns important legal and financial disclaimers for using this platform.
    """
    return {
        "disclaimer": settings.FINANCIAL_DISCLAIMER,
        "last_updated": "2026-03-18",
        "version": "1.0",
        "key_points": [
            "This platform provides general financial information for educational purposes only",
            "Content is not intended as financial, investment, tax, or legal advice",
            "Past performance does not guarantee future results",
            "All investments carry risk, including potential loss of principal",
            "Users should consult qualified financial advisors before making investment decisions",
            "Platform providers are not liable for any financial losses"
        ]
    }

@app.get("/analytics", response_class=HTMLResponse)
@limiter.limit(GENERAL_RATE_LIMIT)
async def analytics_hub(request: Request):
    """Analytics Hub - All advanced features in one place"""
    return templates.TemplateResponse(request, "analytics.html")


# --- CHATBOT REQUEST MODEL ---
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)
    session_id: str = Field(..., min_length=1)
    user_portfolio: Optional[Dict] = None


def _sanitize_json_value(obj):
    """Recursively convert numpy scalars and replace non-finite floats (NaN/Inf) with None."""
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    return obj


def _fetch_real_history_1y(ticker: str) -> pd.DataFrame:
    """Fetch 1 year of real OHLCV history from yfinance without synthetic fallbacks."""
    sym = ticker.strip().upper()
    if not sym.startswith('^') and not sym.endswith('.NS') and not sym.endswith('.BO'):
        sym += '.NS'
    hist = yf.Ticker(sym).history(period="1y")
    return hist if hist is not None else pd.DataFrame()


# --- CHATBOT API ENDPOINTS ---
@app.post("/api/chat/advisor")
@limiter.limit(CHATBOT_RATE_LIMIT)
async def chat_advisor(
    request: Request,
    chat_request: ChatRequest,
    current_user: AuthUser = Depends(get_current_user)
):
    """
    AI Financial Advisor Chatbot (Protected)
    
    Requires: Bearer token in Authorization header
    Rate limit: 10 requests/minute
    """
    global chatbot_orchestrator
    
    try:
        # Initialize chatbot on first use with real analytics engines
        if chatbot_orchestrator is None:
            logger.info("Initializing chatbot orchestrator with connected analytics engines...")
            chatbot_orchestrator = ChatOrchestrator(
                prediction_fn=run_analysis_logic,
                risk_analyzer=RiskAnalyzer,
                market_regime=MarketRegimeDetector,
                sentiment_analyzer=SentimentAnalyzer,
                portfolio_optimizer=PortfolioOptimizer,
                trading_signals=TradingSignalEngine,
                goal_planner=GoalPlanner,
                history_fetcher=_fetch_real_history_1y,
                news_fetcher=fetch_yahoo_news,
            )
            logger.info("Chatbot initialized successfully")
        
        # Process query (isolated to current user)
        response = chatbot_orchestrator.process_query(
            user_message=chat_request.message,
            session_id=chat_request.session_id,
            user_portfolio=chat_request.user_portfolio,
            owner_user_id=current_user.id
        )
        
        return JSONResponse(response)
        
    except PermissionError:
        raise HTTPException(status_code=403, detail="Access denied for this chat session")
    except Exception as e:
        logger.error(f"Chat endpoint error: {e}", exc_info=True)
        return JSONResponse({
            "response": f"❌ Error processing your request: {str(e)}\n\n💡 Please try again or rephrase your question.",
            "action": "ERROR",
            "error": str(e)
        }, status_code=500)


@app.get("/api/chat/prompts")
async def get_suggested_prompts():
    """Get suggested prompts for the chatbot"""
    global chatbot_orchestrator
    
    if chatbot_orchestrator:
        return JSONResponse({
            "prompts": chatbot_orchestrator.get_suggested_prompts()
        })
    else:
        # Return default prompts if chatbot not initialized
        return JSONResponse({
            "prompts": [
                "Should I buy TCS today?",
                "Analyze my portfolio risk",
                "What's the market outlook?",
                "Where should I invest ₹50,000?"
            ]
        })


@app.get("/api/chat/history/{session_id}")
@limiter.limit(GENERAL_RATE_LIMIT)
async def get_conversation_history(
    request: Request,
    session_id: str,
    current_user: AuthUser = Depends(get_current_user)
):
    """Get conversation history for a session owned by the authenticated user"""
    global chatbot_orchestrator
    
    if chatbot_orchestrator:
        try:
            history = chatbot_orchestrator.get_conversation_history(
                session_id,
                owner_user_id=current_user.id
            )
            return JSONResponse({"history": history})
        except PermissionError:
            raise HTTPException(status_code=403, detail="Access denied for this chat session")
    return JSONResponse({"history": []})


@app.delete("/api/chat/session/{session_id}")
@limiter.limit(GENERAL_RATE_LIMIT)
async def clear_conversation(
    request: Request,
    session_id: str,
    current_user: AuthUser = Depends(get_current_user)
):
    """Clear conversation history for a session owned by the authenticated user"""
    global chatbot_orchestrator
    
    if chatbot_orchestrator:
        try:
            success = chatbot_orchestrator.clear_session(
                session_id,
                owner_user_id=current_user.id
            )
            return JSONResponse({"success": success})
        except PermissionError:
            raise HTTPException(status_code=403, detail="Access denied for this chat session")
    return JSONResponse({"success": True})


# --- ENHANCED FILE PARSER WITH BETTER ERROR HANDLING ---
def normalize_symbol(raw_sym: str) -> str:
    """Normalize stock symbol to yfinance format"""
    if not raw_sym or len(raw_sym) < 2:
        return ""
    
    # Check direct mapping first
    raw_upper = raw_sym.upper().strip()
    for k, v in SYMBOL_MAP.items():
        if k in raw_upper:
            return v
    
    # Remove common suffixes
    cleaned = raw_upper
    for suffix in COMMON_SUFFIXES:
        cleaned = re.sub(rf'\s*{suffix}\s*.*$', '', cleaned, flags=re.IGNORECASE)
    
    # Remove special characters but keep alphanumeric
    cleaned = re.sub(r'[^A-Z0-9]', '', cleaned)
    
    # Skip if too short or contains unwanted keywords
    if len(cleaned) < 2 or any(x in raw_upper for x in ["TOTAL", "PAGE", "GRAND", "SUMMARY", "NA", "N/A"]):
        return ""
    
    # Add exchange suffix if not present
    if not cleaned.endswith(".NS") and not cleaned.endswith(".BO"):
        cleaned += ".NS"
    
    return cleaned

def process_file_smart(file_bytes, filename):
    """Enhanced file parser with multiple format support and robust error handling"""
    file_storage = io.BytesIO(file_bytes)
    file_storage.name = filename.lower()
    
    df = None
    error_messages = []
    
    # Try multiple parsing strategies
    try:
        if filename.endswith('.pdf'):
            try:
                with pdfplumber.open(file_storage) as pdf:
                    all_rows = []
                    for page in pdf.pages:
                        # Try multiple extraction strategies
                        tables = page.extract_tables()
                        if not tables:
                            # Try text extraction as fallback
                            text = page.extract_text()
                            if text:
                                lines = [line.split() for line in text.split('\n') if line.strip()]
                                all_rows.extend(lines)
                        else:
                            for table in tables:
                                for row in table:
                                    clean_row = [str(cell).replace('\n', ' ').strip() if cell else '' for cell in row]
                                    if any(cell for cell in clean_row):  # Skip empty rows
                                        all_rows.append(clean_row)
                if all_rows:
                    df = pd.DataFrame(all_rows)
            except Exception as e:
                error_messages.append(f"PDF parsing error: {str(e)}")
        
        elif filename.endswith(('.xlsx', '.xls')):
            try:
                # Try with different engines
                try:
                    df = pd.read_excel(file_storage, header=None, engine='openpyxl')
                except:
                    file_storage.seek(0)
                    df = pd.read_excel(file_storage, header=None, engine='xlrd')
            except Exception as e:
                error_messages.append(f"Excel parsing error: {str(e)}")
        
        elif filename.endswith('.csv'):
            encodings = ['utf-8', 'ISO-8859-1', 'latin-1', 'cp1252']
            for encoding in encodings:
                try:
                    file_storage.seek(0)
                    df = pd.read_csv(file_storage, header=None, encoding=encoding, on_bad_lines='skip', sep=None, engine='python')
                    if df is not None and not df.empty:
                        break
                except:
                    continue
            if df is None or df.empty:
                error_messages.append("CSV parsing failed with all encodings")
        else:
            return {"error": f"Unsupported file format: {filename.split('.')[-1]}. Supported: PDF, Excel (xlsx/xls), CSV"}
    
    except Exception as e:
        error_messages.append(f"File read error: {str(e)}")
    
    if df is None or df.empty:
        return {"error": f"Could not extract data from file. {'; '.join(error_messages)}" if error_messages else "File appears empty or corrupted."}
    
    # Enhanced header detection
    header_row_idx = -1
    col_map = {}
    keywords = {
        "symbol": ["SYMBOL", "SCRIP", "SECURITY", "COMPANY", "STOCK", "ISIN", "INSTRUMENT", "NAME"],
        "qty": ["QTY", "QUANTITY", "UNITS", "BALANCE", "HOLDING", "SHARES", "STOCKS"],
        "price": ["AVG", "PRICE", "COST", "RATE", "BUY", "AVERAGE", "PURCHASE"]
    }
    
    best_score = 0
    # Scan more rows for headers (up to 100)
    scan_rows = min(100, len(df))
    for idx, row in df.head(scan_rows).iterrows():
        row_str = [str(val).upper().strip() if pd.notna(val) else '' for val in row.values]
        current_map = {}
        score = 0
        
        for col_type, key_list in keywords.items():
            for i, cell_val in enumerate(row_str):
                if any(k in cell_val for k in key_list):
                    current_map[col_type] = i
                    score += 1
                    break
        
        if "symbol" in current_map and "qty" in current_map:
            if score > best_score:
                best_score = score
                header_row_idx = idx
                col_map = current_map
    
    if header_row_idx == -1:
        return {"error": "Could not find required columns (Symbol and Quantity). Please ensure your file has headers like 'Symbol', 'Qty', etc."}
    
    stocks = []
    data_rows = df.iloc[header_row_idx + 1:]
    skipped_count = 0
    
    for idx, row in data_rows.iterrows():
        try:
            def get_val(key):
                if key not in col_map:
                    return ""
                try:
                    val = row.iloc[col_map[key]] if hasattr(row, 'iloc') else row[col_map[key]]
                    if pd.isna(val):
                        return ""
                    return str(val).strip()
                except:
                    return ""
            
            raw_sym = get_val("symbol")
            if not raw_sym:
                skipped_count += 1
                continue
            
            # Normalize symbol
            sym = normalize_symbol(raw_sym)
            if not sym:
                skipped_count += 1
                continue
            
            # Parse quantity
            qty_str = get_val("qty").replace(',', '').replace('₹', '').replace('$', '').strip()
            if not qty_str:
                skipped_count += 1
                continue
            
            try:
                qty = float(qty_str)
                if qty <= 0:
                    skipped_count += 1
                    continue
            except:
                skipped_count += 1
                continue
            
            # Parse price (optional)
            price = 0.0
            if "price" in col_map:
                try:
                    price_str = get_val("price").replace(',', '').replace('₹', '').replace('$', '').strip()
                    if price_str:
                        price = float(price_str)
                except:
                    pass
            
            stocks.append({"symbol": sym, "qty": qty, "avg_price": price})
        
        except Exception as e:
            skipped_count += 1
            logger.debug(f"Skipped row {idx}: {str(e)}")
            continue
    
    if not stocks:
        return {"error": f"No valid stocks found. Skipped {skipped_count} rows. Please check your file format."}
    
    logger.info(f"Successfully parsed {len(stocks)} stocks from {filename}")
    return {"stocks": stocks, "parsed_count": len(stocks), "skipped_count": skipped_count}

class PortfolioHoldingItem(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=40)
    qty: float = Field(..., gt=0)
    avg: float = Field(0.0, ge=0.0)


class PortfolioSyncRequest(BaseModel):
    holdings: List[PortfolioHoldingItem] = Field(default_factory=list, max_length=500)


@app.get("/api/portfolio")
@limiter.limit(GENERAL_RATE_LIMIT)
async def get_user_portfolio(
    request: Request,
    current_user: AuthUser = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Get saved portfolio holdings for the authenticated user."""
    rows = (
        db.query(UserPortfolioHolding)
        .filter(UserPortfolioHolding.auth_user_id == current_user.id)
        .order_by(UserPortfolioHolding.stock_symbol.asc())
        .all()
    )
    return {
        "holdings": [
            {
                "symbol": row.stock_symbol,
                "qty": row.quantity,
                "avg": row.avg_price,
                "invested": row.quantity * row.avg_price,
                "current": 0,
            }
            for row in rows
        ]
    }


@app.put("/api/portfolio")
@limiter.limit(GENERAL_RATE_LIMIT)
async def save_user_portfolio(
    request: Request,
    payload: PortfolioSyncRequest,
    current_user: AuthUser = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Replace the authenticated user's saved portfolio holdings atomically."""
    merged: Dict[str, Dict[str, float]] = {}
    for item in payload.holdings:
        sym = item.symbol.strip().upper()
        if not sym:
            continue
        if sym in merged:
            prev = merged[sym]
            total_qty = prev["qty"] + item.qty
            weighted_avg = (
                (prev["qty"] * prev["avg"] + item.qty * item.avg) / total_qty
                if total_qty > 0
                else 0.0
            )
            merged[sym] = {"qty": total_qty, "avg": weighted_avg}
        else:
            merged[sym] = {"qty": item.qty, "avg": item.avg}

    try:
        db.query(UserPortfolioHolding).filter(
            UserPortfolioHolding.auth_user_id == current_user.id
        ).delete(synchronize_session=False)
        for sym, vals in merged.items():
            db.add(
                UserPortfolioHolding(
                    auth_user_id=current_user.id,
                    stock_symbol=sym,
                    quantity=vals["qty"],
                    avg_price=vals["avg"],
                )
            )
        db.commit()
        return {"saved_count": len(merged)}
    except Exception as e:
        db.rollback()
        logger.error(f"Error saving portfolio for user {current_user.id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to save portfolio")


MAX_UPLOAD_BYTES = 5 * 1024 * 1024


@app.post("/upload")
@limiter.limit(GENERAL_RATE_LIMIT)
async def upload_file(request: Request, file: UploadFile = File(...)):
    try:
        filename = file.filename or ""
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
        try:
            FileUploadValidator(
                filename=filename,
                content_type=file.content_type or "application/octet-stream",
                size=len(contents),
            )
        except Exception as ve:
            raise HTTPException(status_code=400, detail=str(ve))

        return JSONResponse(process_file_smart(contents, filename.lower()))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload error: {e}", exc_info=True)
        return JSONResponse({"error": "Failed to process uploaded file"}, status_code=500)

@app.post("/analyze")
@limiter.limit(GENERAL_RATE_LIMIT)
def analyze_stock(request: Request, req: AnalysisRequest):
    # NOTE: Using standard 'def' here makes FastAPI run this in a threadpool
    try:
        ticker = req.ticker
        if not ticker.endswith('.NS') and not ticker.endswith('.BO'): 
            ticker += '.NS'
        
        result = run_analysis_logic(ticker, req.buy_price)
        if "error" in result:
            status_code = 503 if result.get("status") == "unavailable" else 400
            raise HTTPException(status_code=status_code, detail=result["error"])
        return JSONResponse(result)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in analyze endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/health")
def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

# =============================================================================
# NEW API ENDPOINTS - ANALYTICS FEATURES
# =============================================================================

@app.post("/api/optimize/portfolio")
@limiter.limit(GENERAL_RATE_LIMIT)
async def optimize_portfolio(
    request_data: PortfolioOptimizationRequest,
    request: Request,
    current_user: AuthUser = Depends(get_current_user)
):
    """
    Portfolio Optimization using Modern Portfolio Theory (Protected)
    Returns optimal allocation weights for maximum Sharpe ratio or minimum volatility
    
    Requires: Bearer token in Authorization header
    Rate limit: 60 requests/minute
    """
    try:
        logger.info(f"Portfolio optimization request: {request_data.tickers} by user {current_user.email}")
        
        # Normalize tickers - auto-add .NS if not present
        normalized_tickers = []
        for ticker in request_data.tickers:
            ticker = ticker.strip().upper()
            if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
                ticker += '.NS'
            normalized_tickers.append(ticker)
        
        if len(normalized_tickers) < 2:
            raise HTTPException(status_code=400, detail="Please provide at least 2 stocks for portfolio optimization")
        
        # Fetch historical data for all tickers with validation
        prices_dict = {}
        failed_tickers = []
        
        for ticker in normalized_tickers:
            try:
                stock = yf.Ticker(ticker)
                hist = stock.history(period="1y")
                
                if len(hist) < 50:
                    failed_tickers.append(ticker)
                    logger.warning(f"Insufficient data for {ticker}")
                    continue
                
                prices_dict[ticker] = hist['Close']
                logger.info(f"Fetched {len(hist)} days of data for {ticker}")
                
            except Exception as e:
                logger.error(f"Failed to fetch {ticker}: {e}")
                failed_tickers.append(ticker)
        
        if len(prices_dict) < 2:
            raise HTTPException(
                status_code=400, 
                detail=f"Need at least 2 valid stocks. Failed to fetch: {', '.join(failed_tickers)}"
            )
        
        # Create optimizer
        try:
            optimizer = PortfolioOptimizer(prices_dict, risk_free_rate=0.06)
            report = optimizer.generate_optimization_report(capital=request_data.capital)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        except RuntimeError as re_err:
            raise HTTPException(status_code=500, detail=str(re_err))

        # Add risk tolerance specific recommendation
        try:
            risk_recommendation = optimizer.optimize_by_risk_tolerance(request_data.risk_tolerance)
            report['risk_based_allocation'] = risk_recommendation
        except Exception as e:
            logger.warning(f"Risk-based allocation failed: {e}")
            report['risk_based_allocation'] = None

        # Add analysis metadata using actual aligned return observations
        report['analysis_metadata'] = {
            'data_points': optimizer.aligned_data_points,
            'period': '1 year',
            'risk_free_rate': '6.0%',
            'method': 'Modern Portfolio Theory (Markowitz)',
            'optimizer': 'Sequential Least Squares Programming (SLSQP)',
            'frontier_method': 'Deterministic SLSQP minimum-volatility frontier',
            'stocks_analyzed': len(prices_dict),
            'failed_stocks': failed_tickers if failed_tickers else None
        }
        
        # Add quality score
        avg_volatility = sum([report['individual_stats'][t]['annual_volatility'] for t in prices_dict.keys()]) / len(prices_dict)
        correlation = report.get('correlation_matrix', {})
        
        # Calculate portfolio diversity score (lower correlation = better)
        avg_correlation = 0
        if correlation:
            corr_values = []
            tickers = list(prices_dict.keys())
            for i, t1 in enumerate(tickers):
                for t2 in tickers[i+1:]:
                    if t1 in correlation and t2 in correlation.get(t1, {}):
                        corr_values.append(abs(correlation[t1][t2]))
            avg_correlation = sum(corr_values) / len(corr_values) if corr_values else 0
        
        diversity_score = max(0, 100 - (avg_correlation * 100))
        
        report['portfolio_quality'] = {
            'diversity_score': round(diversity_score, 1),
            'avg_volatility': round(avg_volatility, 2),
            'quality_rating': 'Excellent' if diversity_score > 70 else 'Good' if diversity_score > 50 else 'Fair' if diversity_score > 30 else 'Poor'
        }
        
        return JSONResponse(_sanitize_json_value(report))
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Portfolio optimization error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/compare/stocks")
@limiter.limit(GENERAL_RATE_LIMIT)
async def compare_stocks(
    request_data: StockComparisonRequest,
    request: Request,
    current_user: AuthUser = Depends(get_current_user)
):
    """
    Compare 2-4 stocks across fundamentals, growth, risk, and predictions (Protected)
    
    Requires: Bearer token in Authorization header
    Rate limit: 60 requests/minute
    """
    try:
        logger.info(f"Stock comparison request: {request_data.tickers}")
        
        if len(request_data.tickers) < 2 or len(request_data.tickers) > 4:
            raise HTTPException(status_code=400, detail="Please provide 2-4 stock symbols")
        
        # Normalize tickers - auto-add .NS if not present
        normalized_tickers = []
        for ticker in request_data.tickers:
            ticker = ticker.strip().upper()
            if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
                ticker += '.NS'
            normalized_tickers.append(ticker)
        
        # Fetch data for each stock
        stocks_data = {}
        failed_tickers = []
        
        for ticker in normalized_tickers:
            try:
                stock = yf.Ticker(ticker)
                hist = stock.history(period="1y")
                try:
                    info = stock.info or {}
                except Exception:
                    info = {}

                if hist is None or len(hist) < 10:
                    logger.warning(f"Insufficient data for {ticker}")
                    failed_tickers.append(ticker)
                    continue

                current_price = float(hist['Close'].iloc[-1])
                div_rate = info.get('dividendRate')
                if div_rate is not None and float(div_rate) >= 0 and current_price > 0:
                    div_yield_pct = round(float(div_rate) / current_price * 100.0, 2)
                elif info.get('dividendYield') is not None:
                    div_yield_pct = round(float(info.get('dividendYield')), 2)
                else:
                    div_yield_pct = None

                pe_raw = info.get('trailingPE')
                if pe_raw is None:
                    pe_raw = info.get('forwardPE')
                roe_raw = info.get('returnOnEquity')

                stocks_data[ticker] = {
                    'price': current_price,
                    'info': info,
                    'historical': hist,
                    'fundamentals': {
                        'pe_ratio': round(float(pe_raw), 2) if pe_raw is not None else None,
                        'roe': round(float(roe_raw) * 100, 2) if roe_raw is not None else None,
                        'market_cap': float(info['marketCap']) if info.get('marketCap') is not None else None,
                        'eps': round(float(info['trailingEps']), 2) if info.get('trailingEps') is not None else None,
                        'pb_ratio': round(float(info['priceToBook']), 2) if info.get('priceToBook') is not None else None,
                        'dividend_yield': div_yield_pct,
                    }
                }
                logger.info(f"Fetched data for {ticker}: Price={current_price}, PE={stocks_data[ticker]['fundamentals']['pe_ratio']}")

            except Exception as e:
                logger.error(f"Failed to fetch {ticker}: {e}")
                failed_tickers.append(ticker)
        
        if len(stocks_data) < 2:
            raise HTTPException(
                status_code=400,
                detail=f"Need at least 2 valid stocks. Failed: {', '.join(failed_tickers)}"
            )
        
        # Create comparator with fetched data
        comparator = StockComparator(stocks_data)
        
        # Generate comparison report
        report = comparator.generate_detailed_comparison()
        
        # Simplify for JSON response while preserving backward-compatible keys
        result = {
            'tickers': list(stocks_data.keys()),
            'fundamentals': {},
            'risk': {},
            'growth': report.get('growth', {}).get('growth_metrics', {}),
            'predictions': report.get('predictions', {}),
            'overall_ranking': report.get('overall_ranking', []),
            'summary': {},
            'recommended_stock': None,
            'failed_stocks': failed_tickers if failed_tickers else None
        }
        
        # Extract fundamentals
        for ticker in stocks_data.keys():
            result['fundamentals'][ticker] = stocks_data[ticker]['fundamentals']
            result['fundamentals'][ticker]['price'] = round(stocks_data[ticker]['price'], 2)
        
        # Get risk metrics from report
        if 'risk' in report and 'risk_metrics' in report['risk']:
            for ticker in stocks_data.keys():
                result['risk'][ticker] = {
                    'volatility': report['risk']['risk_metrics'].get('Volatility (Annual)', {}).get(ticker),
                    'beta': report['risk']['risk_metrics'].get('Beta', {}).get(ticker),
                    'sharpe_ratio': report['risk']['risk_metrics'].get('Sharpe Ratio', {}).get(ticker),
                    'max_drawdown': report['risk']['risk_metrics'].get('Max Drawdown', {}).get(ticker)
                }
        
        # Separate best_value (lowest P/E or P/B) from best_performance (1Y price growth / Sharpe)
        if 'overall_ranking' in report and report['overall_ranking']:
            result['recommended_stock'] = report['overall_ranking'][0]['symbol']
            result['summary'] = {
                'best_value': report.get('best_value'),
                'best_performance': report.get('best_performance'),
                'overall_top_pick': report['overall_ranking'][0]['symbol'],
                'overall_score': report['overall_ranking'][0]['overall_score']
            }
        
        return JSONResponse(_sanitize_json_value(result))
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Stock comparison error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/plan/goal")
async def plan_goal(request: GoalPlanningRequest):
    """
    Goal-based investment planning
    Returns recommended asset allocation based on horizon and risk tolerance
    """
    try:
        logger.info(f"Goal planning request: {request.horizon}, {request.risk_tolerance}")
        
        # Create goal planner
        planner = GoalPlanner(
            capital=request.capital,
            investment_horizon=request.horizon,
            risk_tolerance=request.risk_tolerance
        )
        
        # Get allocation
        allocation = planner.get_allocation()
        
        # If specific goal provided, plan for it
        if request.goal_name and request.goal_amount and request.target_years:
            goal_plan = planner.plan_goal(
                goal_name=request.goal_name,
                goal_amount=request.goal_amount,
                target_years=request.target_years
            )
            allocation['goal_specific_plan'] = goal_plan
        
        # If age provided, get life stage plan
        if request.age:
            life_stage = planner.get_life_stage_plan(request.age)
            allocation['life_stage_plan'] = life_stage
        
        # Add scenario comparison
        scenarios = planner.compare_scenarios()
        allocation['scenarios'] = scenarios
        
        return JSONResponse(_sanitize_json_value(allocation))
        
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Goal planning error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/sentiment/{symbol}")
async def get_sentiment(symbol: str):
    """
    Get sentiment analysis for a stock based on last 30 days of Yahoo Finance news.
    Supports Yahoo Finance v2 nested news schema with legacy fallback.
    """
    try:
        logger.info(f"Sentiment analysis request: {symbol}")

        symbol = symbol.strip().upper()
        if not symbol.startswith('^') and not symbol.endswith('.NS') and not symbol.endswith('.BO'):
            symbol += '.NS'

        one_month_ago = datetime.now() - timedelta(days=30)
        news_result = fetch_yahoo_news(symbol, days=30)
        status = news_result['status']

        if status == 'unavailable':
            raise HTTPException(
                status_code=503,
                detail="News provider is currently unavailable. Please try again later.",
            )

        news_data = news_result['news']
        if not news_data:
            label = "No News Data Available" if status == 'no_data' else "No Recent News"
            return JSONResponse({
                "status": status,
                "symbol": symbol,
                "aggregate_sentiment": {
                    "overall_label": label,
                    "overall_score": None,
                    "positive_count": 0,
                    "negative_count": 0,
                    "neutral_count": 0,
                    "sentiment_trend": "Unknown",
                    "total_news": 0,
                },
                "price_impact_prediction": {
                    "expected_impact": "Unavailable",
                    "impact_magnitude": "None",
                    "confidence": 0,
                    "explanation": "No recent news articles available to assess sentiment impact.",
                    "sentiment_score": None,
                },
                "latest_news": [],
                "news_count": 0,
                "period": f"Last 30 days ({one_month_ago.strftime('%Y-%m-%d')} to {datetime.now().strftime('%Y-%m-%d')})",
            })

        analyzer = SentimentAnalyzer(news_data)
        report = analyzer.generate_sentiment_report()
        report['status'] = 'ok'
        report['symbol'] = symbol
        report['news_count'] = len(news_data)
        report['period'] = f"Last 30 days ({one_month_ago.strftime('%Y-%m-%d')} to {datetime.now().strftime('%Y-%m-%d')})"
        report['latest_news'] = news_data[:5]

        return JSONResponse(_sanitize_json_value(report))

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Sentiment analysis error for {symbol}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Sentiment analysis failed")


@app.get("/api/regime/current")
async def get_market_regime(index: str = "^NSEI"):
    """
    Detect current market regime (Bull/Bear/Sideways)
    """
    try:
        logger.info(f"Market regime detection for: {index}")
        
        # Fetch index data
        try:
            hist = yf.Ticker(index).history(period="1y")
        except Exception as exc:
            logger.warning(f"Market regime fetch failed for {index}: {exc}")
            raise HTTPException(
                status_code=503,
                detail="Market data provider is currently unavailable. Please try again later.",
            )

        if hist is None or len(hist) < 50:
            raise HTTPException(status_code=400, detail="Insufficient historical data")
        
        # Create regime detector
        detector = MarketRegimeDetector(hist)
        
        # Detect regime using correct method
        regime_report = detector.detect_regime()
        regime_report['index'] = index
        
        # Add shift prediction
        try:
            shift_prediction = detector.predict_regime_shift()
            regime_report['shift_prediction'] = shift_prediction
        except Exception as shift_exc:
            logger.warning(f"Market regime shift prediction failed for {index}: {shift_exc}")
        
        return JSONResponse(_sanitize_json_value(regime_report))
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Market regime detection error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/chart/ohlcv/{ticker}")
async def get_chart_ohlcv_data(ticker: str, period: str = "1y"):
    """
    Get OHLCV (Open, High, Low, Close, Volume) data for charting
    
    Args:
        ticker: Stock symbol (e.g., RELIANCE, TCS)
        period: Time period (1mo, 3mo, 6mo, 1y, 2y, 3y, 5y, 10y, max)
    
    Returns:
        JSON with formatted OHLCV data for chart rendering
    """
    try:
        # Normalize ticker - add .NS if not present
        ticker = ticker.strip().upper()
        if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            ticker += '.NS'
        
        logger.info(f"Chart data request: {ticker}, period: {period}")
        
        # Validate period
        valid_periods = ['1mo', '3mo', '6mo', '1y', '2y', '3y', '5y', '10y', 'max']
        if period not in valid_periods:
            period = '1y'
        
        # Fetch data with retry logic
        stock, hist = fetch_stock_data(ticker)
        
        if stock is None or hist is None or len(hist) < 5:
            return JSONResponse({
                "error": f"Unable to fetch data for {ticker}. Please check the symbol.",
                "ticker": ticker
            }, status_code=404)
        
        # Filter by period
        if period != 'max':
            # Calculate start date based on period (timezone-aware for comparison with hist index)
            end_date = datetime.now()
            if period == '1mo':
                start_date = end_date - timedelta(days=30)
            elif period == '3mo':
                start_date = end_date - timedelta(days=90)
            elif period == '6mo':
                start_date = end_date - timedelta(days=180)
            elif period == '1y':
                start_date = end_date - timedelta(days=365)
            elif period == '2y':
                start_date = end_date - timedelta(days=730)
            elif period == '3y':
                start_date = end_date - timedelta(days=1095)
            elif period == '5y':
                start_date = end_date - timedelta(days=1825)
            else:  # 10y
                start_date = end_date - timedelta(days=3650)
            
            # Make start_date timezone-aware if hist.index is timezone-aware
            if hist.index.tz is not None:
                import pytz
                start_date = start_date.replace(tzinfo=pytz.UTC).astimezone(hist.index.tz)
            
            hist = hist[hist.index >= start_date]
        
        if len(hist) < 5:
            return JSONResponse({
                "error": f"Insufficient data for period {period}",
                "ticker": ticker
            }, status_code=404)
        
        # Get current and previous close
        current_price = float(hist['Close'].iloc[-1])
        prev_close = float(hist['Close'].iloc[-2]) if len(hist) > 1 else current_price
        change_percent = ((current_price - prev_close) / prev_close * 100) if prev_close != 0 else 0
        
        # Format data for Lightweight Charts
        chart_data = []
        for date, row in hist.iterrows():
            chart_data.append({
                "time": date.strftime('%Y-%m-%d'),
                "open": round(float(row['Open']), 2),
                "high": round(float(row['High']), 2),
                "low": round(float(row['Low']), 2),
                "close": round(float(row['Close']), 2),
                "volume": int(row['Volume'])
            })
        
        # Get stock info for additional metadata
        info = stock.info if hasattr(stock, 'info') and stock.info else {}
        stock_name = info.get('shortName') or info.get('longName') or ticker.replace('.NS', '').replace('.BO', '')
        
        response_data = {
            "ticker": ticker,
            "name": stock_name,
            "data": chart_data,
            "current_price": round(current_price, 2),
            "prev_close": round(prev_close, 2),
            "change": round(current_price - prev_close, 2),
            "change_percent": round(change_percent, 2),
            "period": period,
            "data_points": len(chart_data),
            "start_date": chart_data[0]['time'] if chart_data else None,
            "end_date": chart_data[-1]['time'] if chart_data else None
        }
        
        return JSONResponse(response_data)
        
    except Exception as e:
        logger.error(f"Chart data error for {ticker}: {e}", exc_info=True)
        return JSONResponse({
            "error": str(e),
            "ticker": ticker
        }, status_code=500)



@app.post("/api/backtest/strategy")
@limiter.limit(ML_RATE_LIMIT)
async def backtest_strategy(
    request_data: BacktestRequest,
    request: Request,
    current_user: AuthUser = Depends(get_current_user)
):
    """
    Backtest a trading strategy on historical data (Protected)
    
    Requires: Bearer token in Authorization header
    Rate limit: 10 requests/minute (resource-intensive operation)
    """
    try:
        logger.info(f"Backtest request: {request_data.strategy} on {request_data.ticker}")
        
        # Normalize ticker - auto-add .NS if not present
        ticker = request_data.ticker.strip().upper()
        if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            ticker += '.NS'
        
        # Fetch historical data
        stock = yf.Ticker(ticker)
        
        # Determine period based on dates or use default
        try:
            if request_data.start_date and request_data.end_date:
                hist = stock.history(start=request_data.start_date, end=request_data.end_date)
            else:
                hist = stock.history(period="2y")  # Default 2 years
        except Exception as exc:
            logger.warning(f"Backtest data fetch failed for {ticker}: {exc}")
            raise HTTPException(status_code=503, detail="Market data provider is currently unavailable.")

        if hist is None or len(hist) < 20:
            raise HTTPException(status_code=400, detail="Insufficient historical data for backtesting")

        # Create backtest engine with realistic transaction costs and slippage
        engine = BacktestEngine(
            hist,
            initial_capital=100000,
            commission_pct=request_data.commission_pct if request_data.commission_pct is not None else 0.001,
            slippage_pct=request_data.slippage_pct if request_data.slippage_pct is not None else 0.0005,
            risk_free_rate=0.06,
        )

        # Run backtest (invalid/unsupported strategies like 'custom' raise ValueError -> 400)
        try:
            results = engine.generate_backtest_report(
                strategy=request_data.strategy,
                params=request_data.params or {}
            )
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))

        results['ticker'] = request_data.ticker

        # Convert Timestamps to strings for JSON serialization
        if 'equity_curve' in results:
            simplified_curve = []
            curve = results['equity_curve']
            step = max(1, len(curve) // 50)  # Reduce to ~50 points
            for i, point in enumerate(curve):
                if i % step == 0 or i == len(curve) - 1:
                    simplified_curve.append({
                        'date': str(point['date'])[:10] if hasattr(point['date'], '__str__') else str(point['date']),
                        'value': round(point['value'], 2)
                    })
            results['equity_curve'] = simplified_curve

        # Convert trade dates
        if 'trades' in results:
            for trade in results['trades']:
                if 'date' in trade:
                    trade['date'] = str(trade['date'])[:10] if hasattr(trade['date'], '__str__') else str(trade['date'])

        return JSONResponse(_sanitize_json_value(results))
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Backtesting error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/analyze/risk/{symbol}")
async def get_risk_analysis(symbol: str):
    """
    Get comprehensive risk analysis for a stock
    """
    try:
        symbol = symbol.strip().upper()
        if not symbol.startswith('^') and not symbol.endswith('.NS') and not symbol.endswith('.BO'):
            symbol += '.NS'
        logger.info(f"Risk analysis request: {symbol}")

        try:
            hist = yf.Ticker(symbol).history(period="1y")
        except Exception as exc:
            logger.warning(f"Market data fetch failed for risk analysis ({symbol}): {exc}")
            raise HTTPException(
                status_code=503,
                detail="Market data provider is currently unavailable. Please try again later.",
            )

        if hist is None or len(hist) < 50:
            raise HTTPException(status_code=400, detail="Insufficient historical data")

        analyzer = RiskAnalyzer(hist)
        risk_report = analyzer.generate_risk_report()
        risk_report['symbol'] = symbol

        return JSONResponse(_sanitize_json_value(risk_report))

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Risk analysis error for {symbol}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Risk analysis failed")


@app.post("/api/analyze/signal")
async def get_trading_signal(request: AnalysisRequest):
    """
    Get trading signal (BUY/HOLD/SELL) with confidence and explanation
    """
    try:
        ticker = request.ticker
        if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            ticker += '.NS'
        
        logger.info(f"Trading signal request: {ticker}")
        
        # Fetch data
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period="1y")
        except Exception as exc:
            logger.warning(f"Trading signal data fetch failed for {ticker}: {exc}")
            raise HTTPException(status_code=503, detail="Market data provider is currently unavailable.")

        if hist is None or len(hist) < 200:
            raise HTTPException(status_code=400, detail="Insufficient historical data (need at least 200 bars)")

        df = hist.copy()

        # RSI (safe against zero loss)
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        rsi = rsi.where(~((loss == 0) & (gain > 0)), 100.0)
        rsi = rsi.where(~((loss == 0) & (gain == 0)), 50.0)
        df['RSI'] = rsi

        # MACD
        ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
        ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = ema_12 - ema_26
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

        # ATR (14-period) for volatility-adjusted confidence
        high_low = df['High'] - df['Low']
        high_close = (df['High'] - df['Close'].shift()).abs()
        low_close = (df['Low'] - df['Close'].shift()).abs()
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['ATR'] = true_range.rolling(window=14).mean()

        # Moving Averages
        df['SMA_10'] = df['Close'].rolling(window=10).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['SMA_200'] = df['Close'].rolling(window=200).mean()

        df = df.dropna(subset=['Close', 'RSI', 'MACD', 'MACD_Signal', 'SMA_50', 'SMA_200', 'ATR'])
        if len(df) < 2:
            raise HTTPException(status_code=400, detail="Insufficient valid indicator history for signal generation")

        # Create trading signal engine (no hardcoded BUY-biased ML confidence)
        signal_engine = TradingSignalEngine(df)
        signal_result = signal_engine.generate_signal()
        signal_result['ticker'] = ticker
        signal_result['current_price'] = round(float(df['Close'].iloc[-1]), 2)

        return JSONResponse(_sanitize_json_value(signal_result))
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Trading signal error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# LIVE SESSION ENDPOINTS
# =============================================================================

# Initialize live data engine using unified config (simulation_mode=False)
from analytics.live_data import LIVE_CONFIG
live_engine = LiveDataEngine(simulation_mode=LIVE_CONFIG["simulation_mode"])

# Store active WebSocket connections
active_connections: Dict[str, List[WebSocket]] = {}


@app.get("/api/market/status")
async def api_market_status():
    """
    Get current market status (open/closed) and next event timing.
    Returns session type, time to next market open/close.
    """
    try:
        status = get_market_status()
        return JSONResponse(status)
    except Exception as e:
        logger.error(f"Market status error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/live/price/{ticker}")
async def api_live_price(ticker: str):
    """
    Get current live/latest price for a ticker without fabricating bid/ask spreads.
    """
    try:
        # Normalize ticker
        original_ticker = ticker
        ticker = ticker.strip().upper()
        if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            ticker = f"{ticker}.NS"

        stock, hist = fetch_stock_data(ticker)

        if stock is None or hist is None or len(hist) < 1:
            if ticker.endswith('.NS'):
                ticker = ticker.replace('.NS', '.BO')
                stock, hist = fetch_stock_data(ticker)

        if stock is None or hist is None or len(hist) < 1:
            raise HTTPException(status_code=404, detail=f"Unable to fetch price for {original_ticker}")

        try:
            info = stock.info or {}
        except Exception:
            info = {}

        curr_price = float(hist['Close'].iloc[-1])
        prev_close = float(hist['Close'].iloc[-2]) if len(hist) > 1 else curr_price
        open_price = float(hist['Open'].iloc[-1]) if 'Open' in hist.columns else curr_price
        high_price = float(hist['High'].iloc[-1]) if 'High' in hist.columns else curr_price
        low_price = float(hist['Low'].iloc[-1]) if 'Low' in hist.columns else curr_price
        volume = int(hist['Volume'].iloc[-1]) if 'Volume' in hist.columns else 0

        change = curr_price - prev_close
        change_pct = (change / prev_close * 100) if prev_close > 0 else 0

        # Real bid/ask only when provider supplies positive values (never synthesize +-0.05%)
        raw_bid = info.get('bid')
        raw_ask = info.get('ask')
        bid = round(float(raw_bid), 2) if (raw_bid is not None and float(raw_bid) > 0) else None
        ask = round(float(raw_ask), 2) if (raw_ask is not None and float(raw_ask) > 0) else None

        from analytics.live_data import live_data_engine
        is_open = live_data_engine.is_market_open()

        price_data = {
            "ticker": ticker,
            "price": round(curr_price, 2),
            "change": round(change, 2),
            "change_pct": round(change_pct, 2),
            "volume": volume,
            "timestamp": live_data_engine.get_current_time().isoformat(),
            "bid": bid,
            "ask": ask,
            "high": round(high_price, 2),
            "low": round(low_price, 2),
            "open": round(open_price, 2),
            "prev_close": round(prev_close, 2),
            "is_market_open": is_open
        }

        return JSONResponse(_sanitize_json_value(price_data))

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Live price error for {ticker}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/intraday/indicators/{ticker}")
async def api_intraday_indicators(ticker: str, interval: str = "5m"):
    """
    Get genuine intraday indicators (VWAP, intraday RSI, volume split) using intraday OHLCV bars.
    Never falls back to daily data.
    """
    try:
        from analytics.live_data import live_data_engine
        if interval not in live_data_engine.VALID_INTRADAY_INTERVALS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid interval '{interval}'. Allowed: {', '.join(live_data_engine.VALID_INTRADAY_INTERVALS)}"
            )

        ticker = ticker.strip().upper()
        if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            ticker = f"{ticker}.NS"

        indicators = await asyncio.to_thread(
            live_data_engine.calculate_intraday_indicators, ticker, interval
        )
        if not indicators:
            raise HTTPException(
                status_code=503,
                detail=f"Genuine intraday ({interval}) data is currently unavailable for {ticker}."
            )

        return JSONResponse(_sanitize_json_value(indicators))

    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Intraday indicators error for {ticker}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/intraday/signals/{ticker}")
async def api_intraday_signals(ticker: str, interval: str = "5m"):
    """
    Get intraday trading signals from genuine intraday OHLCV bars.
    Never falls back to daily data.
    """
    try:
        from analytics.live_data import live_data_engine
        if interval not in live_data_engine.VALID_INTRADAY_INTERVALS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid interval '{interval}'. Allowed: {', '.join(live_data_engine.VALID_INTRADAY_INTERVALS)}"
            )

        ticker = ticker.strip().upper()
        if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            ticker = f"{ticker}.NS"

        hist = await asyncio.to_thread(live_data_engine.fetch_intraday_ohlcv, ticker, interval)
        if hist is None or len(hist) < 20:
            raise HTTPException(
                status_code=503,
                detail=f"Insufficient genuine intraday ({interval}) data for {ticker} signals."
            )

        signals = get_intraday_signals(ticker, hist)
        signals["interval"] = interval
        signals["data_type"] = "intraday"
        signals["bars_used"] = int(len(hist))

        return JSONResponse(_sanitize_json_value(signals))

    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Intraday signals error for {ticker}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/ws/live/{ticker}")
async def websocket_live_price(websocket: WebSocket, ticker: str):
    """
    WebSocket endpoint for real-time price streaming.
    Sends price updates every 5 seconds during market hours.
    """
    await websocket.accept()
    
    # Normalize ticker
    if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
        ticker = f"{ticker}.NS"
    
    # Track connection
    if ticker not in active_connections:
        active_connections[ticker] = []
    active_connections[ticker].append(websocket)
    
    logger.info(f"WebSocket connected for {ticker}. Active connections: {len(active_connections[ticker])}")
    
    try:
        while True:
            # Get live price
            price_data = get_live_price(ticker)
            
            if price_data:
                # Add market status
                market_status = get_market_status()
                price_data["market_status"] = market_status
                
                await websocket.send_json(price_data)
            
            # Wait before next update (5 seconds)
            await asyncio.sleep(5)
            
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for {ticker}")
    except Exception as e:
        logger.error(f"WebSocket error for {ticker}: {e}")
    finally:
        # Remove connection
        if ticker in active_connections:
            active_connections[ticker].remove(websocket)
            if not active_connections[ticker]:
                del active_connections[ticker]


@app.get("/api/live/session/summary")
async def api_live_session_summary():
    """
    Get a summary of the current live session:
    - Market status
    - Active WebSocket connections
    - Simulation mode status
    """
    try:
        market_status = get_market_status()
        
        return JSONResponse({
            "market_status": market_status,
            "simulation_mode": live_engine.simulation_mode,
            "active_streams": {ticker: len(conns) for ticker, conns in active_connections.items()},
            "total_connections": sum(len(conns) for conns in active_connections.values()),
            "refresh_interval_seconds": 5
        })
    except Exception as e:
        logger.error(f"Live session summary error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# =============================================================================
# NEW ENDPOINTS - ADVANCED ML PREDICTION MODULE
# =============================================================================

# Import ML prediction module (lazy import to avoid startup issues)
try:
    from ml_prediction.serving.predictor import get_predictor
    ML_PREDICTION_AVAILABLE = True
except Exception as e:
    logger.warning(f"ML prediction module not available: {e}")
    ML_PREDICTION_AVAILABLE = False


@app.post("/api/ml/predict")
@limiter.limit(ML_RATE_LIMIT)
async def ml_predict_endpoint(
    ticker: str,
    request: Request,
    model: Optional[str] = None,
    current_user: AuthUser = Depends(get_current_user)
):
    """
    Advanced ML prediction endpoint using TFT, LSTM, and XGBoost models (Protected)
    
    Args:
        ticker: Stock ticker symbol (auto-adds .NS if needed)
        model: Optional specific model to use ('xgboost_price_only', 'lstm', etc.)
               If None, returns ensemble prediction from all models
    
    Requires: Bearer token in Authorization header
    Rate limit: 10 requests/minute
    
    Returns:
        JSON with predictions, confidence scores, and interpretability data
    
    Example:
        POST /api/ml/predict?ticker=RELIANCE
        
        Response:
        {
            "ticker": "RELIANCE.NS",
            "timestamp": "2026-01-11T13:30:00",
            "current_price": 2850.50,
            "predictions": {
                "xgboost_price_only": {
                    "predicted_return": 0.015,
                    "confidence": 0.65,
                    "model_type": "xgboost"
                },
                "lstm": {
                    "predicted_return": 0.018,
                    "confidence": 0.72,
                    "model_type": "lstm"
                },
               "ensemble": {
                    "predicted_return": 0.016,
                    "confidence": 0.75,
                    "model_type": "ensemble"
                }
            }
        }
    """
    if not ML_PREDICTION_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail="ML prediction module not available. Please ensure dependencies are installed."
        )
    
    try:
        # Normalize ticker
        ticker = ticker.strip().upper()
        if not ticker.startswith('^') and not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            ticker += '.NS'
        
        # Get predictor instance
        predictor = get_predictor()
        
        # Generate prediction
        result = predictor.predict_single(ticker, model_name=model, use_cache=True)
        
        if result.get('status') == 'no_models_loaded':
            raise HTTPException(status_code=503, detail=result.get('error', 'No ML models loaded'))
        if result.get('status') == 'model_not_found':
            raise HTTPException(status_code=404, detail=result.get('error', 'Model not found'))
        if result.get('status') == 'no_data':
            raise HTTPException(status_code=503, detail=result.get('error', 'No market data available'))
        if 'error' in result:
            raise HTTPException(status_code=400, detail=result['error'])
        
        return JSONResponse(_sanitize_json_value(result))
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"ML prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/api/ml/models/info")
async def ml_models_info():
    """
    Get information about loaded ML models.
    
    Returns:
        JSON with model information, cache stats, and available models
    
    Example:
        GET /api/ml/models/info
        
        Response:
        {
            "num_models_loaded": 3,
            "models": ["xgboost_price_only", "xgboost_price_vader", "lstm"],
            "cache_size": 15,
            "cache_ttl_seconds": 300
        }
    """
    if not ML_PREDICTION_AVAILABLE:
        return JSONResponse({
            "available": False,
            "message": "ML prediction module not installed"
        })
    
    try:
        predictor = get_predictor()
        info = predictor.get_model_info()
        info['available'] = True
        return JSONResponse(info)
    
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        return JSONResponse({
            "available": False,
            "error": str(e)
        })


@app.get("/api/ml/health")
async def ml_health_check():
    """
    Health check for ML prediction system.
    
    Returns:
        JSON with system health status
    """
    health_status = {
        "ml_module_available": ML_PREDICTION_AVAILABLE,
        "timestamp": datetime.now().isoformat()
    }
    
    if ML_PREDICTION_AVAILABLE:
        try:
            predictor = get_predictor()
            model_info = predictor.get_model_info()
            health_status["models_loaded"] = model_info.get('num_models_loaded', 0)
            health_status["status"] = "healthy" if model_info.get('num_models_loaded', 0) > 0 else "no_models_loaded"
        except Exception as e:
            health_status["status"] = "error"
            health_status["error"] = str(e)
    else:
        health_status["status"] = "unavailable"
        health_status["message"] = "Install ML dependencies: pip install -r ml_prediction/requirements.txt"
    
    return JSONResponse(health_status)


# --- RUNNER ---
if __name__ == '__main__':
    import uvicorn
    # IMPORTANT: "main:app" string is required for workers/reload
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)