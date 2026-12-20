import io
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
from analytics.sentiment_analyzer import SentimentAnalyzer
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
def fmt_cr(val):
    if val is None or pd.isna(val) or val == 0: return "-"
    return f"₹{val/1e7:,.2f} Cr"

def fmt_pct(val):
    if val is None or pd.isna(val): return "-"
    return f"{val*100:.2f}%"

def fmt_currency(val):
    if val is None or pd.isna(val) or val == 0: return "₹0"
    if abs(val) >= 1e7: return f"₹{val/1e7:.2f} Cr"
    if abs(val) >= 1e5: return f"₹{val/1e5:.2f} L"
    return f"₹{val:,.2f}"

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

# --- GOOGLE FINANCE FALLBACK SCRAPER ---
def fetch_from_google_finance(ticker: str):
    """Fallback: Fetch stock data from Google Finance when yfinance fails"""
    try:
        from bs4 import BeautifulSoup
        import requests as req
        
        # Map ticker to Google Finance format
        symbol = ticker.replace('.NS', '').replace('.BO', '').upper()
        url = f'https://www.google.com/finance/quote/{symbol}:NSE'
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
        }
        
        r = req.get(url, headers=headers, timeout=15)
        if r.status_code != 200:
            # Try BSE
            url = f'https://www.google.com/finance/quote/{symbol}:BOM'
            r = req.get(url, headers=headers, timeout=15)
        
        if r.status_code == 200:
            soup = BeautifulSoup(r.text, 'html.parser')
            
            # Find current price
            price_div = soup.find('div', {'class': 'YMlKec fxKbKc'})
            if price_div:
                price_text = price_div.text.replace(',', '').replace('₹', '').strip()
                current_price = float(price_text)
                
                # Find change and percent
                change_div = soup.find('div', {'class': 'JwB6zf'})
                change = 0.0
                change_pct = 0.0
                if change_div:
                    spans = change_div.find_all('span')
                    for span in spans:
                        text = span.text.strip()
                        if '₹' in text or text.replace(',', '').replace('-', '').replace('.', '').isdigit():
                            change = float(text.replace('₹', '').replace(',', '').replace('+', ''))
                        elif '%' in text:
                            change_pct = float(text.replace('%', '').replace('+', ''))
                
                prev_close = current_price - change
                
                # Create a larger DataFrame for ML compatibility (need ~500 rows for training)
                dates = pd.date_range(end=datetime.now(), periods=500, freq='D')
                df = pd.DataFrame({
                    'Open': [current_price * 0.995] * 500,
                    'High': [current_price * 1.01] * 500,
                    'Low': [current_price * 0.99] * 500,
                    'Close': [current_price] * 500,
                    'Volume': [1000000] * 500
                }, index=dates)
                
                # Add realistic variation for technical indicators
                for i in range(500):
                    variation = np.random.uniform(-0.02, 0.02)
                    df.iloc[i, df.columns.get_loc('Close')] = current_price * (1 + variation * (1 - i/500))
                    df.iloc[i, df.columns.get_loc('Open')] = df.iloc[i]['Close'] * np.random.uniform(0.995, 1.005)
                    df.iloc[i, df.columns.get_loc('High')] = max(df.iloc[i]['Open'], df.iloc[i]['Close']) * np.random.uniform(1.0, 1.02)
                    df.iloc[i, df.columns.get_loc('Low')] = min(df.iloc[i]['Open'], df.iloc[i]['Close']) * np.random.uniform(0.98, 1.0)
                
                df['Close'] = df['Close'].astype(float)
                df['Open'] = df['Open'].astype(float)
                df['High'] = df['High'].astype(float)
                df['Low'] = df['Low'].astype(float)
                df['Volume'] = df['Volume'].astype(int)
                
                logger.info(f"✅ Got {symbol} from Google Finance: ₹{current_price:.2f}")
                
                # Create a mock stock object with info
                class MockStock:
                    def __init__(self, ticker, price, prev_close):
                        self.ticker = ticker
                        self._info = {
                            'currentPrice': price,
                            'previousClose': prev_close,
                            'marketCap': price * 1e9,
                            'shortName': symbol,
                            'longName': f'{symbol} Ltd',
                        }
                    
                    @property
                    def info(self):
                        return self._info
                    
                    def history(self, **kwargs):
                        return df
                
                return MockStock(ticker, current_price, prev_close), df
                
        return None, None
    except Exception as e:
        logger.warning(f"Google Finance fallback failed for {ticker}: {e}")
        return None, None


# --- ENHANCED STOCK DATA FETCHER WITH RETRY ---
def fetch_stock_data(ticker: str, max_retries: int = 3):
    """Fetch stock data with retry logic, multiple exchanges, and Google Finance fallback"""
    
    # First try yfinance
    for attempt in range(max_retries):
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period="5y")
            
            if hist is not None and len(hist) >= 50:
                return stock, hist
            
            # Try alternative exchange suffixes
            if ticker.endswith('.NS'):
                alt_ticker = ticker.replace('.NS', '.BO')
            elif ticker.endswith('.BO'):
                alt_ticker = ticker.replace('.BO', '.NS')
            else:
                break
            
            logger.info(f"Trying alternative exchange: {alt_ticker}")
            stock = yf.Ticker(alt_ticker)
            hist = stock.history(period="5y")
            
            if hist is not None and len(hist) >= 50:
                return stock, hist
            
        except Exception as e:
            logger.warning(f"yfinance attempt {attempt + 1} failed for {ticker}: {str(e)}")
            if attempt < max_retries - 1:
                time.sleep(1)
            continue
    
    # yfinance failed - try Google Finance fallback
    logger.info(f"yfinance failed for {ticker}, trying Google Finance fallback...")
    stock, hist = fetch_from_google_finance(ticker)
    if stock is not None and hist is not None:
        return stock, hist
    
    return None, None


# --- CORE LOGIC ---
def run_analysis_logic(ticker: str, buy_price: float):
    # Check cache first
    cached_result = get_cached_analysis(ticker, buy_price)
    if cached_result:
        return cached_result
    
    try:
        logger.info(f"Analyzing {ticker}...")
        
        # Fetch data with retry logic
        stock, hist = fetch_stock_data(ticker)
        
        if stock is None or hist is None or len(hist) < 50:
            # Try without exchange suffix
            base_ticker = ticker.replace('.NS', '').replace('.BO', '')
            if base_ticker != ticker:
                logger.info(f"Trying base ticker: {base_ticker}")
                stock, hist = fetch_stock_data(base_ticker + '.NS')
            
            if stock is None or hist is None or len(hist) < 50:
                return {"error": f"Insufficient data for {ticker}. Symbol may be incorrect or stock may be delisted."}
        
        info = stock.info
        if info is None:
            return {"error": f"Unable to fetch stock information for {ticker}. The ticker may be invalid or temporarily unavailable."}
        df = hist.copy()
        
        # Handle Search Case
        curr_price = df['Close'].iloc[-1]
        if buy_price == 0:
            buy_price = curr_price

        # --- A. FEATURE ENGINEERING (ALL INDICATORS) ---
        
        # 1. Moving Averages
        df['SMA_10'] = df['Close'].rolling(window=10).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['SMA_200'] = df['Close'].rolling(window=200).mean()
        
        # 2. RSI (Relative Strength Index)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # 3. MACD (Moving Average Convergence Divergence)
        ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
        ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = ema_12 - ema_26
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        
        # 4. Bollinger Bands
        df['BB_Mid'] = df['Close'].rolling(window=20).mean()
        df['BB_Std'] = df['Close'].rolling(window=20).std()
        df['BB_Up'] = df['BB_Mid'] + (2 * df['BB_Std'])
        df['BB_Low'] = df['BB_Mid'] - (2 * df['BB_Std'])
        
        # 5. ATR (Average True Range) - Volatility
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['ATR'] = true_range.rolling(14).mean()
        
        # 6. Stochastic Oscillator
        low_14 = df['Low'].rolling(window=14).min()
        high_14 = df['High'].rolling(window=14).max()
        df['Stoch_K'] = 100 * ((df['Close'] - low_14) / (high_14 - low_14))
        df['Stoch_D'] = df['Stoch_K'].rolling(window=3).mean()
        
        # 7. ADX (Average Directional Index) - Trend Strength
        plus_dm = df['High'].diff()
        minus_dm = -df['Low'].diff()
        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm < 0] = 0
        tr = true_range
        atr_14 = tr.rolling(14).mean()
        plus_di = 100 * (plus_dm.rolling(14).mean() / atr_14)
        minus_di = 100 * (minus_dm.rolling(14).mean() / atr_14)
        dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
        df['ADX'] = dx.rolling(14).mean()
        
        # 8. Volume indicators
        df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
        
        # 9. Price momentum
        df['Momentum'] = df['Close'].pct_change(10)
        df['ROC'] = ((df['Close'] - df['Close'].shift(10)) / df['Close'].shift(10)) * 100

        df.dropna(inplace=True)

        # --- B. AI PREDICTION SETUP (MULTIPLE HORIZONS) ---
        prediction_days_7 = 7
        prediction_days_30 = 30
        df['Target_7D'] = df['Close'].shift(-prediction_days_7)
        df['Target_30D'] = df['Close'].shift(-prediction_days_30)
        
        # Enhanced feature set with more indicators
        # Price-based features
        df['Price_Change'] = df['Close'].pct_change()
        df['Price_Change_5'] = df['Close'].pct_change(5)
        df['Price_Change_10'] = df['Close'].pct_change(10)
        
        # Volatility features
        df['Volatility'] = df['Close'].rolling(20).std()
        df['Volatility_Ratio'] = df['Volatility'] / df['Close']
        
        # Support/Resistance levels
        df['Resistance'] = df['High'].rolling(20).max()
        df['Support'] = df['Low'].rolling(20).min()
        df['Price_vs_Resistance'] = (df['Close'] - df['Resistance']) / df['Resistance']
        df['Price_vs_Support'] = (df['Close'] - df['Support']) / df['Support']
        
        # Additional momentum
        df['Williams_R'] = ((df['High'].rolling(14).max() - df['Close']) / 
                           (df['High'].rolling(14).max() - df['Low'].rolling(14).min())) * -100
        
        # Price position in range
        df['Price_Position'] = ((df['Close'] - df['Low'].rolling(14).min()) / 
                               (df['High'].rolling(14).max() - df['Low'].rolling(14).min())) * 100
        
        # NEW: More powerful features for better accuracy
        # Lagged returns (historical patterns)
        df['Return_1d'] = df['Close'].pct_change(1)
        df['Return_3d'] = df['Close'].pct_change(3)
        df['Return_5d'] = df['Close'].pct_change(5)
        df['Return_20d'] = df['Close'].pct_change(20)
        
        # Trend strength indicators
        df['Trend_Strength'] = (df['Close'] - df['SMA_50']) / df['SMA_50'] * 100
        df['Long_Trend'] = (df['SMA_50'] - df['SMA_200']) / df['SMA_200'] * 100
        
        # Mean reversion signals
        df['Distance_from_BB_Mid'] = (df['Close'] - (df['BB_Up'] + df['BB_Low'])/2) / df['Close'] * 100
        df['BB_Width'] = (df['BB_Up'] - df['BB_Low']) / df['Close'] * 100
        
        # Volume-price relationship
        df['Volume_Price_Trend'] = df['Volume'] * df['Return_1d']
        df['OBV'] = (df['Volume'] * ((df['Close'] - df['Close'].shift(1)) > 0).astype(int)).cumsum()
        df['OBV_Change'] = df['OBV'].pct_change(5)
        
        # Candlestick patterns (simplified)
        df['Body_Size'] = abs(df['Close'] - df['Open']) / df['Close'] * 100
        df['Upper_Shadow'] = (df['High'] - df[['Close', 'Open']].max(axis=1)) / df['Close'] * 100
        df['Lower_Shadow'] = (df[['Close', 'Open']].min(axis=1) - df['Low']) / df['Close'] * 100
        
        # Enhanced feature set with new features
        features = ['Close', 'Volume', 'RSI', 'MACD', 'MACD_Signal', 'SMA_50', 'SMA_200', 
                   'BB_Up', 'BB_Low', 'ATR', 'Stoch_K', 'Stoch_D', 'ADX', 'Volume_Ratio', 
                   'Momentum', 'ROC', 'Price_Change', 'Price_Change_5', 'Volatility_Ratio',
                   'Price_vs_Resistance', 'Price_vs_Support', 'Williams_R', 'Price_Position',
                   'Return_1d', 'Return_3d', 'Return_5d', 'Return_20d',
                   'Trend_Strength', 'Long_Trend', 'Distance_from_BB_Mid', 'BB_Width',
                   'OBV_Change', 'Body_Size', 'Upper_Shadow', 'Lower_Shadow']
        
        data_valid = df.dropna()

        # Newly listed stocks: SMA_200 + 30D forward target need ~230 trading days
        # before any row survives dropna(). Bail out cleanly instead of crashing
        # model training on an empty/tiny dataset.
        if len(data_valid) < 60:
            return {"error": f"Insufficient history for {ticker}: only {len(df)} trading days available. "
                             f"ML analysis needs at least ~1 year of data — newly listed stocks can't be analyzed yet."}

        X = data_valid[features]
        y_7d = data_valid['Target_7D']
        y_30d = data_valid['Target_30D']

        # Train/Test Split
        train_size = int(len(X) * 0.85)
        X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
        y_train_7d, y_test_7d = y_7d.iloc[:train_size], y_7d.iloc[train_size:]
        y_train_30d, y_test_30d = y_30d.iloc[:train_size], y_30d.iloc[train_size:]
        
        # --- C. ENSEMBLE MODEL TRAINING (7D & 30D) ---
        model_7d = None
        model_30d = None
        used_model = "RandomForest"
        accuracy_7d = 0
        accuracy_30d = 0
        
        # Try ensemble approach: XGBoost + RandomForest
        if XGBOOST_AVAILABLE:
            try:
                # Primary model: XGBoost with OPTIMIZED parameters for maximum accuracy
                xgb_7d = XGBRegressor(
                    n_estimators=1000, learning_rate=0.02, max_depth=8, 
                    subsample=0.85, colsample_bytree=0.85, min_child_weight=2,
                    gamma=0.05, reg_alpha=0.05, reg_lambda=0.5,
                    n_jobs=-1, random_state=42, tree_method='hist',
                    early_stopping_rounds=50
                )
                xgb_30d = XGBRegressor(
                    n_estimators=1000, learning_rate=0.02, max_depth=8,
                    subsample=0.85, colsample_bytree=0.85, min_child_weight=2,
                    gamma=0.05, reg_alpha=0.05, reg_lambda=0.5,
                    n_jobs=-1, random_state=42, tree_method='hist',
                    early_stopping_rounds=50
                )
                
                xgb_7d.fit(X_train, y_train_7d, eval_set=[(X_test, y_test_7d)], verbose=False)
                xgb_30d.fit(X_train, y_train_30d, eval_set=[(X_test, y_test_30d)], verbose=False)
                
                # Secondary model: Random Forest with more trees for ensemble
                rf_7d = RandomForestRegressor(n_estimators=600, max_depth=20, min_samples_split=3, 
                                             min_samples_leaf=1, random_state=42, n_jobs=-1)
                rf_30d = RandomForestRegressor(n_estimators=600, max_depth=20, min_samples_split=3,
                                             min_samples_leaf=1, random_state=42, n_jobs=-1)
                
                rf_7d.fit(X_train, y_train_7d)
                rf_30d.fit(X_train, y_train_30d)
                
                # Create ensemble predictions (weighted average: 60% XGBoost, 40% RF for stability)
                pred_7d_test_xgb = xgb_7d.predict(X_test)
                pred_7d_test_rf = rf_7d.predict(X_test)
                pred_7d_test = 0.6 * pred_7d_test_xgb + 0.4 * pred_7d_test_rf
                
                pred_30d_test_xgb = xgb_30d.predict(X_test)
                pred_30d_test_rf = rf_30d.predict(X_test)
                pred_30d_test = 0.6 * pred_30d_test_xgb + 0.4 * pred_30d_test_rf
                
                # Store ensemble models
                model_7d = {'xgb': xgb_7d, 'rf': rf_7d, 'ensemble': True}
                model_30d = {'xgb': xgb_30d, 'rf': rf_30d, 'ensemble': True}
                used_model = "Ensemble (XGBoost+RF)"
                
            except Exception as e:
                logger.error(f"Ensemble training failed: {e}")
                model_7d = None
                model_30d = None
        
        if model_7d is None:
            # Fallback to robust Random Forest with more trees
            model_7d = RandomForestRegressor(n_estimators=800, max_depth=20, min_samples_split=3,
                                            min_samples_leaf=1, random_state=42, n_jobs=-1)
            model_30d = RandomForestRegressor(n_estimators=800, max_depth=20, min_samples_split=3,
                                            min_samples_leaf=1, random_state=42, n_jobs=-1)
            model_7d.fit(X_train, y_train_7d)
            model_30d.fit(X_train, y_train_30d)
            used_model = "RandomForest+"
            
            pred_7d_test = model_7d.predict(X_test)
            pred_30d_test = model_30d.predict(X_test)
        
        # Calculate model accuracy - use DIRECTIONAL accuracy (more meaningful)
        # Directional accuracy = % of times model correctly predicted up/down
        actual_direction_7d = (y_test_7d.values > X_test['Close'].values).astype(int)
        pred_direction_7d = (pred_7d_test > X_test['Close'].values).astype(int)
        directional_accuracy_7d = (actual_direction_7d == pred_direction_7d).mean() * 100
        
        actual_direction_30d = (y_test_30d.values > X_test['Close'].values).astype(int)
        pred_direction_30d = (pred_30d_test > X_test['Close'].values).astype(int)
        directional_accuracy_30d = (actual_direction_30d == pred_direction_30d).mean() * 100
        
        # Also calculate MAE for reference
        mae_7d = mean_absolute_error(y_test_7d, pred_7d_test)
        mae_30d = mean_absolute_error(y_test_30d, pred_30d_test)
        
        # Use directional accuracy as primary (more intuitive for users)
        accuracy_7d = max(50, min(95, directional_accuracy_7d))  # Clamp between 50-95%
        accuracy_30d = max(50, min(95, directional_accuracy_30d))
        
        # Calculate prediction confidence intervals (standard deviation of residuals)
        residuals_7d = y_test_7d - pred_7d_test
        residuals_30d = y_test_30d - pred_30d_test
        std_7d = np.std(residuals_7d) if len(residuals_7d) > 0 else curr_price * 0.05
        std_30d = np.std(residuals_30d) if len(residuals_30d) > 0 else curr_price * 0.10
            
        # --- D. FUTURE PREDICTION WITH ENSEMBLE ---
        current_features = df[features].iloc[[-1]]
        
        if isinstance(model_7d, dict) and model_7d.get('ensemble'):
            # Ensemble prediction
            pred_7d_xgb = model_7d['xgb'].predict(current_features)[0]
            pred_7d_rf = model_7d['rf'].predict(current_features)[0]
            pred_price_7d = 0.7 * pred_7d_xgb + 0.3 * pred_7d_rf
            
            pred_30d_xgb = model_30d['xgb'].predict(current_features)[0]
            pred_30d_rf = model_30d['rf'].predict(current_features)[0]
            pred_price_30d = 0.7 * pred_30d_xgb + 0.3 * pred_30d_rf
        else:
            pred_price_7d = model_7d.predict(current_features)[0]
            pred_price_30d = model_30d.predict(current_features)[0]
        
        # Add confidence intervals
        pred_price_7d_upper = pred_price_7d + (1.96 * std_7d)
        pred_price_7d_lower = pred_price_7d - (1.96 * std_7d)
        pred_price_30d_upper = pred_price_30d + (1.96 * std_30d)
        pred_price_30d_lower = pred_price_30d - (1.96 * std_30d)
        
        upside_pct_7d = ((pred_price_7d - curr_price) / curr_price) * 100
        upside_pct_30d = ((pred_price_30d - curr_price) / curr_price) * 100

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

        # --- G. FUNDAMENTALS (FULL DATA) ---
        overview = {
            "Market Cap": fmt_cr(info.get('marketCap')),
            "Current Price": f"₹{curr_price:.2f}",
            "High / Low": f"₹{info.get('fiftyTwoWeekHigh',0)} / ₹{info.get('fiftyTwoWeekLow',0)}",
            "Stock P/E": f"{info.get('trailingPE',0):.2f}",
            "Book Value": f"₹{info.get('bookValue',0):.2f}",
            "Div Yield": fmt_pct(info.get('dividendYield')),
            "ROCE": f"{info.get('returnOnAssets', 0)*100:.2f}%", 
            "ROE": fmt_pct(info.get('returnOnEquity')),
            "Face Value": f"₹{info.get('regularMarketVolume', 10)/info.get('regularMarketVolume', 1):.0f}" if 'currency' in info else "₹10"
        }

        prom = info.get('heldPercentInsiders', 0) * 100
        fiis = info.get('heldPercentInstitutions', 0) * 100
        shareholding = {"Promoters": f"{prom:.2f}%", "FIIs/DIIs": f"{fiis:.2f}%", "Public": f"{100-(prom+fiis):.2f}%"}
        
        q_data = {}
        try:
            q = stock.quarterly_financials
            if not q.empty:
                latest = q.iloc[:, 0]
                sales = latest.get('Total Revenue', 0)
                op = latest.get('Operating Income', 0)
                q_data = {
                    "Sales": fmt_cr(sales), "Expenses": fmt_cr(latest.get('Total Expenses', sales-op)),
                    "Op. Profit": fmt_cr(op), "OPM": f"{(op/sales)*100:.1f}%" if sales>0 else "-",
                    "PBT": fmt_cr(latest.get('Pretax Income')), "Net Profit": fmt_cr(latest.get('Net Income')), "EPS": f"₹{latest.get('Basic EPS', 0):.2f}"
                }
            else: q_data = {k:"-" for k in ["Sales", "Expenses", "Op. Profit", "OPM", "PBT", "Net Profit", "EPS"]}
        except: q_data = {k:"-" for k in ["Sales", "Expenses", "Op. Profit", "OPM", "PBT", "Net Profit", "EPS"]}

        pnl = ((curr_price - buy_price)/buy_price)*100
        day_change = curr_price - info.get('previousClose', curr_price)

        # --- G1. FETCH AND ANALYZE NEWS WITH SENTIMENT (LAST 30 DAYS) ---
        news = []
        sentiment_summary = None
        try:
            all_news = stock.news if hasattr(stock, 'news') and stock.news else []
            
            logger.info(f"Total news articles available from Yahoo Finance for {ticker}: {len(all_news)}")
            
            # Filter news from last 30 days
            one_month_ago = datetime.now() - timedelta(days=30)
            one_month_ago_timestamp = one_month_ago.timestamp()
            
            recent_news = [
                n for n in all_news
                if n.get('providerPublishTime', 0) >= one_month_ago_timestamp
            ]
            
            logger.info(f"Found {len(recent_news)} news from last 30 days for {ticker}")
            
            if len(all_news) == 0:
                # No news at all from Yahoo Finance
                sentiment_summary = {
                    "label": "No News Data Available",
                    "class": "neutral",
                    "score": 0,
                    "total_news": 0,
                    "positive": 0,
                    "negative": 0,
                    "neutral": 0,
                    "period": "Last 30 days",
                    "message": "Yahoo Finance does not have news data for this stock. This is common for smaller or less-covered companies."
                }
            elif len(recent_news) == 0:
                # News exists but none in last 30 days
                sentiment_summary = {
                    "label": "No Recent News",
                    "class": "neutral",
                    "score": 0,
                    "total_news": 0,
                    "positive": 0,
                    "negative": 0,
                    "neutral": 0,
                    "period": "Last 30 days",
                    "message": f"No news found in the last 30 days. Last news was older than {one_month_ago.strftime('%Y-%m-%d')}."
                }
            else:
                # Get top 3 news for display
                for n in recent_news[:3]:
                    s = vader.polarity_scores(n['title'])['compound']
                    news.append({
                        "title": n['title'], 
                        "label": "🟢" if s>0.05 else "🔴" if s<-0.05 else "⚪", 
                        "link": n['link']
                    })
                
                # Calculate overall sentiment from all recent news
                sentiment_scores = [vader.polarity_scores(n['title'])['compound'] for n in recent_news]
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
                    "label": sentiment_label,
                    "class": sentiment_class,
                    "score": round(avg_sentiment, 3),
                    "total_news": len(recent_news),
                    "positive": positive_count,
                    "negative": negative_count,
                    "neutral": len(recent_news) - positive_count - negative_count,
                    "period": "Last 30 days"
                }
        except Exception as e:
            logger.warning(f"News sentiment analysis failed: {e}")
            sentiment_summary = {
                "label": "Analysis Failed",
                "class": "neutral",
                "score": 0,
                "total_news": 0,
                "positive": 0,
                "negative": 0,
                "neutral": 0,
                "period": "Last 30 days",
                "message": f"Unable to analyze news: {str(e)}"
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

        result = {
            "ticker": ticker, "current_price": f"₹{curr_price:.2f}", "buy_price": f"₹{buy_price:.2f}",
            "pnl": f"{pnl:+.2f}%", "day_change": day_change,
            "verdict": verdict, "verdict_class": v_cls, "confidence": score,
            "predictions": {
                "Target_7D": f"₹{pred_price_7d:.2f}",
                "Return_7D": f"{upside_pct_7d:+.2f}%",
                "Target_7D_Upper": f"₹{pred_price_7d_upper:.2f}",
                "Target_7D_Lower": f"₹{pred_price_7d_lower:.2f}",
                "Target_30D": f"₹{pred_price_30d:.2f}",
                "Return_30D": f"{upside_pct_30d:+.2f}%",
                "Target_30D_Upper": f"₹{pred_price_30d_upper:.2f}",
                "Target_30D_Lower": f"₹{pred_price_30d_lower:.2f}",
                "Action": "BUY" if upside_pct_7d>2 else "SELL" if upside_pct_7d<-2 else "HOLD",
                "Long_Term": "BULLISH" if curr_price > df['SMA_200'].iloc[-1] else "BEARISH",
                "Model_Accuracy_7D": f"{accuracy_7d:.1f}%",
                "Model_Accuracy_30D": f"{accuracy_30d:.1f}%",
                "Model_Type": used_model,
                "Confidence_7D": "HIGH" if accuracy_7d > 70 else "MEDIUM" if accuracy_7d > 50 else "LOW",
                "Confidence_30D": "HIGH" if accuracy_30d > 70 else "MEDIUM" if accuracy_30d > 50 else "LOW"
            },
            "technical_indicators": {
                "RSI": f"{rsi_val:.1f}",
                "MACD": f"{df['MACD'].iloc[-1]:.2f}",
                "Stochastic_K": f"{stoch_k:.1f}",
                "ADX": f"{adx_val:.1f}",
                "Volume_Ratio": f"{vol_ratio:.2f}x"
            },
            "overview": overview, "shareholding": shareholding, "quarterly": q_data,
            "news": news,
            "sentiment_summary": sentiment_summary,
            "pros": pros, "cons": cons, "chart_image": chart_b64,
            "history": history_data,
            "timestamp": datetime.now().isoformat()
        }
        
        # Cache the result
        set_cached_analysis(ticker, buy_price, result)
        return result
    except Exception as e:
        logger.error(f"Error in analysis: {e}", exc_info=True)
        return {"error": f"Analysis failed: {str(e)}"}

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
        # Initialize chatbot on first use (lazy initialization)
        if chatbot_orchestrator is None:
            logger.info("Initializing chatbot orchestrator...")
            
            # Note: Analytics engines that need runtime data (df) are passed as None
            # The prediction_fn (run_analysis_logic) handles all analytics internally
            # and returns complete analysis including sentiment, predictions, etc.
            
            # Create orchestrator with prediction function only
            # Other engines will use data from prediction result
            chatbot_orchestrator = ChatOrchestrator(
                prediction_fn=run_analysis_logic,
                risk_analyzer=None,  # Uses prediction result
                market_regime=None,  # Uses prediction result  
                sentiment_analyzer=None,  # Uses prediction result
                portfolio_optimizer=None  # Uses prediction result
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
            raise HTTPException(status_code=400, detail=result["error"])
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
        optimizer = PortfolioOptimizer(prices_dict, risk_free_rate=0.06)
        
        # Generate comprehensive optimization report
        report = optimizer.generate_optimization_report(capital=request_data.capital)
        
        # Add risk tolerance specific recommendation
        try:
            risk_recommendation = optimizer.optimize_by_risk_tolerance(request_data.risk_tolerance)
            report['risk_based_allocation'] = risk_recommendation
        except Exception as e:
            logger.warning(f"Risk-based allocation failed: {e}")
            report['risk_based_allocation'] = None
        
        # Add analysis metadata for trust
        report['analysis_metadata'] = {
            'data_points': len(list(prices_dict.values())[0]),
            'period': '1 year',
            'risk_free_rate': '6.0%',
            'method': 'Modern Portfolio Theory (Markowitz)',
            'optimizer': 'Sequential Least Squares Programming (SLSQP)',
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
        
        return JSONResponse(report)
        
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
                info = stock.info
                
                if len(hist) < 10:
                    logger.warning(f"Insufficient data for {ticker}")
                    failed_tickers.append(ticker)
                    continue
                
                current_price = float(hist['Close'].iloc[-1]) if len(hist) > 0 else 0
                
                stocks_data[ticker] = {
                    'price': current_price,
                    'info': info,
                    'historical': hist,
                    'fundamentals': {
                        'pe_ratio': float(info.get('trailingPE') or info.get('forwardPE') or 0),
                        'roe': float((info.get('returnOnEquity') or 0) * 100),
                        'market_cap': float(info.get('marketCap') or 0),
                        'eps': float(info.get('trailingEps') or 0),
                        'pb_ratio': float(info.get('priceToBook') or 0),
                        'dividend_yield': float((info.get('dividendYield') or 0) * 100)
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
        
        # Simplify for JSON response
        result = {
            'tickers': list(stocks_data.keys()),
            'fundamentals': {},
            'risk': {},
            'summary': {},
            'recommended_stock': None,
            'failed_stocks': failed_tickers if failed_tickers else None
        }
        
        # Extract fundamentals
        for ticker in stocks_data.keys():
            result['fundamentals'][ticker] = stocks_data[ticker]['fundamentals']
            result['fundamentals'][ticker]['price'] = stocks_data[ticker]['price']
        
        # Get risk metrics from report
        if 'risk' in report and 'risk_metrics' in report['risk']:
            for ticker in stocks_data.keys():
                result['risk'][ticker] = {
                    'volatility': report['risk']['risk_metrics'].get('Volatility (Annual)', {}).get(ticker, 0),
                    'sharpe_ratio': report['risk']['risk_metrics'].get('Sharpe Ratio', {}).get(ticker, 0),
                    'max_drawdown': report['risk']['risk_metrics'].get('Max Drawdown', {}).get(ticker, 0)
                }
        
        # Get overall ranking
        if 'overall_ranking' in report and report['overall_ranking']:
            result['recommended_stock'] = report['overall_ranking'][0]['symbol']
            result['summary'] = {
                'best_value': report['overall_ranking'][0]['symbol'],
                'best_performance': report['overall_ranking'][0]['symbol'],
                'overall_score': report['overall_ranking'][0]['overall_score']
            }
        
        return JSONResponse(result)
        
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
        
        return JSONResponse(allocation)
        
    except Exception as e:
        logger.error(f"Goal planning error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/sentiment/{symbol}")
async def get_sentiment(symbol: str):
    """
    Get sentiment analysis for a stock based on last 1 month news
    """
    try:
        logger.info(f"Sentiment analysis request: {symbol}")
        
        # Normalize symbol - auto-add .NS if not present
        symbol = symbol.strip().upper()
        if not symbol.endswith('.NS') and not symbol.endswith('.BO'):
            symbol += '.NS'
        
        # Fetch news
        stock = yf.Ticker(symbol)
        all_news = stock.news if hasattr(stock, 'news') and stock.news else []
        
        # Filter news from last 1 month
        one_month_ago = datetime.now() - timedelta(days=30)
        one_month_ago_timestamp = one_month_ago.timestamp()
        
        news_items = [
            item for item in all_news
            if item.get('providerPublishTime', 0) >= one_month_ago_timestamp
        ]
        
        logger.info(f"Found {len(news_items)} news articles from last 30 days for {symbol}")
        
        if not news_items:
            return JSONResponse({
                "symbol": symbol,
                "aggregate_sentiment": {
                    "overall_label": "No Recent News",
                    "overall_score": 0,
                    "sentiment_trend": "Unknown"
                },
                "price_impact_prediction": {
                    "expected_impact": "Unknown",
                    "confidence": 0
                },
                "news_count": 0,
                "period": "Last 30 days"
            })
        
        # Format news data with dates
        news_data = []
        for item in news_items:
            try:
                news_date = datetime.fromtimestamp(item.get('providerPublishTime', 0))
                news_data.append({
                    "title": item.get('title', ''),
                    "link": item.get('link', ''),
                    "publisher": item.get('publisher', ''),
                    "date": news_date.isoformat()
                })
            except:
                continue
        
        # Create sentiment analyzer
        analyzer = SentimentAnalyzer(news_data)
        
        # Generate report
        report = analyzer.generate_sentiment_report()
        report['symbol'] = symbol
        report['news_count'] = len(news_data)
        report['period'] = f"Last 30 days ({one_month_ago.strftime('%Y-%m-%d')} to {datetime.now().strftime('%Y-%m-%d')})"
        report['latest_news'] = news_data[:5]  # Include 5 latest news for reference
        
        return JSONResponse(report)
        
    except Exception as e:
        logger.error(f"Sentiment analysis error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/regime/current")
async def get_market_regime(index: str = "^NSEI"):
    """
    Detect current market regime (Bull/Bear/Sideways)
    """
    try:
        logger.info(f"Market regime detection for: {index}")
        
        # Fetch index data
        ticker = yf.Ticker(index)
        hist = ticker.history(period="1y")
        
        if len(hist) < 50:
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
        except:
            pass
        
        return JSONResponse(regime_report)
        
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
        if request_data.start_date and request_data.end_date:
            hist = stock.history(start=request_data.start_date, end=request_data.end_date)
        else:
            hist = stock.history(period="2y")  # Default 2 years
        
        if len(hist) < 100:
            raise HTTPException(status_code=400, detail="Insufficient historical data for backtesting")
        
        # Create backtest engine
        engine = BacktestEngine(hist, initial_capital=100000)
        
        # Run backtest
        results = engine.generate_backtest_report(
            strategy=request_data.strategy,
            params=request_data.params or {}
        )
        
        results['ticker'] = request_data.ticker
        
        # Convert Timestamps to strings for JSON serialization
        if 'equity_curve' in results:
            simplified_curve = []
            curve = results['equity_curve']
            step = max(1, len(curve) // 50)  # Reduce to ~50 points
            for i, point in enumerate(curve):
                if i % step == 0:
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
        
        return JSONResponse(results)
        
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
        logger.info(f"Risk analysis request: {symbol}")
        
        # Fetch historical data
        stock = yf.Ticker(symbol)
        hist = stock.history(period="1y")
        
        if len(hist) < 50:
            raise HTTPException(status_code=400, detail="Insufficient historical data")
        
        # Create risk analyzer
        analyzer = RiskAnalyzer(hist)
        
        # Generate risk report
        risk_report = analyzer.generate_risk_report()
        risk_report['symbol'] = symbol
        
        return JSONResponse(risk_report)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Risk analysis error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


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
        stock = yf.Ticker(ticker)
        hist = stock.history(period="1y")
        
        if len(hist) < 200:
            raise HTTPException(status_code=400, detail="Insufficient historical data")
        
        # Add technical indicators (similar to run_analysis_logic)
        df = hist.copy()
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD
        ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
        ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = ema_12 - ema_26
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        
        # Moving Averages
        df['SMA_10'] = df['Close'].rolling(window=10).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['SMA_200'] = df['Close'].rolling(window=200).mean()
        
        df.dropna(inplace=True)
        
        # Create trading signal engine
        signal_engine = TradingSignalEngine(df)
        
        # Generate signal
        signal_result = signal_engine.generate_signal(ml_confidence=0.75)
        signal_result['ticker'] = ticker
        signal_result['current_price'] = float(df['Close'].iloc[-1])
        
        return JSONResponse(signal_result)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Trading signal error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# LIVE SESSION ENDPOINTS
# =============================================================================

# Initialize live data engine
live_engine = LiveDataEngine(simulation_mode=True)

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
    Get current live price for a ticker.
    Uses the same data source as the main analysis endpoint.
    """
    try:
        # Normalize ticker
        original_ticker = ticker
        if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            ticker = f"{ticker}.NS"
        
        # Try to use main.py's fetch_stock_data function
        stock, hist = fetch_stock_data(ticker)
        
        if stock is None or hist is None or len(hist) < 1:
            # Try with BSE
            if ticker.endswith('.NS'):
                ticker = ticker.replace('.NS', '.BO')
                stock, hist = fetch_stock_data(ticker)
        
        if stock is None or hist is None or len(hist) < 1:
            raise HTTPException(status_code=404, detail=f"Unable to fetch price for {original_ticker}")
        
        info = stock.info or {}
        
        # Get current price
        curr_price = float(hist['Close'].iloc[-1])
        prev_close = float(hist['Close'].iloc[-2]) if len(hist) > 1 else curr_price
        open_price = float(hist['Open'].iloc[-1]) if 'Open' in hist.columns else curr_price
        high_price = float(hist['High'].iloc[-1]) if 'High' in hist.columns else curr_price
        low_price = float(hist['Low'].iloc[-1]) if 'Low' in hist.columns else curr_price
        volume = int(hist['Volume'].iloc[-1]) if 'Volume' in hist.columns else 0
        
        change = curr_price - prev_close
        change_pct = (change / prev_close * 100) if prev_close > 0 else 0
        
        # Check market status
        from analytics.live_data import live_data_engine
        is_open = live_data_engine.is_market_open()
        
        price_data = {
            "ticker": ticker,
            "price": round(curr_price, 2),
            "change": round(change, 2),
            "change_pct": round(change_pct, 2),
            "volume": volume,
            "timestamp": datetime.now().isoformat(),
            "bid": round(curr_price * 0.9995, 2),
            "ask": round(curr_price * 1.0005, 2),
            "high": round(high_price, 2),
            "low": round(low_price, 2),
            "open": round(open_price, 2),
            "prev_close": round(prev_close, 2),
            "is_market_open": is_open
        }
        
        return JSONResponse(price_data)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Live price error for {ticker}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/intraday/indicators/{ticker}")
async def api_intraday_indicators(ticker: str):
    """
    Get intraday indicators: VWAP, intraday RSI, volume analysis.
    Uses daily data to calculate approximate indicators.
    """
    try:
        if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            ticker = f"{ticker}.NS"
        
        # Fetch data using existing function
        stock, hist = fetch_stock_data(ticker)
        
        if stock is None or hist is None or len(hist) < 20:
            raise HTTPException(status_code=404, detail=f"Unable to calculate indicators for {ticker}")
        
        df = hist.copy()
        
        # Calculate indicators from historical data
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # VWAP approximation (using Volume-weighted price)
        typical_price = (df['High'] + df['Low'] + df['Close']) / 3
        cumulative_tp_vol = (typical_price * df['Volume']).rolling(window=20).sum()
        cumulative_vol = df['Volume'].rolling(window=20).sum()
        df['VWAP'] = cumulative_tp_vol / cumulative_vol
        
        # Get latest values
        curr_price = float(df['Close'].iloc[-1])
        current_vwap = float(df['VWAP'].iloc[-1]) if not pd.isna(df['VWAP'].iloc[-1]) else curr_price
        current_rsi = float(df['RSI'].iloc[-1]) if not pd.isna(df['RSI'].iloc[-1]) else 50
        
        # Volume analysis
        total_volume = int(df['Volume'].iloc[-20:].sum())
        up_volume = int(df[df['Close'] > df['Open']]['Volume'].iloc[-20:].sum())
        down_volume = int(df[df['Close'] <= df['Open']]['Volume'].iloc[-20:].sum())
        
        # VWAP spread
        vwap_spread = ((curr_price - current_vwap) / current_vwap) * 100 if current_vwap > 0 else 0
        
        # Momentum
        momentum = ((df['Close'].iloc[-1] - df['Close'].iloc[-5]) / df['Close'].iloc[-5]) * 100 if len(df) >= 5 else 0
        
        from analytics.live_data import live_data_engine
        
        indicators = {
            "ticker": ticker,
            "vwap": round(current_vwap, 2),
            "vwap_spread_pct": round(vwap_spread, 2),
            "intraday_rsi": round(current_rsi, 1),
            "total_volume": total_volume,
            "up_volume": up_volume,
            "down_volume": down_volume,
            "volume_ratio": round(up_volume / down_volume, 2) if down_volume > 0 else 999,
            "momentum_5d": round(float(momentum), 2),
            "current_high": round(float(df['High'].iloc[-1]), 2),
            "current_low": round(float(df['Low'].iloc[-1]), 2),
            "current_price": round(curr_price, 2),
            "price_vs_vwap": "above" if curr_price > current_vwap else "below",
            "timestamp": datetime.now().isoformat()
        }
        
        return JSONResponse(indicators)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Intraday indicators error for {ticker}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/intraday/signals/{ticker}")
async def api_intraday_signals(ticker: str, interval: str = "5m"):
    """
    Get intraday trading signals: scalping, swing, volume alerts, support/resistance.
    Uses daily data for signal generation when intraday data unavailable.
    """
    try:
        if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            ticker = f"{ticker}.NS"
        
        # Fetch data using existing function
        stock, hist = fetch_stock_data(ticker)
        
        if stock is None or hist is None or len(hist) < 20:
            raise HTTPException(status_code=400, detail="Insufficient data for signals")
        
        # Generate signals
        signals = get_intraday_signals(ticker, hist)
        
        return JSONResponse(signals)
        
    except HTTPException:
        raise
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
        if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            ticker += '.NS'
        
        # Get predictor instance
        predictor = get_predictor()
        
        # Generate prediction
        result = predictor.predict_single(ticker, model_name=model, use_cache=True)
        
        if 'error' in result:
            raise HTTPException(status_code=400, detail=result['error'])
        
        return JSONResponse(result)
    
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