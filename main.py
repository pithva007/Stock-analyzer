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

from fastapi import FastAPI, Request, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# --- LOGGING SETUP ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- CONFIG ---
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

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

app = FastAPI(title="Zenith Pro AI", description="High-Performance Financial Dashboard")
templates = Jinja2Templates(directory="templates")

# --- CORS SETUP ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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

# --- ENHANCED STOCK DATA FETCHER WITH RETRY ---
def fetch_stock_data(ticker: str, max_retries: int = 3):
    """Fetch stock data with retry logic and multiple exchange attempts"""
    for attempt in range(max_retries):
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period="5y")
            
            if len(hist) >= 50:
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
            
            if len(hist) >= 50:
                return stock, hist
            
        except Exception as e:
            logger.warning(f"Attempt {attempt + 1} failed for {ticker}: {str(e)}")
            if attempt < max_retries - 1:
                time.sleep(1)  # Wait before retry
            continue
    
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
        
        # Enhanced feature set
        features = ['Close', 'Volume', 'RSI', 'MACD', 'MACD_Signal', 'SMA_50', 'SMA_200', 
                   'BB_Up', 'BB_Low', 'ATR', 'Stoch_K', 'Stoch_D', 'ADX', 'Volume_Ratio', 
                   'Momentum', 'ROC', 'Price_Change', 'Price_Change_5', 'Volatility_Ratio',
                   'Price_vs_Resistance', 'Price_vs_Support', 'Williams_R', 'Price_Position']
        
        data_valid = df.dropna()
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
                # Primary model: XGBoost with optimized parameters
                xgb_7d = XGBRegressor(
                    n_estimators=600, learning_rate=0.03, max_depth=6, 
                    subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                    gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
                    n_jobs=-1, random_state=42, tree_method='hist'
                )
                xgb_30d = XGBRegressor(
                    n_estimators=600, learning_rate=0.03, max_depth=6,
                    subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                    gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
                    n_jobs=-1, random_state=42, tree_method='hist'
                )
                
                xgb_7d.fit(X_train, y_train_7d, eval_set=[(X_test, y_test_7d)], verbose=False)
                xgb_30d.fit(X_train, y_train_30d, eval_set=[(X_test, y_test_30d)], verbose=False)
                
                # Secondary model: Random Forest for ensemble
                rf_7d = RandomForestRegressor(n_estimators=400, max_depth=15, min_samples_split=5, 
                                             min_samples_leaf=2, random_state=42, n_jobs=-1)
                rf_30d = RandomForestRegressor(n_estimators=400, max_depth=15, min_samples_split=5,
                                             min_samples_leaf=2, random_state=42, n_jobs=-1)
                
                rf_7d.fit(X_train, y_train_7d)
                rf_30d.fit(X_train, y_train_30d)
                
                # Create ensemble predictions (weighted average: 70% XGBoost, 30% RF)
                pred_7d_test_xgb = xgb_7d.predict(X_test)
                pred_7d_test_rf = rf_7d.predict(X_test)
                pred_7d_test = 0.7 * pred_7d_test_xgb + 0.3 * pred_7d_test_rf
                
                pred_30d_test_xgb = xgb_30d.predict(X_test)
                pred_30d_test_rf = rf_30d.predict(X_test)
                pred_30d_test = 0.7 * pred_30d_test_xgb + 0.3 * pred_30d_test_rf
                
                # Store ensemble models
                model_7d = {'xgb': xgb_7d, 'rf': rf_7d, 'ensemble': True}
                model_30d = {'xgb': xgb_30d, 'rf': rf_30d, 'ensemble': True}
                used_model = "Ensemble (XGBoost+RF)"
                
            except Exception as e:
                logger.error(f"Ensemble training failed: {e}")
                model_7d = None
                model_30d = None
        
        if model_7d is None:
            # Fallback to robust Random Forest
            model_7d = RandomForestRegressor(n_estimators=400, max_depth=15, min_samples_split=5,
                                            min_samples_leaf=2, random_state=42, n_jobs=-1)
            model_30d = RandomForestRegressor(n_estimators=400, max_depth=15, min_samples_split=5,
                                            min_samples_leaf=2, random_state=42, n_jobs=-1)
            model_7d.fit(X_train, y_train_7d)
            model_30d.fit(X_train, y_train_30d)
            used_model = "RandomForest"
            
            pred_7d_test = model_7d.predict(X_test)
            pred_30d_test = model_30d.predict(X_test)
        
        # Calculate model accuracy
        mae_7d = mean_absolute_error(y_test_7d, pred_7d_test)
        mae_30d = mean_absolute_error(y_test_30d, pred_30d_test)
        r2_7d = r2_score(y_test_7d, pred_7d_test)
        r2_30d = r2_score(y_test_30d, pred_30d_test)
        accuracy_7d = max(0, min(100, r2_7d * 100))
        accuracy_30d = max(0, min(100, r2_30d * 100))
        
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

        # --- F. CHART GENERATION ---
        img = io.BytesIO()
        try:
            plt.style.use('seaborn-v0_8-white') 
            fig, ax1 = plt.subplots(figsize=(10, 4.5), dpi=100)
            plot_df = df.iloc[-180:]
            dates = plot_df.index
            
            ax1.plot(dates, plot_df['Close'], color='#1e293b', linewidth=2, label='Price')
            ax1.plot(dates, plot_df['SMA_50'], color='#f59e0b', linestyle='--', linewidth=1.5, label='50 SMA')
            ax1.fill_between(dates, plot_df['BB_Up'], plot_df['BB_Low'], color='#e0f2fe', alpha=0.5, label='Bollinger')
            
            # Current Price Dot
            ax1.scatter(dates[-1], curr_price, color='#2563eb', s=80, zorder=5, edgecolor='white', linewidth=2)
            
            # 7-Day & 30-Day Forecast Lines
            last_date = dates[-1]
            future_date_7d = last_date + pd.Timedelta(days=7)
            future_date_30d = last_date + pd.Timedelta(days=30)
            color_target_7d = '#10b981' if upside_pct_7d > 0 else '#ef4444'
            color_target_30d = '#10b981' if upside_pct_30d > 0 else '#ef4444'
            ax1.plot([last_date, future_date_7d], [curr_price, pred_price_7d], color=color_target_7d, linestyle=':', linewidth=2, marker='x', label='7D Forecast')
            ax1.plot([last_date, future_date_30d], [curr_price, pred_price_30d], color=color_target_30d, linestyle='--', linewidth=1.5, marker='o', label='30D Forecast', alpha=0.7)
            ax1.legend(loc='upper left')
            
            ax1.set_title(f"{ticker} ({used_model}) - 7 Day Forecast", fontweight='bold', loc='left', fontsize=14)
            ax1.grid(True, which='major', color='#f1f5f9')
            ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)
            
            fig.autofmt_xdate(); plt.tight_layout()
            plt.savefig(img, format='png', bbox_inches='tight')
            img.seek(0); chart_b64 = base64.b64encode(img.getvalue()).decode(); plt.close(fig)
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

        news = []
        try:
            for n in (stock.news[:3] if stock.news else []):
                s = vader.polarity_scores(n['title'])['compound']
                news.append({"title": n['title'], "label": "🟢" if s>0.05 else "🔴" if s<-0.05 else "⚪", "link": n['link']})
        except: pass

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

        return {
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
            "pros": pros, "cons": cons, "chart_image": chart_b64, "news": news,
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

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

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

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        return JSONResponse(process_file_smart(contents, file.filename.lower()))
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/analyze")
def analyze_stock(req: AnalysisRequest):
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

# --- RUNNER ---
if __name__ == '__main__':
    import uvicorn
    # IMPORTANT: "main:app" string is required for workers/reload
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)