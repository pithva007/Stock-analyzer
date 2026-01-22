"""
Live Market Data Engine
Provides real-time market data streaming and intraday analysis capabilities.
Uses multiple data sources with fallbacks for reliability.
"""

import asyncio
import random
import logging
import requests
from datetime import datetime, timedelta, time
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass
import pytz
import pandas as pd
import numpy as np

# Try yfinance, but don't rely on it
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

LIVE_CONFIG = {
    "market_open": time(9, 15),       # 9:15 AM IST
    "market_close": time(15, 30),     # 3:30 PM IST
    "pre_market_open": time(9, 0),    # 9:00 AM IST (pre-market)
    "post_market_close": time(15, 40),# 3:40 PM IST (post-market)
    "refresh_interval": 5,            # seconds between updates
    "timezone": "Asia/Kolkata",
    "simulation_mode": False,         # NOW USING REAL-TIME DATA! ✅
    "simulation_volatility": 0.001,   # Price movement per tick (0.1%)
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class LiveTick:
    """Represents a single price tick"""
    ticker: str
    price: float
    change: float
    change_pct: float
    volume: int
    timestamp: datetime
    bid: float = 0.0
    ask: float = 0.0
    high: float = 0.0
    low: float = 0.0
    open: float = 0.0
    prev_close: float = 0.0
    is_market_open: bool = True
    
    def to_dict(self) -> Dict:
        return {
            "ticker": self.ticker,
            "price": round(self.price, 2),
            "change": round(self.change, 2),
            "change_pct": round(self.change_pct, 2),
            "volume": self.volume,
            "timestamp": self.timestamp.isoformat(),
            "bid": round(self.bid, 2),
            "ask": round(self.ask, 2),
            "high": round(self.high, 2),
            "low": round(self.low, 2),
            "open": round(self.open, 2),
            "prev_close": round(self.prev_close, 2),
            "is_market_open": self.is_market_open
        }


@dataclass
class MarketStatus:
    """Represents current market status"""
    is_open: bool
    session: str  # "pre_market", "regular", "post_market", "closed"
    next_event: str  # "opens" or "closes"
    next_event_time: datetime
    time_to_event: str  # Human readable (e.g., "2h 15m")
    
    def to_dict(self) -> Dict:
        return {
            "is_open": self.is_open,
            "session": self.session,
            "next_event": self.next_event,
            "next_event_time": self.next_event_time.isoformat(),
            "time_to_event": self.time_to_event
        }


# =============================================================================
# DIRECT YAHOO FINANCE API (Fallback when yfinance fails)
# =============================================================================

class DirectYahooAPI:
    """Direct Yahoo Finance API calls using requests"""
    
    BASE_URL = "https://query1.finance.yahoo.com"
    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    
    @classmethod
    def get_quote(cls, ticker: str) -> Optional[Dict]:
        """Get real-time quote for a ticker"""
        try:
            url = f"{cls.BASE_URL}/v7/finance/quote"
            params = {"symbols": ticker}
            
            response = requests.get(url, params=params, headers=cls.HEADERS, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                quotes = data.get("quoteResponse", {}).get("result", [])
                if quotes:
                    quote = quotes[0]
                    return {
                        "ticker": ticker,
                        "current_price": quote.get("regularMarketPrice", 0),
                        "prev_close": quote.get("regularMarketPreviousClose", 0),
                        "open": quote.get("regularMarketOpen", 0),
                        "high": quote.get("regularMarketDayHigh", 0),
                        "low": quote.get("regularMarketDayLow", 0),
                        "volume": quote.get("regularMarketVolume", 0),
                        "change": quote.get("regularMarketChange", 0),
                        "change_pct": quote.get("regularMarketChangePercent", 0),
                    }
            return None
        except Exception as e:
            logger.warning(f"Direct Yahoo API failed for {ticker}: {e}")
            return None
    
    @classmethod
    def get_chart_data(cls, ticker: str, period: str = "5d", interval: str = "1d") -> Optional[pd.DataFrame]:
        """Get historical chart data"""
        try:
            url = f"{cls.BASE_URL}/v8/finance/chart/{ticker}"
            params = {"range": period, "interval": interval}
            
            response = requests.get(url, params=params, headers=cls.HEADERS, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                chart = data.get("chart", {}).get("result", [])
                if chart:
                    result = chart[0]
                    timestamps = result.get("timestamp", [])
                    quotes = result.get("indicators", {}).get("quote", [{}])[0]
                    
                    if timestamps and quotes:
                        df = pd.DataFrame({
                            "Open": quotes.get("open", []),
                            "High": quotes.get("high", []),
                            "Low": quotes.get("low", []),
                            "Close": quotes.get("close", []),
                            "Volume": quotes.get("volume", [])
                        })
                        df.index = pd.to_datetime(timestamps, unit='s')
                        df.dropna(inplace=True)
                        return df
            return None
        except Exception as e:
            logger.warning(f"Direct Yahoo chart API failed for {ticker}: {e}")
            return None


# =============================================================================
# LIVE DATA ENGINE
# =============================================================================

class LiveDataEngine:
    """
    Main engine for live market data streaming.
    Uses multiple data sources for reliability.
    """
    
    def __init__(self, simulation_mode: bool = True):
        self.simulation_mode = simulation_mode
        self.timezone = pytz.timezone(LIVE_CONFIG["timezone"])
        self.cache: Dict[str, Dict] = {}  # Cache for stock data
        self.cache_ttl = 30  # Cache TTL in seconds
        self._running = False
        
    # -------------------------------------------------------------------------
    # Market Status Methods
    # -------------------------------------------------------------------------
    
    def get_current_time(self) -> datetime:
        """Get current time in Indian timezone"""
        return datetime.now(self.timezone)
    
    def is_market_open(self) -> bool:
        """Check if Indian stock market is currently open"""
        now = self.get_current_time()
        
        # Check if it's a weekday (Monday = 0, Sunday = 6)
        if now.weekday() >= 5:  # Saturday or Sunday
            return False
        
        current_time = now.time()
        return LIVE_CONFIG["market_open"] <= current_time <= LIVE_CONFIG["market_close"]
    
    def is_pre_market(self) -> bool:
        """Check if we're in pre-market session"""
        now = self.get_current_time()
        if now.weekday() >= 5:
            return False
        current_time = now.time()
        return LIVE_CONFIG["pre_market_open"] <= current_time < LIVE_CONFIG["market_open"]
    
    def is_post_market(self) -> bool:
        """Check if we're in post-market session"""
        now = self.get_current_time()
        if now.weekday() >= 5:
            return False
        current_time = now.time()
        return LIVE_CONFIG["market_close"] < current_time <= LIVE_CONFIG["post_market_close"]
    
    def get_market_status(self) -> MarketStatus:
        """Get detailed market status with next event info"""
        now = self.get_current_time()
        is_open = self.is_market_open()
        
        # Determine session
        if self.is_pre_market():
            session = "pre_market"
        elif is_open:
            session = "regular"
        elif self.is_post_market():
            session = "post_market"
        else:
            session = "closed"
        
        # Calculate next event
        market_open_today = now.replace(
            hour=LIVE_CONFIG["market_open"].hour,
            minute=LIVE_CONFIG["market_open"].minute,
            second=0, microsecond=0
        )
        market_close_today = now.replace(
            hour=LIVE_CONFIG["market_close"].hour,
            minute=LIVE_CONFIG["market_close"].minute,
            second=0, microsecond=0
        )
        
        if is_open:
            next_event = "closes"
            next_event_time = market_close_today
        elif now.time() < LIVE_CONFIG["market_open"]:
            next_event = "opens"
            next_event_time = market_open_today
        else:
            # Market closed for today, calculate next trading day
            next_event = "opens"
            days_to_add = 1
            if now.weekday() == 4:  # Friday
                days_to_add = 3
            elif now.weekday() == 5:  # Saturday
                days_to_add = 2
            next_event_time = (now + timedelta(days=days_to_add)).replace(
                hour=LIVE_CONFIG["market_open"].hour,
                minute=LIVE_CONFIG["market_open"].minute,
                second=0, microsecond=0
            )
        
        # Calculate time to event
        time_diff = next_event_time - now
        hours, remainder = divmod(int(time_diff.total_seconds()), 3600)
        minutes, _ = divmod(remainder, 60)
        
        if hours > 24:
            days = hours // 24
            hours = hours % 24
            time_to_event = f"{days}d {hours}h {minutes}m"
        elif hours > 0:
            time_to_event = f"{hours}h {minutes}m"
        else:
            time_to_event = f"{minutes}m"
        
        return MarketStatus(
            is_open=is_open,
            session=session,
            next_event=next_event,
            next_event_time=next_event_time,
            time_to_event=time_to_event
        )
    
    # -------------------------------------------------------------------------
    # Price Data Methods
    # -------------------------------------------------------------------------
    
    def _get_cached_data(self, ticker: str) -> Optional[Dict]:
        """Get cached stock data if still valid"""
        if ticker in self.cache:
            cached = self.cache[ticker]
            if datetime.now().timestamp() - cached["timestamp"] < self.cache_ttl:
                return cached["data"]
        return None
    
    def _set_cached_data(self, ticker: str, data: Dict):
        """Cache stock data"""
        self.cache[ticker] = {
            "data": data,
            "timestamp": datetime.now().timestamp()
        }
    
    def _normalize_ticker(self, ticker: str) -> str:
        """Normalize ticker for Indian markets"""
        ticker = ticker.upper().strip()
        if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            ticker = f"{ticker}.NS"
        return ticker
    
    def _fetch_base_data(self, ticker: str) -> Optional[Dict]:
        """Fetch base stock data using multiple sources"""
        original_ticker = ticker
        ticker = self._normalize_ticker(ticker)
        
        logger.info(f"Fetching data for {ticker}...")
        
        # Method 1: Try Direct Yahoo API first (most reliable)
        data = self._fetch_from_direct_api(ticker)
        if data:
            logger.info(f"Got data for {ticker} from Direct API: ₹{data['current_price']:.2f}")
            return data
        
        # Method 2: Try BSE if NSE fails
        if ticker.endswith('.NS'):
            bse_ticker = ticker.replace('.NS', '.BO')
            data = self._fetch_from_direct_api(bse_ticker)
            if data:
                logger.info(f"Got data for {bse_ticker} from Direct API: ₹{data['current_price']:.2f}")
                return data
        
        # Method 3: Try yfinance if available
        if YFINANCE_AVAILABLE:
            data = self._fetch_from_yfinance(ticker)
            if data:
                return data
        
        logger.error(f"All methods failed for {original_ticker}")
        return None
    
    def _fetch_from_direct_api(self, ticker: str) -> Optional[Dict]:
        """Fetch using direct Yahoo API"""
        quote = DirectYahooAPI.get_quote(ticker)
        
        if quote and quote.get("current_price", 0) > 0:
            current_price = quote["current_price"]
            
            # Get ATR from historical data
            hist = DirectYahooAPI.get_chart_data(ticker, period="5d", interval="1d")
            if hist is not None and len(hist) >= 2:
                atr = (hist['High'] - hist['Low']).mean()
            else:
                atr = current_price * 0.02
            
            return {
                "ticker": ticker,
                "current_price": float(current_price),
                "prev_close": float(quote.get("prev_close", current_price)),
                "open": float(quote.get("open", current_price)),
                "high": float(quote.get("high", current_price)),
                "low": float(quote.get("low", current_price)),
                "volume": int(quote.get("volume", 0)),
                "atr": float(atr),
                "bid": float(current_price) * 0.9995,
                "ask": float(current_price) * 1.0005,
            }
        return None
    
    def _fetch_from_yfinance(self, ticker: str) -> Optional[Dict]:
        """Fetch using yfinance library"""
        try:
            stock = yf.Ticker(ticker)
            
            # Try to get history first (more reliable)
            hist = stock.history(period="5d")
            
            if hist is not None and len(hist) > 0:
                current_price = float(hist['Close'].iloc[-1])
                
                if current_price > 0:
                    atr = (hist['High'] - hist['Low']).mean() if len(hist) >= 2 else current_price * 0.02
                    
                    return {
                        "ticker": ticker,
                        "current_price": current_price,
                        "prev_close": float(hist['Close'].iloc[-2]) if len(hist) > 1 else current_price,
                        "open": float(hist['Open'].iloc[-1]),
                        "high": float(hist['High'].iloc[-1]),
                        "low": float(hist['Low'].iloc[-1]),
                        "volume": int(hist['Volume'].iloc[-1]),
                        "atr": float(atr),
                        "bid": current_price * 0.9995,
                        "ask": current_price * 1.0005,
                    }
            
            return None
            
        except Exception as e:
            logger.warning(f"yfinance failed for {ticker}: {e}")
            return None
    
    def get_live_price(self, ticker: str) -> Optional[LiveTick]:
        """
        Get current live price for a ticker.
        In simulation mode, adds realistic fluctuation based on ATR.
        """
        # Check cache first
        ticker = self._normalize_ticker(ticker)
        cached_data = self._get_cached_data(ticker)
        
        if cached_data is None:
            cached_data = self._fetch_base_data(ticker)
            if cached_data:
                self._set_cached_data(ticker, cached_data)
        
        if cached_data is None:
            return None
        
        base_price = cached_data["current_price"]
        is_open = self.is_market_open()
        
        if self.simulation_mode and is_open:
            # Simulate realistic price movement based on ATR
            atr = cached_data.get("atr", base_price * 0.02)
            max_tick_move = atr * 0.01  # Max 1% of ATR per tick
            
            # Random walk with slight mean reversion
            movement = random.gauss(0, max_tick_move * 0.5)
            simulated_price = base_price + movement
            
            # Ensure price stays within day's range (with buffer)
            day_high = cached_data.get("high", base_price * 1.05)
            day_low = cached_data.get("low", base_price * 0.95)
            simulated_price = max(day_low * 0.995, min(day_high * 1.005, simulated_price))
            
            current_price = simulated_price
            
            # Update simulated high/low
            if current_price > day_high:
                cached_data["high"] = current_price
            if current_price < day_low:
                cached_data["low"] = current_price
            
            # Update cached current price for next tick
            cached_data["current_price"] = current_price
        else:
            current_price = base_price
        
        prev_close = cached_data.get("prev_close", current_price)
        change = current_price - prev_close
        change_pct = (change / prev_close) * 100 if prev_close > 0 else 0
        
        return LiveTick(
            ticker=cached_data["ticker"],
            price=current_price,
            change=change,
            change_pct=change_pct,
            volume=cached_data.get("volume", 0),
            timestamp=self.get_current_time(),
            bid=cached_data.get("bid", current_price * 0.999),
            ask=cached_data.get("ask", current_price * 1.001),
            high=cached_data.get("high", current_price),
            low=cached_data.get("low", current_price),
            open=cached_data.get("open", current_price),
            prev_close=prev_close,
            is_market_open=is_open
        )
    
    # -------------------------------------------------------------------------
    # Intraday Data Methods
    # -------------------------------------------------------------------------
    
    def calculate_intraday_indicators(self, ticker: str) -> Optional[Dict]:
        """Calculate intraday-specific indicators."""
        ticker = self._normalize_ticker(ticker)
        
        # Get intraday data
        hist = DirectYahooAPI.get_chart_data(ticker, period="1d", interval="5m")
        
        if hist is None or len(hist) < 10:
            # Try yfinance as fallback
            if YFINANCE_AVAILABLE:
                try:
                    stock = yf.Ticker(ticker)
                    hist = stock.history(period="1d", interval="5m")
                except:
                    pass
        
        if hist is None or len(hist) < 10:
            logger.warning(f"No intraday data for {ticker}")
            return None
        
        try:
            # VWAP
            typical_price = (hist['High'] + hist['Low'] + hist['Close']) / 3
            cumulative_tp_vol = (typical_price * hist['Volume']).cumsum()
            cumulative_vol = hist['Volume'].cumsum()
            vwap = cumulative_tp_vol / cumulative_vol
            current_vwap = vwap.iloc[-1] if not pd.isna(vwap.iloc[-1]) else hist['Close'].iloc[-1]
            
            # Intraday RSI (14 periods)
            delta = hist['Close'].diff()
            gain = delta.where(delta > 0, 0).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            current_rsi = rsi.iloc[-1] if not pd.isna(rsi.iloc[-1]) else 50
            
            # Volume analysis
            current_price = hist['Close'].iloc[-1]
            total_volume = hist['Volume'].sum()
            
            # Up/Down volume
            up_mask = hist['Close'] > hist['Open']
            up_volume = hist.loc[up_mask, 'Volume'].sum()
            down_volume = hist.loc[~up_mask, 'Volume'].sum()
            
            # VWAP spread
            vwap_spread = ((current_price - current_vwap) / current_vwap) * 100 if current_vwap > 0 else 0
            
            # Momentum
            momentum_30m = 0
            if len(hist) >= 6:  # 6 x 5min = 30 min
                momentum_30m = ((hist['Close'].iloc[-1] - hist['Close'].iloc[-6]) / hist['Close'].iloc[-6]) * 100
            
            return {
                "ticker": ticker,
                "vwap": round(float(current_vwap), 2),
                "vwap_spread_pct": round(float(vwap_spread), 2),
                "intraday_rsi": round(float(current_rsi), 1),
                "total_volume": int(total_volume),
                "up_volume": int(up_volume),
                "down_volume": int(down_volume),
                "volume_ratio": round(float(up_volume / down_volume), 2) if down_volume > 0 else 999,
                "momentum_30m": round(float(momentum_30m), 2),
                "intraday_high": round(float(hist['High'].max()), 2),
                "intraday_low": round(float(hist['Low'].min()), 2),
                "current_price": round(float(current_price), 2),
                "price_vs_vwap": "above" if current_price > current_vwap else "below",
                "timestamp": self.get_current_time().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error calculating indicators for {ticker}: {e}")
            return None
    
    # -------------------------------------------------------------------------
    # WebSocket Streaming Methods
    # -------------------------------------------------------------------------
    
    async def start_streaming(self, ticker: str, callback: Callable[[LiveTick], None]):
        """Start streaming live prices for a ticker."""
        self._running = True
        interval = LIVE_CONFIG["refresh_interval"]
        
        logger.info(f"Starting live stream for {ticker} (interval: {interval}s)")
        
        while self._running:
            try:
                tick = self.get_live_price(ticker)
                if tick:
                    await callback(tick)
            except Exception as e:
                logger.error(f"Streaming error for {ticker}: {e}")
            
            await asyncio.sleep(interval)
    
    def stop_streaming(self):
        """Stop all streaming"""
        self._running = False
    
    def clear_cache(self, ticker: Optional[str] = None):
        """Clear cached data"""
        if ticker:
            self.cache.pop(ticker, None)
        else:
            self.cache.clear()


# =============================================================================
# SINGLETON INSTANCE (Reinitialize to pick up config changes)
# =============================================================================

live_data_engine = LiveDataEngine(simulation_mode=LIVE_CONFIG["simulation_mode"])



# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def is_market_open() -> bool:
    """Quick check if market is open"""
    return live_data_engine.is_market_open()

def get_market_status() -> Dict:
    """Get market status as dictionary"""
    return live_data_engine.get_market_status().to_dict()

def get_live_price(ticker: str) -> Optional[Dict]:
    """Get live price as dictionary"""
    tick = live_data_engine.get_live_price(ticker)
    return tick.to_dict() if tick else None

def get_intraday_indicators(ticker: str) -> Optional[Dict]:
    """Get intraday indicators"""
    return live_data_engine.calculate_intraday_indicators(ticker)
