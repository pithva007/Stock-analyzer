"""
Indian Market Indices Analyzer
Fetches and analyzes real-time data for NSE/BSE indices using yfinance
"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import logging
from functools import lru_cache
import pytz

logger = logging.getLogger(__name__)

# Indian timezone
IST = pytz.timezone('Asia/Kolkata')

# Complete Indian Indices Universe
INDIAN_INDICES = {
    # Broad Market Indices
    "NIFTY_50": {
        "symbol": "^NSEI",
        "name": "NIFTY 50",
        "category": "broad_market",
        "description": "NSE benchmark index of top 50 companies"
    },
    "SENSEX": {
        "symbol": "^BSESN",
        "name": "SENSEX",
        "category": "broad_market",
        "description": "BSE benchmark index of top 30 companies"
    },
    "NIFTY_100": {
        "symbol": "^CNX100",
        "name": "NIFTY 100",
        "category": "broad_market",
        "description": "Top 100 companies from NIFTY 50 and NIFTY Next 50"
    },
    "NIFTY_200": {
        "symbol": "NIFTY200.NS",
        "name": "NIFTY 200",
        "category": "broad_market",
        "description": "Top 200 companies based on market cap"
    },
    "NIFTY_500": {
        "symbol": "NIFTY500.NS",
        "name": "NIFTY 500",
        "category": "broad_market",
        "description": "Broad market index covering 500 companies"
    },
    "BSE_100": {
        "symbol": "BSE-100.BO",
        "name": "BSE 100",
        "category": "broad_market",
        "description": "BSE top 100 companies index"
    },
    "BSE_200": {
        "symbol": "BSE-200.BO",
        "name": "BSE 200",
        "category": "broad_market",
        "description": "BSE top 200 companies index"
    },
    "BSE_500": {
        "symbol": "BSE-500.BO",
        "name": "BSE 500",
        "category": "broad_market",
        "description": "BSE top 500 companies index"
    },
    
    # Sectoral Indices
    "NIFTY_BANK": {
        "symbol": "^NSEBANK",
        "name": "NIFTY BANK",
        "category": "sectoral",
        "sector": "Banking",
        "description": "Index of banking sector stocks"
    },
    "NIFTY_IT": {
        "symbol": "^CNXIT",
        "name": "NIFTY IT",
        "category": "sectoral",
        "sector": "Information Technology",
        "description": "Index of IT sector stocks"
    },
    "NIFTY_PHARMA": {
        "symbol": "NIFTYPHARMA.NS",
        "name": "NIFTY PHARMA",
        "category": "sectoral",
        "sector": "Pharmaceuticals",
        "description": "Index of pharma sector stocks"
    },
    "NIFTY_AUTO": {
        "symbol": "NIFTYAUTO.NS",
        "name": "NIFTY AUTO",
        "category": "sectoral",
        "sector": "Automobile",
        "description": "Index of auto sector stocks"
    },
    "NIFTY_FMCG": {
        "symbol": "NIFTYFMCG.NS",
        "name": "NIFTY FMCG",
        "category": "sectoral",
        "sector": "FMCG",
        "description": "Index of FMCG sector stocks"
    },
    "NIFTY_METAL": {
        "symbol": "NIFTYMETAL.NS",
        "name": "NIFTY METAL",
        "category": "sectoral",
        "sector": "Metals",
        "description": "Index of metal sector stocks"
    },
    "NIFTY_REALTY": {
        "symbol": "NIFTYREALTY.NS",
        "name": "NIFTY REALTY",
        "category": "sectoral",
        "sector": "Realty",
        "description": "Index of real estate sector stocks"
    },
    "NIFTY_ENERGY": {
        "symbol": "NIFTYENERGY.NS",
        "name": "NIFTY ENERGY",
        "category": "sectoral",
        "sector": "Energy",
        "description": "Index of energy sector stocks"
    },
    "NIFTY_INFRA": {
        "symbol": "NIFTYINFRA.NS",
        "name": "NIFTY INFRA",
        "category": "sectoral",
        "sector": "Infrastructure",
        "description": "Index of infrastructure sector stocks"
    },
    "NIFTY_MEDIA": {
        "symbol": "NIFTYMEDIA.NS",
        "name": "NIFTY MEDIA",
        "category": "sectoral",
        "sector": "Media",
        "description": "Index of media sector stocks"
    },
    "NIFTY_PSU_BANK": {
        "symbol": "NIFTYPSUBANK.NS",
        "name": "NIFTY PSU BANK",
        "category": "sectoral",
        "sector": "PSU Banking",
        "description": "Index of public sector bank stocks"
    },
    "NIFTY_PRIVATE_BANK": {
        "symbol": "NIFTYPVTBANK.NS",
        "name": "NIFTY PRIVATE BANK",
        "category": "sectoral",
        "sector": "Private Banking",
        "description": "Index of private sector bank stocks"
    },
    "NIFTY_HEALTHCARE": {
        "symbol": "NIFTYHEALTHCARE.NS",
        "name": "NIFTY HEALTHCARE",
        "category": "sectoral",
        "sector": "Healthcare",
        "description": "Index of healthcare sector stocks"
    },
    "NIFTY_CONSUMPTION": {
        "symbol": "NIFTYCONSUMPTION.NS",
        "name": "NIFTY CONSUMPTION",
        "category": "sectoral",
        "sector": "Consumer Goods",
        "description": "Index of consumption sector stocks"
    },
    "NIFTY_COMMODITIES": {
        "symbol": "NIFTYCOMMODITIES.NS",
        "name": "NIFTY COMMODITIES",
        "category": "sectoral",
        "sector": "Commodities",
        "description": "Index of commodity sector stocks"
    },
    "NIFTY_MNC": {
        "symbol": "NIFTYMNC.NS",
        "name": "NIFTY MNC",
        "category": "sectoral",
        "sector": "Multinational Corporations",
        "description": "Index of MNC stocks listed in India"
    },
    "NIFTY_PSE": {
        "symbol": "NIFTYPSE.NS",
        "name": "NIFTY PSE",
        "category": "sectoral",
        "sector": "Public Sector Enterprises",
        "description": "Index of public sector enterprise stocks"
    },
    
    # Volatility & Strategy Indices
    "INDIA_VIX": {
        "symbol": "^INDIAVIX",
        "name": "INDIA VIX",
        "category": "volatility",
        "description": "Volatility index for NIFTY 50"
    },
    "NIFTY_MIDCAP_50": {
        "symbol": "NIFTYMIDCAP50.NS",
        "name": "NIFTY MIDCAP 50",
        "category": "market_cap",
        "description": "Index of top 50 midcap companies"
    },
    "NIFTY_MIDCAP_100": {
        "symbol": "NIFTYMIDCAP100.NS",
        "name": "NIFTY MIDCAP 100",
        "category": "market_cap",
        "description": "Index of top 100 midcap companies"
    },
    "NIFTY_SMALLCAP_50": {
        "symbol": "NIFTYSMALLCAP50.NS",
        "name": "NIFTY SMALLCAP 50",
        "category": "market_cap",
        "description": "Index of top 50 smallcap companies"
    },
    "NIFTY_SMALLCAP_100": {
        "symbol": "NIFTYSMALLCAP100.NS",
        "name": "NIFTY SMALLCAP 100",
        "category": "market_cap",
        "description": "Index of top 100 smallcap companies"
    },
    "NIFTY_NEXT_50": {
        "symbol": "^NSMIDCP50",
        "name": "NIFTY NEXT 50",
        "category": "market_cap",
        "description": "Index of next 50 companies after NIFTY 50"
    }
}


class IndianIndicesAnalyzer:
    """Analyzer for Indian market indices with real-time data from yfinance"""
    
    def __init__(self, cache_duration: int = 300):
        """
        Args:
            cache_duration: Cache duration in seconds (default 5 minutes)
        """
        self.cache_duration = cache_duration
        self._cache = {}
        self._cache_timestamps = {}
    
    def _is_cache_valid(self, key: str) -> bool:
        """Check if cache is still valid"""
        if key not in self._cache_timestamps:
            return False
        elapsed = (datetime.now() - self._cache_timestamps[key]).total_seconds()
        return elapsed < self.cache_duration
    
    def _format_indian_number(self, value: float, suffix: str = "") -> str:
        """Format number in Indian numbering system (Lakh, Crore)"""
        if pd.isna(value) or value == 0:
            return "N/A"
        
        abs_value = abs(value)
        sign = "-" if value < 0 else ""
        
        if abs_value >= 10000000:  # >= 1 Crore
            return f"{sign}₹{abs_value/10000000:.2f} Cr{suffix}"
        elif abs_value >= 100000:  # >= 1 Lakh
            return f"{sign}₹{abs_value/100000:.2f} L{suffix}"
        else:
            return f"{sign}₹{abs_value:,.2f}{suffix}"
    
    def _format_indian_price(self, value: float) -> str:
        """Format price in Indian rupee format with comma separation"""
        if pd.isna(value) or value == 0:
            return "N/A"
        
        # Indian numbering system: X,XX,XXX.XX
        value_str = f"{value:,.2f}"
        return f"₹{value_str}"
    
    def _determine_trend(self, change_pct: float, threshold: float = 0.1) -> str:
        """Determine trend direction based on % change"""
        if pd.isna(change_pct):
            return "FLAT"
        if change_pct > threshold:
            return "UP"
        elif change_pct < -threshold:
            return "DOWN"
        else:
            return "FLAT"
    
    def fetch_index_data(self, index_key: str) -> Optional[Dict]:
        """
        Fetch real-time data for a single index
        
        Args:
            index_key: Key from INDIAN_INDICES dict (e.g., 'NIFTY_50')
            
        Returns:
            Dict with index data or None if fetch fails
        """
        if index_key not in INDIAN_INDICES:
            logger.error(f"Unknown index key: {index_key}")
            return None
        
        # Check cache first
        cache_key = f"index_{index_key}"
        if self._is_cache_valid(cache_key):
            logger.info(f"Returning cached data for {index_key}")
            return self._cache[cache_key]
        
        index_info = INDIAN_INDICES[index_key]
        symbol = index_info["symbol"]
        
        try:
            ticker = yf.Ticker(symbol)
            
            # Fetch current data
            info = ticker.info
            hist = ticker.history(period="1y")
            
            if hist.empty:
                logger.warning(f"No historical data for {symbol}")
                return None
            
            current_price = hist['Close'].iloc[-1]
            previous_close = info.get('previousClose', hist['Close'].iloc[-2] if len(hist) > 1 else current_price)
            
            # Calculate metrics
            change = current_price - previous_close
            change_pct = (change / previous_close * 100) if previous_close != 0 else 0
            
            day_high = hist['High'].iloc[-1]
            day_low = hist['Low'].iloc[-1]
            week_52_high = hist['High'].max()
            week_52_low = hist['Low'].min()
            
            volume = hist['Volume'].iloc[-1] if 'Volume' in hist.columns else None
            
            # Get today's open
            today_open = hist['Open'].iloc[-1]
            
            # Determine trend
            trend = self._determine_trend(change_pct)
            
            # Build response
            result = {
                "index_key": index_key,
                "symbol": symbol,
                "name": index_info["name"],
                "category": index_info["category"],
                "sector": index_info.get("sector", None),
                "description": index_info["description"],
                "price": round(current_price, 2),
                "price_formatted": self._format_indian_price(current_price),
                "change": round(change, 2),
                "change_pct": round(change_pct, 2),
                "previous_close": round(previous_close, 2),
                "open": round(today_open, 2),
                "day_high": round(day_high, 2),
                "day_low": round(day_low, 2),
                "week_52_high": round(week_52_high, 2),
                "week_52_low": round(week_52_low, 2),
                "volume": int(volume) if volume and not pd.isna(volume) else None,
                "market_cap": info.get("marketCap", None),
                "market_cap_formatted": self._format_indian_number(info.get("marketCap", 0)) if info.get("marketCap") else None,
                "trend": trend,
                "timestamp": datetime.now(IST).isoformat(),
                "data_stale": False
            }
            
            # Cache the result
            self._cache[cache_key] = result
            self._cache_timestamps[cache_key] = datetime.now()
            
            logger.info(f"Successfully fetched data for {index_key}: {current_price}")
            return result
            
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {str(e)}")
            
            # Try to return stale cache if available
            if cache_key in self._cache:
                logger.warning(f"Returning stale cache for {index_key}")
                stale_data = self._cache[cache_key].copy()
                stale_data["data_stale"] = True
                return stale_data
            
            return None
    
    def fetch_all_indices(self) -> List[Dict]:
        """
        Fetch data for all Indian indices
        
        Returns:
            List of dicts with index data
        """
        results = []
        
        for index_key in INDIAN_INDICES.keys():
            data = self.fetch_index_data(index_key)
            if data:
                results.append(data)
        
        logger.info(f"Fetched data for {len(results)}/{len(INDIAN_INDICES)} indices")
        return results
    
    def get_sectoral_indices(self) -> Dict[str, List[Dict]]:
        """
        Get all sectoral indices grouped by sector
        
        Returns:
            Dict with sector as key and list of indices as value
        """
        sectoral = {}
        
        for index_key, index_info in INDIAN_INDICES.items():
            if index_info["category"] == "sectoral":
                sector = index_info.get("sector", "Other")
                data = self.fetch_index_data(index_key)
                
                if data:
                    if sector not in sectoral:
                        sectoral[sector] = []
                    sectoral[sector].append(data)
        
        return sectoral
    
    def compare_indices(self, index_keys: List[str]) -> List[Dict]:
        """
        Compare multiple indices side by side
        
        Args:
            index_keys: List of index keys to compare
            
        Returns:
            List of index data dicts
        """
        results = []
        
        for index_key in index_keys:
            if index_key in INDIAN_INDICES:
                data = self.fetch_index_data(index_key)
                if data:
                    results.append(data)
        
        return results
    
    def get_heatmap_data(self) -> List[Dict]:
        """
        Get sector performance data for heatmap visualization
        
        Returns:
            List of dicts with sector performance metrics
        """
        sectoral_indices = self.get_sectoral_indices()
        heatmap_data = []
        
        for sector, indices in sectoral_indices.items():
            if indices:
                # Use the first (main) index for each sector
                index_data = indices[0]
                
                heatmap_data.append({
                    "sector": sector,
                    "index_name": index_data["name"],
                    "index_key": index_data["index_key"],
                    "change_pct": index_data["change_pct"],
                    "price": index_data["price"],
                    "trend": index_data["trend"],
                    "color_intensity": min(abs(index_data["change_pct"]) * 10, 100)  # Scale for visualization
                })
        
        # Sort by performance
        heatmap_data.sort(key=lambda x: x["change_pct"], reverse=True)
        
        return heatmap_data
    
    def get_market_overview(self) -> Dict:
        """
        Get overall market overview with key indices
        
        Returns:
            Dict with market overview data
        """
        nifty = self.fetch_index_data("NIFTY_50")
        sensex = self.fetch_index_data("SENSEX")
        nifty_bank = self.fetch_index_data("NIFTY_BANK")
        india_vix = self.fetch_index_data("INDIA_VIX")
        
        # Calculate market breadth
        all_indices = self.fetch_all_indices()
        advancing = len([idx for idx in all_indices if idx["change_pct"] > 0])
        declining = len([idx for idx in all_indices if idx["change_pct"] < 0])
        unchanged = len([idx for idx in all_indices if idx["change_pct"] == 0])
        
        return {
            "nifty_50": nifty,
            "sensex": sensex,
            "nifty_bank": nifty_bank,
            "india_vix": india_vix,
            "market_breadth": {
                "advancing": advancing,
                "declining": declining,
                "unchanged": unchanged,
                "advance_decline_ratio": round(advancing / declining, 2) if declining > 0 else None
            },
            "timestamp": datetime.now(IST).isoformat()
        }
    
    def get_index_by_symbol(self, symbol: str) -> Optional[Dict]:
        """
        Get index data by yfinance symbol
        
        Args:
            symbol: yfinance symbol (e.g., '^NSEI')
            
        Returns:
            Index data dict or None
        """
        for index_key, index_info in INDIAN_INDICES.items():
            if index_info["symbol"] == symbol:
                return self.fetch_index_data(index_key)
        
        logger.warning(f"No index found for symbol: {symbol}")
        return None
