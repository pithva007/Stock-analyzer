"""
Intraday Trading Signal Engine
Generates real-time trading signals optimized for intraday trading sessions.
Includes scalping signals, momentum breakouts, and volume spike detection.
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class IntradaySignal:
    """Represents an intraday trading signal"""
    ticker: str
    signal: str  # "BUY", "SELL", "HOLD"
    strength: str  # "strong", "moderate", "weak"
    confidence: float  # 0-100
    timeframe: str  # "scalp" (1-5m), "swing" (15-60m), "positional" (daily)
    entry_price: float
    target_price: float
    stop_loss: float
    risk_reward: float
    reasons: List[str]
    timestamp: datetime
    expires_at: Optional[datetime] = None
    
    def to_dict(self) -> Dict:
        return {
            "ticker": self.ticker,
            "signal": self.signal,
            "strength": self.strength,
            "confidence": round(self.confidence, 1),
            "timeframe": self.timeframe,
            "entry_price": round(self.entry_price, 2),
            "target_price": round(self.target_price, 2),
            "stop_loss": round(self.stop_loss, 2),
            "risk_reward": round(self.risk_reward, 2),
            "reasons": self.reasons,
            "timestamp": self.timestamp.isoformat(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None
        }


@dataclass
class VolumeAlert:
    """Volume spike or unusual activity alert"""
    ticker: str
    alert_type: str  # "spike", "drought", "accumulation", "distribution"
    volume_ratio: float
    price_impact: float
    message: str
    timestamp: datetime
    
    def to_dict(self) -> Dict:
        return {
            "ticker": self.ticker,
            "alert_type": self.alert_type,
            "volume_ratio": round(self.volume_ratio, 2),
            "price_impact": round(self.price_impact, 2),
            "message": self.message,
            "timestamp": self.timestamp.isoformat()
        }


@dataclass
class SupportResistance:
    """Support and resistance levels"""
    ticker: str
    support_levels: List[float]
    resistance_levels: List[float]
    current_price: float
    nearest_support: float
    nearest_resistance: float
    price_position: str  # "near_support", "near_resistance", "mid_range"
    
    def to_dict(self) -> Dict:
        return {
            "ticker": self.ticker,
            "support_levels": [round(s, 2) for s in self.support_levels],
            "resistance_levels": [round(r, 2) for r in self.resistance_levels],
            "current_price": round(self.current_price, 2),
            "nearest_support": round(self.nearest_support, 2),
            "nearest_resistance": round(self.nearest_resistance, 2),
            "price_position": self.price_position
        }


# =============================================================================
# INTRADAY SIGNAL ENGINE
# =============================================================================

class IntradaySignalEngine:
    """
    Generate intraday trading signals based on real-time price action,
    volume analysis, and technical indicators.
    """
    
    def __init__(self, df: pd.DataFrame, ticker: str):
        """
        Args:
            df: DataFrame with intraday OHLCV data
            ticker: Stock ticker symbol
        """
        self.df = df.copy()
        self.ticker = ticker
        self._calculate_indicators()
    
    def _calculate_indicators(self):
        """Calculate all intraday indicators"""
        if len(self.df) < 10:
            return
        
        # VWAP
        typical_price = (self.df['High'] + self.df['Low'] + self.df['Close']) / 3
        self.df['VWAP'] = (typical_price * self.df['Volume']).cumsum() / self.df['Volume'].cumsum()
        
        # EMA (8 and 21 periods for intraday)
        self.df['EMA_8'] = self.df['Close'].ewm(span=8, adjust=False).mean()
        self.df['EMA_21'] = self.df['Close'].ewm(span=21, adjust=False).mean()
        
        # RSI (14 periods)
        delta = self.df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        self.df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD (fast intraday settings)
        ema_8 = self.df['Close'].ewm(span=8, adjust=False).mean()
        ema_17 = self.df['Close'].ewm(span=17, adjust=False).mean()
        self.df['MACD'] = ema_8 - ema_17
        self.df['MACD_Signal'] = self.df['MACD'].ewm(span=9, adjust=False).mean()
        
        # ATR
        high_low = self.df['High'] - self.df['Low']
        high_close = np.abs(self.df['High'] - self.df['Close'].shift())
        low_close = np.abs(self.df['Low'] - self.df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        self.df['ATR'] = true_range.rolling(14).mean()
        
        # Volume SMA
        self.df['Volume_SMA'] = self.df['Volume'].rolling(20).mean()
        self.df['Volume_Ratio'] = self.df['Volume'] / self.df['Volume_SMA']
        
        # Momentum
        self.df['Momentum_5'] = self.df['Close'].pct_change(5) * 100
        self.df['Momentum_15'] = self.df['Close'].pct_change(15) * 100
        
        # Bollinger Bands (20 period, 2 std)
        self.df['BB_Mid'] = self.df['Close'].rolling(20).mean()
        self.df['BB_Std'] = self.df['Close'].rolling(20).std()
        self.df['BB_Upper'] = self.df['BB_Mid'] + (2 * self.df['BB_Std'])
        self.df['BB_Lower'] = self.df['BB_Mid'] - (2 * self.df['BB_Std'])
    
    # -------------------------------------------------------------------------
    # Signal Generation Methods
    # -------------------------------------------------------------------------
    
    def generate_scalping_signal(self) -> Optional[IntradaySignal]:
        """
        Generate scalping signal for 1-5 minute trades.
        Focuses on quick momentum plays and mean reversion.
        """
        if len(self.df) < 20:
            return None
        
        try:
            current = self.df.iloc[-1]
            prev = self.df.iloc[-2]
            
            curr_price = current['Close']
            vwap = current.get('VWAP', curr_price)
            rsi = current.get('RSI', 50)
            ema_8 = current.get('EMA_8', curr_price)
            ema_21 = current.get('EMA_21', curr_price)
            macd = current.get('MACD', 0)
            macd_signal = current.get('MACD_Signal', 0)
            vol_ratio = current.get('Volume_Ratio', 1)
            atr = current.get('ATR', curr_price * 0.01)
            
            score = 0
            reasons = []
            
            # VWAP Analysis
            vwap_diff_pct = ((curr_price - vwap) / vwap) * 100
            if curr_price > vwap and vwap_diff_pct < 0.5:
                score += 15
                reasons.append("Price breaking above VWAP")
            elif curr_price < vwap and vwap_diff_pct > -0.5:
                score -= 15
                reasons.append("Price breaking below VWAP")
            
            # EMA Crossover
            if ema_8 > ema_21 and prev.get('EMA_8', 0) <= prev.get('EMA_21', 0):
                score += 20
                reasons.append("Bullish EMA crossover (8/21)")
            elif ema_8 < ema_21 and prev.get('EMA_8', 0) >= prev.get('EMA_21', 0):
                score -= 20
                reasons.append("Bearish EMA crossover (8/21)")
            
            # RSI Analysis
            if rsi < 30:
                score += 15
                reasons.append(f"RSI oversold ({rsi:.0f})")
            elif rsi > 70:
                score -= 15
                reasons.append(f"RSI overbought ({rsi:.0f})")
            
            # MACD Momentum
            if macd > macd_signal and prev.get('MACD', 0) <= prev.get('MACD_Signal', 0):
                score += 15
                reasons.append("MACD bullish crossover")
            elif macd < macd_signal and prev.get('MACD', 0) >= prev.get('MACD_Signal', 0):
                score -= 15
                reasons.append("MACD bearish crossover")
            
            # Volume Confirmation
            if vol_ratio > 1.5:
                if score > 0:
                    score += 10
                    reasons.append(f"High volume confirmation ({vol_ratio:.1f}x)")
                elif score < 0:
                    score -= 10
                    reasons.append(f"High volume selling ({vol_ratio:.1f}x)")
            
            # Determine signal
            if score >= 30:
                signal = "BUY"
                target = curr_price + (atr * 0.5)  # 0.5 ATR target for scalp
                stop_loss = curr_price - (atr * 0.3)  # 0.3 ATR stop
            elif score <= -30:
                signal = "SELL"
                target = curr_price - (atr * 0.5)
                stop_loss = curr_price + (atr * 0.3)
            else:
                signal = "HOLD"
                target = curr_price
                stop_loss = curr_price - (atr * 0.3)
            
            confidence = min(95, max(30, 50 + abs(score)))
            strength = "strong" if abs(score) >= 50 else "moderate" if abs(score) >= 30 else "weak"
            risk_reward = abs(target - curr_price) / abs(curr_price - stop_loss) if abs(curr_price - stop_loss) > 0 else 0
            
            return IntradaySignal(
                ticker=self.ticker,
                signal=signal,
                strength=strength,
                confidence=confidence,
                timeframe="scalp",
                entry_price=curr_price,
                target_price=target,
                stop_loss=stop_loss,
                risk_reward=risk_reward,
                reasons=reasons if reasons else ["No clear signal"],
                timestamp=datetime.now()
            )
            
        except Exception as e:
            logger.error(f"Error generating scalping signal: {e}")
            return None
    
    def generate_swing_signal(self) -> Optional[IntradaySignal]:
        """
        Generate intraday swing signal for 15-60 minute trades.
        Focuses on trend following and breakouts.
        """
        if len(self.df) < 50:
            return None
        
        try:
            current = self.df.iloc[-1]
            
            curr_price = current['Close']
            vwap = current.get('VWAP', curr_price)
            rsi = current.get('RSI', 50)
            ema_8 = current.get('EMA_8', curr_price)
            ema_21 = current.get('EMA_21', curr_price)
            bb_upper = current.get('BB_Upper', curr_price * 1.02)
            bb_lower = current.get('BB_Lower', curr_price * 0.98)
            bb_mid = current.get('BB_Mid', curr_price)
            momentum_15 = current.get('Momentum_15', 0)
            atr = current.get('ATR', curr_price * 0.015)
            vol_ratio = current.get('Volume_Ratio', 1)
            
            score = 0
            reasons = []
            
            # Trend Analysis
            if ema_8 > ema_21:
                score += 15
                reasons.append("Short-term bullish trend (EMA 8 > 21)")
            else:
                score -= 15
                reasons.append("Short-term bearish trend (EMA 8 < 21)")
            
            # VWAP Position
            if curr_price > vwap:
                score += 10
                reasons.append("Trading above VWAP")
            else:
                score -= 10
                reasons.append("Trading below VWAP")
            
            # Bollinger Band Analysis
            if curr_price <= bb_lower:
                score += 15
                reasons.append("Price at lower Bollinger Band (potential bounce)")
            elif curr_price >= bb_upper:
                score -= 15
                reasons.append("Price at upper Bollinger Band (potential pullback)")
            
            # Momentum Analysis
            if momentum_15 > 1:
                score += 10
                reasons.append(f"Strong positive momentum (+{momentum_15:.1f}%)")
            elif momentum_15 < -1:
                score -= 10
                reasons.append(f"Strong negative momentum ({momentum_15:.1f}%)")
            
            # RSI Divergence Check
            if rsi < 40 and momentum_15 > 0:
                score += 10
                reasons.append("Bullish RSI divergence detected")
            elif rsi > 60 and momentum_15 < 0:
                score -= 10
                reasons.append("Bearish RSI divergence detected")
            
            # Volume Trend
            if vol_ratio > 1.3:
                if score > 0:
                    score += 10
                    reasons.append("Above average volume (bullish)")
                else:
                    score -= 10
                    reasons.append("Above average volume (bearish)")
            
            # Determine signal
            if score >= 25:
                signal = "BUY"
                target = curr_price + (atr * 1.5)  # 1.5 ATR target for swing
                stop_loss = curr_price - (atr * 0.75)
            elif score <= -25:
                signal = "SELL"
                target = curr_price - (atr * 1.5)
                stop_loss = curr_price + (atr * 0.75)
            else:
                signal = "HOLD"
                target = curr_price
                stop_loss = curr_price - (atr * 0.5)
            
            confidence = min(95, max(30, 50 + abs(score)))
            strength = "strong" if abs(score) >= 40 else "moderate" if abs(score) >= 25 else "weak"
            risk_reward = abs(target - curr_price) / abs(curr_price - stop_loss) if abs(curr_price - stop_loss) > 0 else 0
            
            return IntradaySignal(
                ticker=self.ticker,
                signal=signal,
                strength=strength,
                confidence=confidence,
                timeframe="swing",
                entry_price=curr_price,
                target_price=target,
                stop_loss=stop_loss,
                risk_reward=risk_reward,
                reasons=reasons if reasons else ["No clear signal"],
                timestamp=datetime.now()
            )
            
        except Exception as e:
            logger.error(f"Error generating swing signal: {e}")
            return None
    
    # -------------------------------------------------------------------------
    # Alert Detection Methods
    # -------------------------------------------------------------------------
    
    def detect_volume_spike(self) -> Optional[VolumeAlert]:
        """Detect unusual volume activity"""
        if len(self.df) < 20:
            return None
        
        try:
            current = self.df.iloc[-1]
            vol_ratio = current.get('Volume_Ratio', 1)
            price_change = self.df['Close'].pct_change().iloc[-1] * 100
            
            if vol_ratio > 2.5:
                alert_type = "spike"
                message = f"🚨 Volume spike detected! {vol_ratio:.1f}x average volume"
            elif vol_ratio < 0.3:
                alert_type = "drought"
                message = f"📉 Low volume alert. Only {vol_ratio:.1f}x average"
            elif vol_ratio > 1.5 and price_change > 0.5:
                alert_type = "accumulation"
                message = f"📈 Possible accumulation: High volume ({vol_ratio:.1f}x) with price up +{price_change:.2f}%"
            elif vol_ratio > 1.5 and price_change < -0.5:
                alert_type = "distribution"
                message = f"📉 Possible distribution: High volume ({vol_ratio:.1f}x) with price down {price_change:.2f}%"
            else:
                return None
            
            return VolumeAlert(
                ticker=self.ticker,
                alert_type=alert_type,
                volume_ratio=vol_ratio,
                price_impact=price_change,
                message=message,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            logger.error(f"Error detecting volume spike: {e}")
            return None
    
    def calculate_support_resistance(self) -> Optional[SupportResistance]:
        """Calculate intraday support and resistance levels"""
        if len(self.df) < 20:
            return None
        
        try:
            curr_price = self.df['Close'].iloc[-1]
            
            # Get recent highs and lows
            recent_highs = self.df['High'].rolling(5).max().dropna().unique()
            recent_lows = self.df['Low'].rolling(5).min().dropna().unique()
            
            # Filter to levels near current price (within 5%)
            resistance_levels = sorted([h for h in recent_highs if h > curr_price and h < curr_price * 1.05])[:3]
            support_levels = sorted([l for l in recent_lows if l < curr_price and l > curr_price * 0.95], reverse=True)[:3]
            
            # Add VWAP as support/resistance
            vwap = self.df['VWAP'].iloc[-1] if 'VWAP' in self.df.columns else curr_price
            if vwap > curr_price and vwap not in resistance_levels:
                resistance_levels.insert(0, vwap)
            elif vwap < curr_price and vwap not in support_levels:
                support_levels.insert(0, vwap)
            
            # Calculate nearest levels
            nearest_support = support_levels[0] if support_levels else curr_price * 0.98
            nearest_resistance = resistance_levels[0] if resistance_levels else curr_price * 1.02
            
            # Determine price position
            support_dist = (curr_price - nearest_support) / curr_price
            resistance_dist = (nearest_resistance - curr_price) / curr_price
            
            if support_dist < 0.01:
                price_position = "near_support"
            elif resistance_dist < 0.01:
                price_position = "near_resistance"
            else:
                price_position = "mid_range"
            
            return SupportResistance(
                ticker=self.ticker,
                support_levels=support_levels,
                resistance_levels=resistance_levels,
                current_price=curr_price,
                nearest_support=nearest_support,
                nearest_resistance=nearest_resistance,
                price_position=price_position
            )
            
        except Exception as e:
            logger.error(f"Error calculating support/resistance: {e}")
            return None
    
    # -------------------------------------------------------------------------
    # Main Signal Generation Method
    # -------------------------------------------------------------------------
    
    def generate_all_signals(self) -> Dict:
        """Generate all intraday signals and alerts"""
        scalp = self.generate_scalping_signal()
        swing = self.generate_swing_signal()
        volume_alert = self.detect_volume_spike()
        sr_levels = self.calculate_support_resistance()
        
        # Determine overall recommendation
        signals = []
        if scalp and scalp.signal != "HOLD":
            signals.append((scalp.signal, scalp.confidence, "scalp"))
        if swing and swing.signal != "HOLD":
            signals.append((swing.signal, swing.confidence, "swing"))
        
        if signals:
            # Weight by confidence
            buy_weight = sum(conf for sig, conf, _ in signals if sig == "BUY")
            sell_weight = sum(conf for sig, conf, _ in signals if sig == "SELL")
            
            if buy_weight > sell_weight:
                overall = "BUY"
                overall_confidence = buy_weight / len([s for s in signals if s[0] == "BUY"])
            elif sell_weight > buy_weight:
                overall = "SELL"
                overall_confidence = sell_weight / len([s for s in signals if s[0] == "SELL"])
            else:
                overall = "HOLD"
                overall_confidence = 50
        else:
            overall = "HOLD"
            overall_confidence = 50
        
        return {
            "ticker": self.ticker,
            "overall_signal": overall,
            "overall_confidence": round(overall_confidence, 1),
            "scalping_signal": scalp.to_dict() if scalp else None,
            "swing_signal": swing.to_dict() if swing else None,
            "volume_alert": volume_alert.to_dict() if volume_alert else None,
            "support_resistance": sr_levels.to_dict() if sr_levels else None,
            "timestamp": datetime.now().isoformat()
        }


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_intraday_signals(ticker: str, df: pd.DataFrame) -> Dict:
    """
    Convenience function to get all intraday signals for a ticker.
    
    Args:
        ticker: Stock ticker symbol
        df: DataFrame with intraday OHLCV data
    
    Returns:
        Dictionary with all signals and alerts
    """
    engine = IntradaySignalEngine(df, ticker)
    return engine.generate_all_signals()
