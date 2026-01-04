"""
Trading Signal System - Smart BUY/HOLD/SELL Recommendations
Combines RSI, MACD, Moving Averages with ML confidence scores
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TradingSignalEngine:
    """Generate trading signals with confidence levels and explanations."""
    
    def __init__(self, df: pd.DataFrame):
        """
        Args:
            df: DataFrame with OHLCV data and indicators (Close, RSI, MACD, MA columns)
        """
        self.df = df.copy()
        self.signal_factors = {}
        
    def calculate_rsi_signal(self) -> Tuple[str, float]:
        """
        RSI-based signal: overbought/oversold detection
        Returns: (signal, confidence)
        """
        if 'RSI' not in self.df.columns:
            return 'HOLD', 0.0
        
        rsi = self.df['RSI'].iloc[-1]
        confidence = 0.0
        signal = 'HOLD'
        
        if rsi < 30:  # Oversold
            signal = 'BUY'
            confidence = (30 - rsi) / 30  # Stronger when RSI < 15
        elif rsi > 70:  # Overbought
            signal = 'SELL'
            confidence = (rsi - 70) / 30  # Stronger when RSI > 85
        else:
            signal = 'HOLD'
            confidence = 0.3
        
        self.signal_factors['rsi'] = {
            'value': rsi,
            'signal': signal,
            'confidence': confidence,
            'explanation': f"RSI at {rsi:.1f} ({'oversold' if rsi < 30 else 'overbought' if rsi > 70 else 'neutral'})"
        }
        
        return signal, confidence
    
    def calculate_macd_signal(self) -> Tuple[str, float]:
        """
        MACD-based signal: Moving average crossover
        Returns: (signal, confidence)
        """
        if 'MACD' not in self.df.columns or 'MACD_Signal' not in self.df.columns:
            return 'HOLD', 0.0
        
        macd = self.df['MACD'].iloc[-1]
        macd_signal_line = self.df['MACD_Signal'].iloc[-1]
        prev_macd = self.df['MACD'].iloc[-2]
        prev_signal = self.df['MACD_Signal'].iloc[-2]
        
        # Check for crossover
        current_diff = macd - macd_signal_line
        prev_diff = prev_macd - prev_signal
        
        signal = 'HOLD'
        confidence = 0.3
        
        if prev_diff < 0 and current_diff > 0:  # Golden cross
            signal = 'BUY'
            confidence = min(0.4, abs(current_diff) / (abs(macd) + 1e-6))
        elif prev_diff > 0 and current_diff < 0:  # Death cross
            signal = 'SELL'
            confidence = min(0.4, abs(current_diff) / (abs(macd) + 1e-6))
        
        self.signal_factors['macd'] = {
            'value': macd,
            'signal': signal,
            'confidence': confidence,
            'explanation': f"MACD {'golden cross' if signal == 'BUY' else 'death cross' if signal == 'SELL' else 'neutral'}"
        }
        
        return signal, confidence
    
    def calculate_ma_signal(self) -> Tuple[str, float]:
        """
        Moving average trend signal: Golden cross (50/200)
        Returns: (signal, confidence)
        """
        if 'SMA_50' not in self.df.columns or 'SMA_200' not in self.df.columns:
            return 'HOLD', 0.0
        
        current_price = self.df['Close'].iloc[-1]
        sma_50 = self.df['SMA_50'].iloc[-1]
        sma_200 = self.df['SMA_200'].iloc[-1]
        
        signal = 'HOLD'
        confidence = 0.3
        
        # Price above all MAs = Strong uptrend
        if current_price > sma_50 > sma_200:
            signal = 'BUY'
            distance_pct = (current_price - sma_200) / sma_200
            confidence = min(0.35, distance_pct)
        # Price below all MAs = Strong downtrend
        elif current_price < sma_50 < sma_200:
            signal = 'SELL'
            distance_pct = (sma_200 - current_price) / sma_200
            confidence = min(0.35, distance_pct)
        
        self.signal_factors['moving_average'] = {
            'price': current_price,
            'sma_50': sma_50,
            'sma_200': sma_200,
            'signal': signal,
            'confidence': confidence,
            'explanation': f"Price in {'uptrend' if signal == 'BUY' else 'downtrend' if signal == 'SELL' else 'consolidation'}"
        }
        
        return signal, confidence
    
    def calculate_momentum_signal(self) -> Tuple[str, float]:
        """
        Momentum signal: Price velocity
        Returns: (signal, confidence)
        """
        returns = self.df['Close'].pct_change()
        momentum_5d = returns.tail(5).sum()
        momentum_20d = returns.tail(20).sum()
        
        signal = 'HOLD'
        confidence = 0.25
        
        if momentum_5d > 0.05 and momentum_20d > 0.03:  # Strong positive
            signal = 'BUY'
            confidence = min(0.3, momentum_5d * 2)
        elif momentum_5d < -0.05 and momentum_20d < -0.03:  # Strong negative
            signal = 'SELL'
            confidence = min(0.3, abs(momentum_5d) * 2)
        
        self.signal_factors['momentum'] = {
            'momentum_5d': momentum_5d,
            'momentum_20d': momentum_20d,
            'signal': signal,
            'confidence': confidence,
            'explanation': f"Momentum {'positive' if momentum_5d > 0 else 'negative'}"
        }
        
        return signal, confidence
    
    def calculate_volatility_adjusted_confidence(self) -> float:
        """
        Adjust confidence based on volatility
        High volatility = lower confidence; Low volatility = higher confidence
        """
        if 'ATR' not in self.df.columns:
            return 1.0
        
        atr = self.df['ATR'].iloc[-1]
        close = self.df['Close'].iloc[-1]
        volatility_pct = atr / close
        
        if volatility_pct < 0.02:  # Very low volatility
            return 1.15
        elif volatility_pct > 0.05:  # High volatility
            return 0.75
        else:  # Normal
            return 1.0
    
    def generate_signal(self, ml_confidence: float = 0.5) -> Dict:
        """
        Generate composite trading signal from all factors
        
        Args:
            ml_confidence: ML model confidence (0-1)
        
        Returns:
            {
                'signal': 'BUY' | 'HOLD' | 'SELL',
                'confidence': 0-100,
                'explanation': str,
                'factors': dict,
                'score_breakdown': dict
            }
        """
        # Get signals from each factor
        rsi_signal, rsi_conf = self.calculate_rsi_signal()
        macd_signal, macd_conf = self.calculate_macd_signal()
        ma_signal, ma_conf = self.calculate_ma_signal()
        momentum_signal, momentum_conf = self.calculate_momentum_signal()
        
        # Weight the signals
        signal_weights = {
            'BUY': 0,
            'HOLD': 0,
            'SELL': 0
        }
        
        weights = [0.25, 0.25, 0.3, 0.2]  # RSI, MACD, MA, Momentum
        confidences = [rsi_conf, macd_conf, ma_conf, momentum_conf]
        signals = [rsi_signal, macd_signal, ma_signal, momentum_signal]
        
        for signal, confidence, weight in zip(signals, confidences, weights):
            signal_weights[signal] += confidence * weight
        
        # ML component (20% weight)
        signal_weights['BUY'] = signal_weights['BUY'] * 0.8 + ml_confidence * 0.2
        
        # Determine final signal
        final_signal = max(signal_weights, key=signal_weights.get)
        final_confidence = signal_weights[final_signal]
        
        # Volatility adjustment
        vol_multiplier = self.calculate_volatility_adjusted_confidence()
        final_confidence = min(1.0, final_confidence * vol_multiplier)
        
        # Generate explanation
        explanation = self._generate_explanation(final_signal, final_confidence)
        
        return {
            'signal': final_signal,
            'confidence': round(final_confidence * 100, 1),
            'explanation': explanation,
            'factors': self.signal_factors,
            'score_breakdown': {
                'technical': round(np.mean([rsi_conf, macd_conf, ma_conf]) * 100, 1),
                'momentum': round(momentum_conf * 100, 1),
                'ml_forecast': round(ml_confidence * 100, 1),
                'volatility_adjustment': round(vol_multiplier * 100, 1)
            },
            'action_recommendation': self._get_action_recommendation(final_signal)
        }
    
    def _generate_explanation(self, signal: str, confidence: float) -> str:
        """Generate human-readable explanation for the signal."""
        if signal == 'BUY':
            return f"Strong buy signal with {confidence*100:.1f}% confidence. Technical indicators show positive momentum and entry opportunity."
        elif signal == 'SELL':
            return f"Strong sell signal with {confidence*100:.1f}% confidence. Technical indicators suggest overbought conditions and exit opportunity."
        else:
            return f"Hold signal. Market conditions neutral. Waiting for stronger technical confirmation before action."
    
    def _get_action_recommendation(self, signal: str) -> str:
        """Get specific action recommendation."""
        recommendations = {
            'BUY': 'Consider accumulating on dips. Set stop loss 3-5% below entry.',
            'SELL': 'Consider booking profits on strength. Set stop loss 3-5% above entry.',
            'HOLD': 'Maintain current position. Monitor key support/resistance levels.'
        }
        return recommendations.get(signal, 'No specific action.')
