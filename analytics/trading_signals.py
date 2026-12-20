"""
Trading Signal System - Smart BUY/HOLD/SELL Recommendations
Combines RSI, MACD, Moving Averages with ML confidence scores
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _is_finite(val) -> bool:
    try:
        return val is not None and bool(np.isfinite(float(val)))
    except (TypeError, ValueError):
        return False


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
        Returns: (signal, strength in [0, 1])
        """
        if 'RSI' not in self.df.columns or len(self.df) < 1:
            return 'HOLD', 0.0

        rsi = self.df['RSI'].iloc[-1]
        if not _is_finite(rsi):
            self.signal_factors['rsi'] = {
                'value': None,
                'signal': 'HOLD',
                'confidence': 0.0,
                'explanation': 'RSI unavailable (insufficient data)'
            }
            return 'HOLD', 0.0

        rsi = float(rsi)
        if rsi < 30:  # Oversold
            signal = 'BUY'
            confidence = min(1.0, max(0.3, (30 - rsi) / 30 * 0.7 + 0.3))
        elif rsi > 70:  # Overbought
            signal = 'SELL'
            confidence = min(1.0, max(0.3, (rsi - 70) / 30 * 0.7 + 0.3))
        else:
            signal = 'HOLD'
            # Strongest neutral conviction right at 50, lower near 30/70 thresholds
            confidence = max(0.3, 1.0 - abs(rsi - 50) / 25 * 0.6)

        self.signal_factors['rsi'] = {
            'value': round(rsi, 2),
            'signal': signal,
            'confidence': round(confidence, 3),
            'explanation': f"RSI at {rsi:.1f} ({'oversold' if rsi < 30 else 'overbought' if rsi > 70 else 'neutral'})"
        }

        return signal, confidence

    def calculate_macd_signal(self) -> Tuple[str, float]:
        """
        MACD-based signal: Moving average crossover
        Returns: (signal, strength in [0, 1])
        """
        if (
            'MACD' not in self.df.columns
            or 'MACD_Signal' not in self.df.columns
            or len(self.df) < 2
        ):
            return 'HOLD', 0.0

        macd = self.df['MACD'].iloc[-1]
        macd_signal_line = self.df['MACD_Signal'].iloc[-1]
        prev_macd = self.df['MACD'].iloc[-2]
        prev_signal = self.df['MACD_Signal'].iloc[-2]

        if not all(_is_finite(v) for v in (macd, macd_signal_line, prev_macd, prev_signal)):
            self.signal_factors['macd'] = {
                'value': None,
                'signal': 'HOLD',
                'confidence': 0.0,
                'explanation': 'MACD unavailable (insufficient data)'
            }
            return 'HOLD', 0.0

        macd = float(macd)
        macd_signal_line = float(macd_signal_line)
        current_diff = macd - macd_signal_line
        prev_diff = float(prev_macd) - float(prev_signal)

        signal = 'HOLD'
        confidence = 0.5

        scale = abs(macd) + abs(macd_signal_line) + 1e-6
        if prev_diff <= 0 and current_diff > 0:  # Bullish crossover
            signal = 'BUY'
            confidence = min(0.95, max(0.5, 0.5 + abs(current_diff) / scale))
        elif prev_diff >= 0 and current_diff < 0:  # Bearish crossover
            signal = 'SELL'
            confidence = min(0.95, max(0.5, 0.5 + abs(current_diff) / scale))

        self.signal_factors['macd'] = {
            'value': round(macd, 4),
            'signal_line': round(macd_signal_line, 4),
            'signal': signal,
            'confidence': round(confidence, 3),
            'explanation': f"MACD {'bullish crossover' if signal == 'BUY' else 'bearish crossover' if signal == 'SELL' else 'neutral (no crossover)'}"
        }

        return signal, confidence

    def calculate_ma_signal(self) -> Tuple[str, float]:
        """
        Moving average trend signal: 50/200 alignment
        Returns: (signal, strength in [0, 1])
        """
        if (
            'SMA_50' not in self.df.columns
            or 'SMA_200' not in self.df.columns
            or len(self.df) < 1
        ):
            return 'HOLD', 0.0

        current_price = self.df['Close'].iloc[-1]
        sma_50 = self.df['SMA_50'].iloc[-1]
        sma_200 = self.df['SMA_200'].iloc[-1]

        if not all(_is_finite(v) for v in (current_price, sma_50, sma_200)) or float(sma_200) <= 0:
            self.signal_factors['moving_average'] = {
                'price': round(float(current_price), 2) if _is_finite(current_price) else None,
                'sma_50': None,
                'sma_200': None,
                'signal': 'HOLD',
                'confidence': 0.0,
                'explanation': 'Moving averages unavailable (need 200 bars)'
            }
            return 'HOLD', 0.0

        current_price = float(current_price)
        sma_50 = float(sma_50)
        sma_200 = float(sma_200)

        signal = 'HOLD'
        confidence = 0.5

        if current_price > sma_50 > sma_200:
            signal = 'BUY'
            distance_pct = (current_price - sma_200) / sma_200
            confidence = min(0.95, max(0.5, 0.5 + distance_pct * 2.5))
        elif current_price < sma_50 < sma_200:
            signal = 'SELL'
            distance_pct = (sma_200 - current_price) / sma_200
            confidence = min(0.95, max(0.5, 0.5 + distance_pct * 2.5))

        self.signal_factors['moving_average'] = {
            'price': round(current_price, 2),
            'sma_50': round(sma_50, 2),
            'sma_200': round(sma_200, 2),
            'signal': signal,
            'confidence': round(confidence, 3),
            'explanation': f"Price in {'uptrend' if signal == 'BUY' else 'downtrend' if signal == 'SELL' else 'consolidation'}"
        }

        return signal, confidence

    def calculate_momentum_signal(self) -> Tuple[str, float]:
        """
        Momentum signal: compounded 5-day and 20-day price returns
        Returns: (signal, strength in [0, 1])
        """
        if 'Close' not in self.df.columns or len(self.df) < 6:
            return 'HOLD', 0.0

        closes = self.df['Close']
        c_now = closes.iloc[-1]
        c_5 = closes.iloc[-6]
        c_20 = closes.iloc[-21] if len(closes) >= 21 else closes.iloc[0]

        if not all(_is_finite(v) for v in (c_now, c_5, c_20)) or float(c_5) <= 0 or float(c_20) <= 0:
            self.signal_factors['momentum'] = {
                'momentum_5d': None,
                'momentum_20d': None,
                'signal': 'HOLD',
                'confidence': 0.0,
                'explanation': 'Momentum unavailable (insufficient data)'
            }
            return 'HOLD', 0.0

        momentum_5d = float(c_now) / float(c_5) - 1.0
        momentum_20d = float(c_now) / float(c_20) - 1.0

        signal = 'HOLD'
        confidence = 0.5

        if momentum_5d > 0.03 and momentum_20d > 0.03:
            signal = 'BUY'
            confidence = min(0.95, max(0.5, 0.5 + (momentum_5d + momentum_20d) * 2.0))
        elif momentum_5d < -0.03 and momentum_20d < -0.03:
            signal = 'SELL'
            confidence = min(0.95, max(0.5, 0.5 + (abs(momentum_5d) + abs(momentum_20d)) * 2.0))

        self.signal_factors['momentum'] = {
            'momentum_5d': round(momentum_5d, 4),
            'momentum_20d': round(momentum_20d, 4),
            'signal': signal,
            'confidence': round(confidence, 3),
            'explanation': f"5d: {momentum_5d*100:+.2f}%, 20d: {momentum_20d*100:+.2f}%"
        }

        return signal, confidence

    def calculate_volatility_adjusted_confidence(self) -> float:
        """
        Adjust confidence based on volatility (ATR / Close).
        High volatility = lower confidence; Low volatility = slightly higher confidence.
        """
        if 'ATR' not in self.df.columns or 'Close' not in self.df.columns or len(self.df) < 1:
            return 1.0

        atr = self.df['ATR'].iloc[-1]
        close = self.df['Close'].iloc[-1]
        if not (_is_finite(atr) and _is_finite(close)) or float(close) <= 0 or float(atr) < 0:
            return 1.0

        volatility_pct = float(atr) / float(close)

        if volatility_pct < 0.02:
            return 1.1
        elif volatility_pct > 0.05:
            return 0.75
        else:
            return 1.0

    def generate_signal(
        self,
        ml_confidence: Optional[float] = None,
        ml_signal: Optional[str] = None,
        ml_return: Optional[float] = None,
    ) -> Dict:
        """
        Generate composite trading signal from all available factors with symmetric
        probability weighting (no directional bias when ML direction is absent).

        Args:
            ml_confidence: Optional ML confidence score in [0, 1]. Ignored unless a
                direction (`ml_signal` or `ml_return`) is also provided.
            ml_signal: Optional ML direction ('BUY', 'HOLD', or 'SELL').
            ml_return: Optional ML predicted fractional return (e.g. 0.015 for +1.5%).
        """
        # Reset per-call state so repeated calls do not carry stale factors
        self.signal_factors = {}

        factor_specs = [
            ('rsi', 0.25, self.calculate_rsi_signal()),
            ('macd', 0.25, self.calculate_macd_signal()),
            ('ma', 0.30, self.calculate_ma_signal()),
            ('momentum', 0.20, self.calculate_momentum_signal()),
        ]

        signal_votes = {'BUY': 0.0, 'HOLD': 0.0, 'SELL': 0.0}
        total_weight = 0.0

        for _name, weight, (sig, strength) in factor_specs:
            if strength <= 0.0:
                continue  # Exclude unavailable factor rather than diluting silently
            strength = float(np.clip(strength, 0.0, 1.0))
            total_weight += weight
            if sig in ('BUY', 'SELL'):
                signal_votes[sig] += weight * strength
                signal_votes['HOLD'] += weight * (1.0 - strength)
            else:
                signal_votes['HOLD'] += weight

        # Optional symmetric ML component (only when direction is explicitly known)
        ml_used = False
        ml_score_pct = None
        ml_weight = 0.20
        resolved_ml_sig = None
        resolved_ml_conf = None

        if ml_signal and ml_signal.upper() in ('BUY', 'HOLD', 'SELL') and _is_finite(ml_confidence):
            resolved_ml_sig = ml_signal.upper()
            resolved_ml_conf = float(np.clip(ml_confidence, 0.0, 1.0))
        elif _is_finite(ml_return):
            ret_val = float(ml_return)
            if ret_val > 0.005:
                resolved_ml_sig = 'BUY'
                resolved_ml_conf = min(1.0, max(0.3, abs(ret_val) / 0.03))
            elif ret_val < -0.005:
                resolved_ml_sig = 'SELL'
                resolved_ml_conf = min(1.0, max(0.3, abs(ret_val) / 0.03))
            else:
                resolved_ml_sig = 'HOLD'
                resolved_ml_conf = 0.5
            if _is_finite(ml_confidence):
                resolved_ml_conf *= float(np.clip(ml_confidence, 0.0, 1.0))

        if resolved_ml_sig is not None and resolved_ml_conf is not None and resolved_ml_conf > 0:
            ml_used = True
            ml_score_pct = round(resolved_ml_conf * 100, 1)
            total_weight += ml_weight
            if resolved_ml_sig in ('BUY', 'SELL'):
                signal_votes[resolved_ml_sig] += ml_weight * resolved_ml_conf
                signal_votes['HOLD'] += ml_weight * (1.0 - resolved_ml_conf)
            else:
                signal_votes['HOLD'] += ml_weight
            self.signal_factors['ml_forecast'] = {
                'signal': resolved_ml_sig,
                'confidence': round(resolved_ml_conf, 3),
                'predicted_return': round(float(ml_return), 4) if _is_finite(ml_return) else None,
                'explanation': f"ML model suggests {resolved_ml_sig} ({resolved_ml_conf*100:.1f}% conviction)"
            }

        if total_weight <= 0.0:
            signal_probs = {'BUY': 0.0, 'HOLD': 1.0, 'SELL': 0.0}
            final_signal = 'HOLD'
            base_confidence = 0.0
        else:
            signal_probs = {k: v / total_weight for k, v in signal_votes.items()}
            # Break BUY/SELL ties neutrally toward HOLD
            if abs(signal_probs['BUY'] - signal_probs['SELL']) < 1e-9 and signal_probs['BUY'] >= signal_probs['HOLD']:
                final_signal = 'HOLD'
            else:
                final_signal = max(signal_probs, key=signal_probs.get)
            base_confidence = signal_probs[final_signal]

        # Volatility adjustment
        vol_multiplier = self.calculate_volatility_adjusted_confidence()
        final_confidence = min(1.0, max(0.0, base_confidence * vol_multiplier))

        explanation = self._generate_explanation(final_signal, final_confidence)

        active_tech = [
            self.signal_factors[k]['confidence']
            for k in ('rsi', 'macd', 'moving_average')
            if k in self.signal_factors and _is_finite(self.signal_factors[k].get('confidence'))
            and self.signal_factors[k]['confidence'] > 0
        ]
        mom_conf = self.signal_factors.get('momentum', {}).get('confidence', 0.0) or 0.0

        return {
            'signal': final_signal,
            'confidence': round(final_confidence * 100, 1),
            'explanation': explanation,
            'factors': self.signal_factors,
            'score_breakdown': {
                'technical': round(float(np.mean(active_tech)) * 100, 1) if active_tech else 0.0,
                'momentum': round(float(mom_conf) * 100, 1),
                'ml_forecast': ml_score_pct,
                'ml_used': ml_used,
                'volatility_adjustment': round(vol_multiplier * 100, 1),
                'signal_probabilities': {k: round(v * 100, 1) for k, v in signal_probs.items()},
            },
            'action_recommendation': self._get_action_recommendation(final_signal)
        }

    def _generate_explanation(self, signal: str, confidence: float) -> str:
        """Generate human-readable explanation aligned with confidence level."""
        pct = confidence * 100
        if pct >= 70:
            strength = "Strong"
        elif pct >= 50:
            strength = "Moderate"
        else:
            strength = "Weak"

        if signal == 'BUY':
            return f"{strength} buy signal with {pct:.1f}% confidence based on technical consensus."
        elif signal == 'SELL':
            return f"{strength} sell signal with {pct:.1f}% confidence based on technical consensus."
        else:
            return f"Hold signal ({pct:.1f}% confidence). Market signals are mixed or neutral; waiting for clearer confirmation."

    def _get_action_recommendation(self, signal: str) -> str:
        """Get specific action recommendation."""
        recommendations = {
            'BUY': 'Consider accumulating on dips. Set stop loss 3-5% below entry.',
            'SELL': 'Consider booking profits on strength. Set stop loss 3-5% above entry.',
            'HOLD': 'Maintain current position. Monitor key support/resistance levels.'
        }
        return recommendations.get(signal, 'No specific action.')
