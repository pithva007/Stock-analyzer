"""
Market Regime Detection Module
Detects current market state: Bull / Bear / Sideways
Adapts prediction behavior accordingly
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MarketRegimeDetector:
    """Detect and classify market regime."""
    
    def __init__(self, df: pd.DataFrame):
        """
        Args:
            df: DataFrame with Close price data
        """
        self.df = df.copy()
        self.price = self.df['Close']
    
    def detect_regime(self) -> Dict:
        """
        Detect current market regime using multiple methods.
        
        Returns:
            {
                'regime': 'Bull' | 'Bear' | 'Sideways',
                'confidence': float (0-100),
                'reasoning': dict,
                'regime_start_date': str,
                'regime_duration_days': int
            }
        """
        # Method 1: Moving Average Crossover
        regime_ma = self._detect_by_moving_average()
        
        # Method 2: Trend Analysis (RSI + Price Action)
        regime_trend = self._detect_by_trend()
        
        # Method 3: Volatility Pattern
        regime_vol = self._detect_by_volatility()
        
        # Consensus (exclude methods that explicitly report 'Insufficient Data')
        methods = {
            'moving_average_method': regime_ma,
            'trend_method': regime_trend,
            'volatility_method': regime_vol,
        }
        valid_regimes = [r for r in methods.values() if r in ('Bull', 'Bear', 'Sideways')]
        if not valid_regimes:
            valid_regimes = ['Sideways']

        regime_count = {
            'Bull': sum(1 for r in valid_regimes if r == 'Bull'),
            'Bear': sum(1 for r in valid_regimes if r == 'Bear'),
            'Sideways': sum(1 for r in valid_regimes if r == 'Sideways')
        }

        final_regime = max(regime_count, key=regime_count.get)
        confidence = regime_count[final_regime] / len(valid_regimes) * 100

        # Reduce confidence slightly when volatility is expanding during a directional regime
        vol_state = getattr(self, '_last_volatility_state', 'stable')
        if vol_state == 'expanding' and final_regime in ('Bull', 'Bear'):
            confidence = max(33.3, confidence * 0.85)

        # Find regime start date
        regime_start_date, duration_days = self._find_regime_start(final_regime)

        return {
            'regime': final_regime,
            'confidence': round(confidence, 1),
            'reasoning': {
                **methods,
                'volatility_state': vol_state,
                'consensus': final_regime
            },
            'regime_start_date': regime_start_date,
            'regime_duration_days': duration_days,
            'characteristics': self._get_regime_characteristics(final_regime),
            'trading_recommendations': self._get_regime_recommendations(final_regime)
        }

    def _detect_by_moving_average(self) -> str:
        """
        Moving Average method: Compare price to 50/200 MA.
        Bull: Price > 50MA > 200MA
        Bear: Price < 50MA < 200MA
        Sideways: Everything else
        """
        if len(self.price) < 200:
            return 'Insufficient Data'

        sma_50 = self.price.rolling(window=50).mean()
        sma_200 = self.price.rolling(window=200).mean()

        current_price = self.price.iloc[-1]
        sma_50_current = sma_50.iloc[-1]
        sma_200_current = sma_200.iloc[-1]

        if pd.isna(current_price) or pd.isna(sma_50_current) or pd.isna(sma_200_current):
            return 'Insufficient Data'

        if current_price > sma_50_current > sma_200_current:
            return 'Bull'
        elif current_price < sma_50_current < sma_200_current:
            return 'Bear'
        else:
            return 'Sideways'

    def _detect_by_trend(self) -> str:
        """Trend Analysis: Calculate momentum and linear regression slope."""
        if len(self.price) < 20:
            return 'Insufficient Data'

        returns = self.price.pct_change().dropna()
        window_20 = self.price.tail(21)
        if len(window_20) < 2 or window_20.iloc[0] <= 0:
            return 'Insufficient Data'
        recent_return = float(window_20.iloc[-1] / window_20.iloc[0] - 1.0)

        from scipy import stats
        tail_50 = self.price.tail(min(50, len(self.price))).dropna()
        if len(tail_50) < 10:
            return 'Insufficient Data'
        x = np.arange(len(tail_50))
        y = tail_50.values.astype(float)
        slope, _intercept, _r_value, _p_value, _std_err = stats.linregress(x, y)

        if recent_return > 0.05 and slope > 0:
            return 'Bull'
        elif recent_return < -0.05 and slope < 0:
            return 'Bear'
        else:
            return 'Sideways'

    def _detect_by_volatility(self) -> str:
        """
        Volatility-based detection.
        Expanding volatility indicates an unstable/transitional regime (Sideways).
        Stable/contracting volatility confirms the prevailing price direction vs SMA 50.
        """
        if len(self.price) < 50:
            self._last_volatility_state = 'unknown'
            return 'Insufficient Data'

        returns = self.price.pct_change().dropna()
        vol_recent = returns.tail(20).std()
        vol_historical = returns.tail(min(100, len(returns))).std()

        current_price = self.price.iloc[-1]
        sma_50 = self.price.rolling(50).mean().iloc[-1]
        if pd.isna(current_price) or pd.isna(sma_50):
            self._last_volatility_state = 'unknown'
            return 'Insufficient Data'

        if current_price > sma_50:
            direction = 'Bull'
        elif current_price < sma_50:
            direction = 'Bear'
        else:
            direction = 'Sideways'

        if pd.isna(vol_recent) or pd.isna(vol_historical) or vol_historical <= 0:
            self._last_volatility_state = 'stable'
            return direction

        if vol_recent > vol_historical * 1.25:
            # Significantly expanding volatility signals transition/uncertainty
            self._last_volatility_state = 'expanding'
            return 'Sideways'
        elif vol_recent < vol_historical * 0.8:
            self._last_volatility_state = 'contracting'
            return direction
        else:
            self._last_volatility_state = 'stable'
            return direction

    def _find_regime_start(self, current_regime: str) -> Tuple[str, int]:
        """Find when current regime started without IndexError or runaway Sideways scan."""
        n = len(self.price)
        if n == 0:
            return '', 0

        sma_50 = self.price.rolling(window=50).mean()
        sma_200 = self.price.rolling(window=200).mean()
        lookback_floor = max(n - 252, 0)
        start_idx = lookback_floor

        for i in range(n - 1, lookback_floor - 1, -1):
            price = self.price.iloc[i]
            ma50 = sma_50.iloc[i]
            ma200 = sma_200.iloc[i]

            if pd.isna(price) or pd.isna(ma50) or pd.isna(ma200):
                start_idx = min(i + 1, n - 1)
                break

            is_bull = bool(price > ma50 > ma200)
            is_bear = bool(price < ma50 < ma200)

            if current_regime == 'Bull' and not is_bull:
                start_idx = min(i + 1, n - 1)
                break
            elif current_regime == 'Bear' and not is_bear:
                start_idx = min(i + 1, n - 1)
                break
            elif current_regime == 'Sideways' and (is_bull or is_bear):
                start_idx = min(i + 1, n - 1)
                break
            start_idx = i

        start_date = self.price.index[start_idx]
        duration = n - start_idx
        start_str = str(start_date.date()) if hasattr(start_date, 'date') else str(start_date)
        return start_str, int(duration)
    
    def _get_regime_characteristics(self, regime: str) -> Dict:
        """Get characteristics of the current regime."""
        characteristics = {
            'Bull': {
                'price_trend': 'Upward',
                'volatility': 'Generally lower',
                'market_sentiment': 'Bullish/Optimistic',
                'typical_returns': 'Positive',
                'risk_level': 'Moderate',
                'best_strategy': 'Buy and hold / Accumulation'
            },
            'Bear': {
                'price_trend': 'Downward',
                'volatility': 'Generally higher',
                'market_sentiment': 'Bearish/Pessimistic',
                'typical_returns': 'Negative',
                'risk_level': 'High',
                'best_strategy': 'Short selling / Hedging / Cash preservation'
            },
            'Sideways': {
                'price_trend': 'Horizontal/Choppy',
                'volatility': 'Variable',
                'market_sentiment': 'Uncertain/Consolidating',
                'typical_returns': 'Flat',
                'risk_level': 'Variable',
                'best_strategy': 'Range trading / Mean reversion'
            }
        }
        return characteristics.get(regime, {})
    
    def _get_regime_recommendations(self, regime: str) -> List[str]:
        """Get trading recommendations for the regime."""
        recommendations = {
            'Bull': [
                "✅ Stay invested in growth stocks",
                "📈 Consider adding equity exposure",
                "💪 Follow the trend - don't short against momentum",
                "🎯 Set stop losses at key support levels",
                "⏱️ Consider taking partial profits on strength"
            ],
            'Bear': [
                "🛡️ Reduce equity exposure / Increase cash/bonds",
                "📉 Avoid aggressive buying strategies",
                "🚫 Don't catch falling knives",
                "💼 Consider hedging strategies (puts, collars)",
                "👀 Watch for reversal signals at key support"
            ],
            'Sideways': [
                "🔄 Use range-bound trading strategies",
                "↔️ Buy near support, sell near resistance",
                "💵 Avoid large position bets",
                "⏰ Wait for clear breakout before major moves",
                "📊 Look for reversal patterns at extremes"
            ]
        }
        return recommendations.get(regime, [])
    
    def predict_regime_shift(self) -> Dict:
        """
        Predict potential regime shifts using normalized daily momentum rates
        and directional signals specific to the current regime.
        """
        returns = self.price.pct_change().dropna()
        if len(returns) < 20:
            return {
                'current_regime': self.detect_regime()['regime'],
                'probability_shift': 0.0,
                'potential_shift_to': 'Unknown',
                'early_warning_signals': [],
                'timeframe': 'Insufficient data',
                'action': 'Continue monitoring'
            }

        # Average daily momentum (comparable across windows)
        mom_5d_daily = float(returns.tail(5).mean())
        mom_20d_daily = float(returns.tail(20).mean())

        # Volatility trend
        vol_5d = returns.tail(5).std()
        vol_20d = returns.tail(20).std()
        vol_trend = float((vol_5d - vol_20d) / vol_20d) if (pd.notna(vol_20d) and vol_20d > 0) else 0.0

        # RSI (safe division when loss == 0)
        gain = returns.where(returns > 0, 0).rolling(window=14).mean()
        loss = (-returns.where(returns < 0, 0)).rolling(window=14).mean()
        avg_gain = float(gain.iloc[-1]) if pd.notna(gain.iloc[-1]) else 0.0
        avg_loss = float(loss.iloc[-1]) if pd.notna(loss.iloc[-1]) else 0.0
        if avg_loss == 0 and avg_gain == 0:
            current_rsi = 50.0
        elif avg_loss == 0:
            current_rsi = 100.0
        else:
            rs = avg_gain / avg_loss
            current_rsi = 100.0 - (100.0 / (1.0 + rs))

        current_regime = self.detect_regime()['regime']
        shift_probability = 0.0
        early_signals = []
        potential_shift = self._get_opposite_regime(current_regime)

        if current_regime == 'Bull':
            if current_rsi > 70:
                shift_probability += 25
                early_signals.append("⚠️ RSI in overbought territory (>70)")
            if mom_20d_daily > 0 and mom_5d_daily < mom_20d_daily * 0.5:
                shift_probability += 20
                early_signals.append("📉 Short-term daily momentum slowing vs 20-day trend")
            if vol_trend > 0.25:
                shift_probability += 15
                early_signals.append("📈 Volatility expanding - potential pullback or transition")
        elif current_regime == 'Bear':
            if current_rsi < 30:
                shift_probability += 25
                early_signals.append("✅ RSI in oversold territory (<30)")
            if mom_20d_daily < 0 and mom_5d_daily > mom_20d_daily * 0.5:
                shift_probability += 20
                early_signals.append("📈 Short-term daily momentum improving vs 20-day downtrend")
            if vol_trend < -0.2:
                shift_probability += 15
                early_signals.append("📉 Volatility stabilizing - potential bottoming")
        else:  # Sideways
            if mom_5d_daily > 0.004:
                shift_probability += 25
                potential_shift = 'Bull'
                early_signals.append("📈 Upward breakout momentum building")
            elif mom_5d_daily < -0.004:
                shift_probability += 25
                potential_shift = 'Bear'
                early_signals.append("📉 Downward breakdown momentum building")
            if vol_trend > 0.25:
                shift_probability += 20
                early_signals.append("📈 Volatility expanding - range breakout risk")

        if shift_probability > 50:
            timeframe = "1-2 weeks"
        elif shift_probability > 30:
            timeframe = "2-4 weeks"
        else:
            timeframe = "1-3 months"

        return {
            'current_regime': current_regime,
            'probability_shift': round(min(100.0, shift_probability), 1),
            'potential_shift_to': potential_shift,
            'early_warning_signals': early_signals,
            'timeframe': timeframe,
            'action': "Monitor closely" if shift_probability > 40 else "Continue current strategy"
        }
    
    def _get_opposite_regime(self, regime: str) -> str:
        """Get the opposite regime."""
        opposite = {
            'Bull': 'Bear',
            'Bear': 'Bull',
            'Sideways': 'Bull'
        }
        return opposite.get(regime, 'Unknown')
    
    def adapt_strategy_to_regime(self, base_strategy: Dict) -> Dict:
        """
        Adapt strategy based on current regime.
        
        Args:
            base_strategy: Base trading strategy parameters
        
        Returns:
            Regime-adapted strategy
        """
        regime = self.detect_regime()['regime']
        
        adapted = base_strategy.copy()
        
        if regime == 'Bull':
            adapted['position_size_multiplier'] = 1.2
            adapted['stop_loss_pct'] = 5
            adapted['take_profit_pct'] = 15
            adapted['risk_level'] = 'Moderate'
        elif regime == 'Bear':
            adapted['position_size_multiplier'] = 0.6
            adapted['stop_loss_pct'] = 3
            adapted['take_profit_pct'] = 8
            adapted['risk_level'] = 'Conservative'
        else:  # Sideways
            adapted['position_size_multiplier'] = 0.8
            adapted['stop_loss_pct'] = 2
            adapted['take_profit_pct'] = 5
            adapted['risk_level'] = 'Very Conservative'
        
        adapted['regime_applied'] = regime
        return adapted
