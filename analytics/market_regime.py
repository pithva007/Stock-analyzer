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
        
        # Consensus
        regimes = [regime_ma, regime_trend, regime_vol]
        regime_count = {
            'Bull': sum(1 for r in regimes if r == 'Bull'),
            'Bear': sum(1 for r in regimes if r == 'Bear'),
            'Sideways': sum(1 for r in regimes if r == 'Sideways')
        }
        
        final_regime = max(regime_count, key=regime_count.get)
        confidence = regime_count[final_regime] / len(regimes) * 100
        
        # Find regime start date
        regime_start_date, duration_days = self._find_regime_start(final_regime)
        
        return {
            'regime': final_regime,
            'confidence': round(confidence, 1),
            'reasoning': {
                'moving_average_method': regime_ma,
                'trend_method': regime_trend,
                'volatility_method': regime_vol,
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
        sma_50 = self.price.rolling(window=50).mean()
        sma_200 = self.price.rolling(window=200).mean()
        
        current_price = self.price.iloc[-1]
        sma_50_current = sma_50.iloc[-1]
        sma_200_current = sma_200.iloc[-1]
        
        if current_price > sma_50_current > sma_200_current:
            return 'Bull'
        elif current_price < sma_50_current < sma_200_current:
            return 'Bear'
        else:
            return 'Sideways'
    
    def _detect_by_trend(self) -> str:
        """
        Trend Analysis: Calculate momentum and slope.
        """
        # Calculate returns
        returns = self.price.pct_change()
        recent_returns = returns.tail(20).sum()  # 20-day return
        
        # Calculate slope of linear regression on last 50 days
        from scipy import stats
        x = np.arange(len(self.price.tail(50)))
        y = self.price.tail(50).values
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        
        if recent_returns > 0.05 and slope > 0:  # Strong positive
            return 'Bull'
        elif recent_returns < -0.05 and slope < 0:  # Strong negative
            return 'Bear'
        else:
            return 'Sideways'
    
    def _detect_by_volatility(self) -> str:
        """
        Volatility-based detection.
        Increasing volatility = Transition state
        Stable volatility = Established regime
        """
        returns = self.price.pct_change()
        
        # Current volatility
        vol_recent = returns.tail(20).std()
        vol_historical = returns.tail(100).std()
        
        # Direction
        current_price = self.price.iloc[-1]
        sma_50 = self.price.rolling(50).mean().iloc[-1]
        
        if current_price > sma_50:
            direction = 'Bull'
        elif current_price < sma_50:
            direction = 'Bear'
        else:
            direction = 'Sideways'
        
        # Check volatility stability
        if vol_recent > vol_historical * 1.2:  # Increasing volatility
            # Transitional state - reduce confidence
            return direction
        else:
            # Stable volatility - confirms direction
            return direction
    
    def _find_regime_start(self, current_regime: str) -> Tuple[str, int]:
        """
        Find when current regime started.
        
        Returns:
            (start_date, duration_in_days)
        """
        sma_50 = self.price.rolling(window=50).mean()
        sma_200 = self.price.rolling(window=200).mean()
        
        # Scan backwards to find regime change
        for i in range(len(self.price) - 1, max(len(self.price) - 252, 0), -1):
            price = self.price.iloc[i]
            ma50 = sma_50.iloc[i]
            ma200 = sma_200.iloc[i]
            
            if current_regime == 'Bull':
                if not (price > ma50 > ma200):
                    start_idx = i + 1
                    break
            elif current_regime == 'Bear':
                if not (price < ma50 < ma200):
                    start_idx = i + 1
                    break
            else:  # Sideways
                start_idx = i
        else:
            start_idx = 0
        
        start_date = self.price.index[start_idx]
        duration = len(self.price) - start_idx
        
        return str(start_date.date()), duration
    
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
        Predict potential regime shifts.
        
        Returns:
            {
                'probability_shift': float (0-100),
                'potential_shift_to': str,
                'early_warning_signals': list,
                'timeframe': str
            }
        """
        # Calculate multiple momentum indicators
        returns = self.price.pct_change()
        
        # Recent momentum
        momentum_5d = returns.tail(5).sum()
        momentum_20d = returns.tail(20).sum()
        momentum_50d = returns.tail(50).sum()
        
        # Volatility trend
        vol_5d = returns.tail(5).std()
        vol_20d = returns.tail(20).std()
        vol_trend = (vol_5d - vol_20d) / vol_20d if vol_20d > 0 else 0
        
        # RSI
        delta = returns
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        current_rsi = rsi.iloc[-1]
        
        # Shift probability calculation
        shift_probability = 0
        early_signals = []
        
        # Bull to Bear signals
        if current_rsi > 70:
            shift_probability += 20
            early_signals.append("⚠️ RSI in overbought territory (>70)")
        
        if momentum_5d < momentum_20d and momentum_20d > 0:
            shift_probability += 15
            early_signals.append("📉 Momentum declining despite uptrend")
        
        if vol_trend > 0.1:
            shift_probability += 10
            early_signals.append("📈 Volatility increasing - potential regime shift")
        
        # Bear to Bull signals
        if current_rsi < 30:
            shift_probability += 20
            early_signals.append("✅ RSI in oversold territory (<30)")
        
        if momentum_5d > momentum_20d and momentum_20d < 0:
            shift_probability += 15
            early_signals.append("📈 Momentum recovering despite downtrend")
        
        current_regime = self.detect_regime()['regime']
        potential_shift = self._get_opposite_regime(current_regime)
        
        # Determine timeframe
        if shift_probability > 50:
            timeframe = "1-2 weeks"
        elif shift_probability > 30:
            timeframe = "2-4 weeks"
        else:
            timeframe = "1-3 months"
        
        return {
            'current_regime': current_regime,
            'probability_shift': round(min(100, shift_probability), 1),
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
