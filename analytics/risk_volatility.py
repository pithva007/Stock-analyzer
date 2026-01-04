"""
Risk & Volatility Analysis Module
Calculates comprehensive risk metrics: Volatility, Sharpe Ratio, Drawdown, Risk Classification
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RiskAnalyzer:
    """Comprehensive risk and volatility analysis."""
    
    RISK_FREE_RATE = 0.06  # Assume 6% annual risk-free rate
    
    def __init__(self, df: pd.DataFrame, initial_capital: float = 100000):
        """
        Args:
            df: DataFrame with OHLCV data
            initial_capital: Initial capital for drawdown calculation
        """
        self.df = df.copy()
        self.initial_capital = initial_capital
        
    def calculate_volatility(self, period: int = 30) -> Dict:
        """
        Calculate rolling and annualized volatility.
        
        Args:
            period: Rolling window period (days)
        
        Returns:
            {
                'daily_volatility': float,
                'annual_volatility': float,
                'volatility_trend': str,
                'classification': str
            }
        """
        returns = self.df['Close'].pct_change()
        
        # 30-day rolling volatility
        rolling_vol = returns.rolling(window=period).std()
        current_vol = rolling_vol.iloc[-1]
        
        # Annualized volatility (252 trading days)
        annual_vol = current_vol * np.sqrt(252)
        
        # Trend (compare to 90-day average)
        avg_vol_90d = rolling_vol.tail(90).mean() if len(rolling_vol) >= 90 else current_vol
        vol_trend = 'increasing' if current_vol > avg_vol_90d else 'decreasing'
        
        # Risk classification
        if annual_vol < 0.15:
            classification = 'Low'
        elif annual_vol < 0.30:
            classification = 'Medium'
        else:
            classification = 'High'
        
        return {
            'daily_volatility': round(current_vol * 100, 2),
            'annual_volatility': round(annual_vol * 100, 2),
            'volatility_trend': vol_trend,
            'risk_classification': classification,
            'percentile_rank': self._get_volatility_percentile(annual_vol)
        }
    
    def calculate_max_drawdown(self) -> Dict:
        """
        Calculate maximum drawdown from peak.
        
        Returns:
            {
                'max_drawdown': float (percentage),
                'current_drawdown': float (percentage),
                'drawdown_date': str,
                'recovery_days': int
            }
        """
        cumulative_returns = (1 + self.df['Close'].pct_change()).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        
        max_dd = drawdown.min()
        max_dd_idx = drawdown.idxmin()
        
        current_dd = drawdown.iloc[-1]
        
        # Days to recovery
        recovery_days = 0
        if max_dd < 0:
            after_dd = cumulative_returns[max_dd_idx:]
            recovery_level = cumulative_returns[max_dd_idx] * (1 + abs(max_dd))
            recovery_points = after_dd >= recovery_level
            if recovery_points.any():
                recovery_idx = recovery_points.idxmax()
                recovery_days = (recovery_idx - max_dd_idx).days
        
        return {
            'max_drawdown': round(max_dd * 100, 2),
            'current_drawdown': round(current_dd * 100, 2),
            'drawdown_date': str(max_dd_idx.date()),
            'recovery_days': recovery_days,
            'drawdown_severity': self._classify_drawdown_severity(max_dd)
        }
    
    def calculate_sharpe_ratio(self, period: int = 252) -> Dict:
        """
        Calculate Sharpe Ratio: (Return - Risk-free Rate) / Volatility
        
        Args:
            period: Trading days (252 for annual)
        
        Returns:
            {
                'sharpe_ratio': float,
                'annualized_return': float,
                'excess_return': float,
                'risk_rating': str
            }
        """
        returns = self.df['Close'].pct_change()
        
        # Annualized metrics
        annualized_return = returns.mean() * period
        annualized_vol = returns.std() * np.sqrt(period)
        
        # Sharpe ratio
        excess_return = annualized_return - self.RISK_FREE_RATE
        sharpe = excess_return / annualized_vol if annualized_vol != 0 else 0
        
        # Risk rating
        if sharpe < 0.5:
            risk_rating = 'Poor'
        elif sharpe < 1.0:
            risk_rating = 'Below Average'
        elif sharpe < 1.5:
            risk_rating = 'Average'
        elif sharpe < 2.0:
            risk_rating = 'Good'
        else:
            risk_rating = 'Excellent'
        
        return {
            'sharpe_ratio': round(sharpe, 3),
            'annualized_return': round(annualized_return * 100, 2),
            'excess_return': round(excess_return * 100, 2),
            'annualized_volatility': round(annualized_vol * 100, 2),
            'risk_rating': risk_rating
        }
    
    def calculate_stability_score(self) -> Dict:
        """
        Calculate stability score based on multiple factors.
        Score 0-100, higher is more stable.
        
        Returns:
            {
                'stability_score': float,
                'score_components': dict,
                'stability_level': str
            }
        """
        returns = self.df['Close'].pct_change()
        
        # Component 1: Volatility consistency (40%)
        vol_30d = returns.tail(30).std()
        vol_all = returns.std()
        vol_consistency = 1 - abs(vol_30d - vol_all) / vol_all if vol_all > 0 else 0
        vol_score = vol_consistency * 40
        
        # Component 2: Return consistency (30%)
        positive_returns = (returns > 0).sum() / len(returns)
        return_consistency = abs(positive_returns - 0.5) * 2  # 50-50 is most consistent
        return_score = return_consistency * 30
        
        # Component 3: Drawdown frequency (20%)
        drawdown_freq = (returns < -0.02).sum() / len(returns)  # Frequency of >2% down days
        drawdown_score = (1 - drawdown_freq) * 20
        
        # Component 4: Trend strength (10%)
        sma_50 = self.df['Close'].rolling(50).mean()
        current_price = self.df['Close'].iloc[-1]
        sma_50_current = sma_50.iloc[-1]
        trend_strength = abs(current_price - sma_50_current) / sma_50_current if sma_50_current > 0 else 0
        trend_score = min(10, trend_strength * 100)
        
        total_score = vol_score + return_score + drawdown_score + trend_score
        
        if total_score > 75:
            level = 'Very Stable'
        elif total_score > 60:
            level = 'Stable'
        elif total_score > 45:
            level = 'Moderate'
        elif total_score > 30:
            level = 'Unstable'
        else:
            level = 'Very Unstable'
        
        return {
            'stability_score': round(total_score, 1),
            'stability_level': level,
            'score_components': {
                'volatility_consistency': round(vol_score, 1),
                'return_consistency': round(return_score, 1),
                'drawdown_frequency': round(drawdown_score, 1),
                'trend_strength': round(trend_score, 1)
            }
        }
    
    def calculate_var_cvar(self, confidence_level: float = 0.95) -> Dict:
        """
        Calculate Value at Risk (VaR) and Conditional VaR (Expected Shortfall).
        
        Args:
            confidence_level: Confidence level (0.95 = 95%)
        
        Returns:
            {
                'var': float,
                'cvar': float,
                'interpretation': str
            }
        """
        returns = self.df['Close'].pct_change()
        
        # Historical VaR
        var = np.percentile(returns, (1 - confidence_level) * 100)
        
        # Conditional VaR (avg of returns worse than VaR)
        cvar = returns[returns <= var].mean()
        
        interpretation = f"At {confidence_level*100:.0f}% confidence, worst daily loss is {var*100:.2f}%. " \
                        f"Average of worst {(1-confidence_level)*100:.1f}% days is {cvar*100:.2f}%."
        
        return {
            'var_95': round(var * 100, 2),
            'cvar_95': round(cvar * 100, 2),
            'interpretation': interpretation
        }
    
    def generate_risk_report(self) -> Dict:
        """Generate comprehensive risk analysis report."""
        return {
            'volatility': self.calculate_volatility(),
            'drawdown': self.calculate_max_drawdown(),
            'sharpe_ratio': self.calculate_sharpe_ratio(),
            'stability': self.calculate_stability_score(),
            'var_analysis': self.calculate_var_cvar(),
            'overall_risk_rating': self._generate_overall_rating()
        }
    
    def _classify_drawdown_severity(self, max_dd: float) -> str:
        """Classify drawdown severity."""
        abs_dd = abs(max_dd)
        if abs_dd < 0.10:
            return 'Mild'
        elif abs_dd < 0.20:
            return 'Moderate'
        elif abs_dd < 0.30:
            return 'Severe'
        else:
            return 'Critical'
    
    def _get_volatility_percentile(self, volatility: float) -> int:
        """Get volatility percentile rank."""
        # Rough benchmark percentiles
        if volatility < 0.10:
            return 25
        elif volatility < 0.20:
            return 50
        elif volatility < 0.35:
            return 75
        else:
            return 90
    
    def _generate_overall_rating(self) -> Dict:
        """Generate overall risk rating."""
        vol = self.calculate_volatility()['risk_classification']
        dd = self.calculate_max_drawdown()['drawdown_severity']
        sharpe = self.calculate_sharpe_ratio()['risk_rating']
        
        risk_scores = {
            'Low': 1,
            'Mild': 1,
            'Poor': 1,
            'Below Average': 2,
            'Medium': 2,
            'Moderate': 2,
            'Average': 3,
            'High': 3,
            'Severe': 3,
            'Good': 4,
            'Excellent': 5,
            'Critical': 0
        }
        
        score = (risk_scores.get(vol, 2) + risk_scores.get(dd, 2) + risk_scores.get(sharpe, 2)) / 3
        
        if score < 1.5:
            overall = 'Very High Risk'
        elif score < 2.5:
            overall = 'High Risk'
        elif score < 3.5:
            overall = 'Medium Risk'
        elif score < 4.5:
            overall = 'Low Risk'
        else:
            overall = 'Very Low Risk'
        
        return {
            'rating': overall,
            'recommendation': self._get_risk_recommendation(overall)
        }
    
    def _get_risk_recommendation(self, rating: str) -> str:
        """Get recommendation based on risk rating."""
        recommendations = {
            'Very High Risk': 'High caution advised. Consider diversification or position sizing.',
            'High Risk': 'Use appropriate position sizing. Consider hedging strategies.',
            'Medium Risk': 'Balanced risk-reward. Standard portfolio allocation suitable.',
            'Low Risk': 'Relatively safe. Can consider increasing allocation.',
            'Very Low Risk': 'Conservative play. Suitable for risk-averse investors.'
        }
        return recommendations.get(rating, 'Monitor closely.')
