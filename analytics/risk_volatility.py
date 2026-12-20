"""
Risk & Volatility Analysis Module
Calculates comprehensive risk metrics: Volatility, Sharpe Ratio, Drawdown, Risk Classification
"""

import math
import pandas as pd
import numpy as np
from typing import Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _clean_returns(prices: pd.Series) -> pd.Series:
    """Compute finite daily percentage returns with NaN/inf removed."""
    return prices.astype(float).pct_change().replace([np.inf, -np.inf], np.nan).dropna()


def _finite_round(value, ndigits: int = 2) -> Optional[float]:
    """Round value only when finite; return None instead of NaN/Inf."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return round(num, ndigits)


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
        """
        returns = _clean_returns(self.df['Close'])
        if len(returns) < 2:
            return {
                'daily_volatility': None,
                'annual_volatility': None,
                'volatility_trend': 'unknown',
                'risk_classification': 'Insufficient Data',
                'percentile_rank': None,
            }

        if len(returns) >= period:
            rolling_vol = returns.rolling(window=period).std().dropna()
            current_vol = float(rolling_vol.iloc[-1])
            avg_vol_90d = float(rolling_vol.tail(90).mean()) if len(rolling_vol) >= 2 else current_vol
        else:
            current_vol = float(returns.std())
            avg_vol_90d = current_vol

        if not math.isfinite(current_vol):
            return {
                'daily_volatility': None,
                'annual_volatility': None,
                'volatility_trend': 'unknown',
                'risk_classification': 'Insufficient Data',
                'percentile_rank': None,
            }

        annual_vol = current_vol * np.sqrt(252)
        if not math.isfinite(avg_vol_90d):
            vol_trend = 'unknown'
        elif current_vol > avg_vol_90d:
            vol_trend = 'increasing'
        else:
            vol_trend = 'decreasing'

        if annual_vol < 0.15:
            classification = 'Low'
        elif annual_vol < 0.30:
            classification = 'Medium'
        else:
            classification = 'High'

        return {
            'daily_volatility': _finite_round(current_vol * 100, 2),
            'annual_volatility': _finite_round(annual_vol * 100, 2),
            'volatility_trend': vol_trend,
            'risk_classification': classification,
            'percentile_rank': self._get_volatility_percentile(annual_vol),
        }

    def calculate_max_drawdown(self) -> Dict:
        """
        Calculate maximum drawdown from peak with accurate peak-level recovery.
        """
        returns = _clean_returns(self.df['Close'])
        if returns.empty:
            return {
                'max_drawdown': None,
                'current_drawdown': None,
                'drawdown_date': None,
                'recovery_days': None,
                'recovered': None,
                'drawdown_severity': 'Insufficient Data',
            }

        cumulative_returns = (1 + returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max

        max_dd = float(drawdown.min())
        max_dd_idx = drawdown.idxmin()
        current_dd = float(drawdown.iloc[-1])

        recovery_days = None
        recovered = True
        if max_dd < 0:
            peak_level = float(running_max.loc[max_dd_idx])
            after_dd = cumulative_returns.loc[max_dd_idx:]
            recovery_points = after_dd >= peak_level
            if recovery_points.any():
                recovery_idx = recovery_points.idxmax()
                if hasattr(recovery_idx, 'date') and hasattr(max_dd_idx, 'date'):
                    recovery_days = int((recovery_idx - max_dd_idx).days)
                else:
                    recovery_days = int(after_dd.index.get_loc(recovery_idx))
                recovered = True
            else:
                recovered = False

        dd_date = str(max_dd_idx.date()) if hasattr(max_dd_idx, 'date') else str(max_dd_idx)

        return {
            'max_drawdown': _finite_round(max_dd * 100, 2),
            'current_drawdown': _finite_round(current_dd * 100, 2),
            'drawdown_date': dd_date,
            'recovery_days': recovery_days,
            'recovered': recovered,
            'drawdown_severity': self._classify_drawdown_severity(max_dd),
        }

    def calculate_sharpe_ratio(self, period: int = 252) -> Dict:
        """
        Calculate Sharpe Ratio: (Return - Risk-free Rate) / Volatility
        """
        returns = _clean_returns(self.df['Close'])
        if len(returns) < 2:
            return {
                'sharpe_ratio': None,
                'annualized_return': None,
                'excess_return': None,
                'annualized_volatility': None,
                'risk_rating': 'Insufficient Data',
            }

        annualized_return = float(returns.mean() * period)
        annualized_vol = float(returns.std() * np.sqrt(period))
        excess_return = annualized_return - self.RISK_FREE_RATE

        if not math.isfinite(annualized_vol) or annualized_vol == 0:
            return {
                'sharpe_ratio': None,
                'annualized_return': _finite_round(annualized_return * 100, 2),
                'excess_return': _finite_round(excess_return * 100, 2),
                'annualized_volatility': _finite_round(annualized_vol * 100, 2),
                'risk_rating': 'Insufficient Data',
            }

        sharpe = excess_return / annualized_vol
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
            'sharpe_ratio': _finite_round(sharpe, 3),
            'annualized_return': _finite_round(annualized_return * 100, 2),
            'excess_return': _finite_round(excess_return * 100, 2),
            'annualized_volatility': _finite_round(annualized_vol * 100, 2),
            'risk_rating': risk_rating,
        }

    def calculate_stability_score(self) -> Dict:
        """
        Calculate stability score (0-100, higher is more stable).
        """
        returns = _clean_returns(self.df['Close'])
        if len(returns) < 2:
            return {
                'stability_score': None,
                'stability_level': 'Insufficient Data',
                'score_components': {
                    'volatility_consistency': None,
                    'return_stability': None,
                    'drawdown_frequency': None,
                    'trend_stability': None,
                },
            }

        # Component 1: Volatility consistency (40%)
        vol_30d = float(returns.tail(30).std())
        vol_all = float(returns.std())
        if math.isfinite(vol_all) and vol_all > 0 and math.isfinite(vol_30d):
            vol_consistency = max(0.0, 1.0 - abs(vol_30d - vol_all) / vol_all)
        else:
            vol_consistency = 1.0 if vol_all == 0 else 0.0
        vol_score = vol_consistency * 40.0

        # Component 2: Low daily return dispersion (30%)
        if math.isfinite(vol_all):
            return_stability = max(0.0, 1.0 - (vol_all / 0.04))
        else:
            return_stability = 0.0
        return_score = return_stability * 30.0

        # Component 3: Low frequency of sharp down days >2% (20%)
        sharp_drop_freq = float((returns < -0.02).mean())
        drawdown_score = max(0.0, 1.0 - sharp_drop_freq * 5.0) * 20.0

        # Component 4: Proximity to 50-day SMA (10%) — closer to trend = more stable
        sma_window = min(50, len(self.df['Close']))
        sma_current = float(self.df['Close'].astype(float).rolling(sma_window).mean().iloc[-1])
        current_price = float(self.df['Close'].iloc[-1])
        if math.isfinite(sma_current) and sma_current > 0 and math.isfinite(current_price):
            deviation = min(1.0, abs(current_price - sma_current) / sma_current)
            trend_score = (1.0 - deviation) * 10.0
        else:
            trend_score = 0.0

        total_score = max(0.0, min(100.0, vol_score + return_score + drawdown_score + trend_score))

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
            'stability_score': _finite_round(total_score, 1),
            'stability_level': level,
            'score_components': {
                'volatility_consistency': _finite_round(vol_score, 1),
                'return_stability': _finite_round(return_score, 1),
                'drawdown_frequency': _finite_round(drawdown_score, 1),
                'trend_stability': _finite_round(trend_score, 1),
            },
        }

    def calculate_var_cvar(self, confidence_level: float = 0.95) -> Dict:
        """
        Calculate historical Value at Risk (VaR) and Conditional VaR (Expected Shortfall).
        """
        if not (0.5 < confidence_level < 1.0):
            raise ValueError("confidence_level must be between 0.5 and 1.0")

        returns = _clean_returns(self.df['Close'])
        if returns.empty:
            return {
                'confidence_level': confidence_level,
                'var': None,
                'cvar': None,
                'var_95': None,
                'cvar_95': None,
                'interpretation': 'Insufficient price history to calculate Value at Risk.',
            }

        var = float(np.percentile(returns.to_numpy(dtype=float), (1 - confidence_level) * 100))
        tail_returns = returns[returns <= var]
        cvar = float(tail_returns.mean()) if not tail_returns.empty else var

        var_pct = _finite_round(var * 100, 2)
        cvar_pct = _finite_round(cvar * 100, 2)

        interpretation = (
            f"At {confidence_level*100:.0f}% confidence, historical daily loss threshold (VaR) is {var_pct:.2f}%. "
            f"Average loss on the worst {(1-confidence_level)*100:.1f}% of days (CVaR) is {cvar_pct:.2f}%."
            if var_pct is not None and cvar_pct is not None
            else 'Insufficient valid return data to calculate Value at Risk.'
        )

        # Keep var_95/cvar_95 populated only for 95% confidence (or alias when caller uses default)
        result = {
            'confidence_level': confidence_level,
            'var': var_pct,
            'cvar': cvar_pct,
            'var_95': var_pct if abs(confidence_level - 0.95) < 1e-6 else None,
            'cvar_95': cvar_pct if abs(confidence_level - 0.95) < 1e-6 else None,
            'interpretation': interpretation,
        }
        return result

    def generate_risk_report(self) -> Dict:
        """Generate comprehensive risk analysis report."""
        volatility = self.calculate_volatility()
        drawdown = self.calculate_max_drawdown()
        sharpe_ratio = self.calculate_sharpe_ratio()
        stability = self.calculate_stability_score()
        var_analysis = self.calculate_var_cvar()

        return {
            'volatility': volatility,
            'drawdown': drawdown,
            'sharpe_ratio': sharpe_ratio,
            'stability': stability,
            'var_analysis': var_analysis,
            'overall_risk_rating': self._generate_overall_rating(volatility, drawdown, sharpe_ratio),
        }

    def _classify_drawdown_severity(self, max_dd: float) -> str:
        """Classify drawdown severity."""
        if not math.isfinite(max_dd):
            return 'Insufficient Data'
        abs_dd = abs(max_dd)
        if abs_dd < 0.10:
            return 'Mild'
        elif abs_dd < 0.20:
            return 'Moderate'
        elif abs_dd < 0.30:
            return 'Severe'
        else:
            return 'Critical'

    def _get_volatility_percentile(self, volatility: float) -> Optional[int]:
        """Get rough annualized volatility benchmark bucket."""
        if not math.isfinite(volatility):
            return None
        if volatility < 0.10:
            return 25
        elif volatility < 0.20:
            return 50
        elif volatility < 0.35:
            return 75
        else:
            return 90

    def _generate_overall_rating(
        self,
        volatility: Optional[Dict] = None,
        drawdown: Optional[Dict] = None,
        sharpe_ratio: Optional[Dict] = None,
    ) -> Dict:
        """
        Generate overall risk rating (higher safety score = lower risk).
        """
        vol_label = (volatility or self.calculate_volatility()).get('risk_classification')
        dd_label = (drawdown or self.calculate_max_drawdown()).get('drawdown_severity')
        sharpe_label = (sharpe_ratio or self.calculate_sharpe_ratio()).get('risk_rating')

        safety_scores = {
            # Volatility (higher = safer / lower risk)
            'Low': 5,
            'Medium': 3,
            'High': 1,
            # Drawdown severity (higher = safer / lower risk)
            'Mild': 5,
            'Moderate': 3,
            'Severe': 2,
            'Critical': 1,
            # Risk-adjusted return
            'Excellent': 5,
            'Good': 4,
            'Average': 3,
            'Below Average': 2,
            'Poor': 1,
        }

        component_scores = [
            safety_scores[label]
            for label in (vol_label, dd_label, sharpe_label)
            if label in safety_scores
        ]

        if not component_scores:
            overall = 'Insufficient Data'
            return {
                'rating': overall,
                'safety_score': None,
                'recommendation': 'More historical price data is required to rate risk.',
            }

        score = sum(component_scores) / len(component_scores)

        if score < 1.8:
            overall = 'Very High Risk'
        elif score < 2.6:
            overall = 'High Risk'
        elif score < 3.6:
            overall = 'Medium Risk'
        elif score < 4.5:
            overall = 'Low Risk'
        else:
            overall = 'Very Low Risk'

        return {
            'rating': overall,
            'safety_score': _finite_round(score, 2),
            'recommendation': self._get_risk_recommendation(overall),
        }

    def _get_risk_recommendation(self, rating: str) -> str:
        """Get recommendation based on risk rating."""
        recommendations = {
            'Very High Risk': 'High caution advised. Consider diversification or position sizing.',
            'High Risk': 'Use appropriate position sizing. Consider hedging strategies.',
            'Medium Risk': 'Balanced risk-reward. Standard portfolio allocation suitable.',
            'Low Risk': 'Relatively safe. Can consider increasing allocation.',
            'Very Low Risk': 'Conservative play. Suitable for risk-averse investors.',
        }
        return recommendations.get(rating, 'Monitor closely.')
