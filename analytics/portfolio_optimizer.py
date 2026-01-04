"""
Portfolio Optimization Engine
Modern Portfolio Theory (MPT) - Optimize allocation to maximize return and minimize risk
"""

import pandas as pd
import numpy as np
from scipy.optimize import minimize
from typing import Dict, List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PortfolioOptimizer:
    """Modern Portfolio Theory based optimization."""
    
    def __init__(self, prices_dict: Dict[str, pd.Series], risk_free_rate: float = 0.06):
        """
        Args:
            prices_dict: Dictionary of {symbol: price_series}
            risk_free_rate: Annual risk-free rate (default 6%)
        """
        self.prices_dict = prices_dict
        self.risk_free_rate = risk_free_rate
        self.symbols = list(prices_dict.keys())
        self.returns_df = self._calculate_returns()
        self.cov_matrix = self.returns_df.cov() * 252  # Annualized
        self.mean_returns = self.returns_df.mean() * 252  # Annualized
        
    def _calculate_returns(self) -> pd.DataFrame:
        """Calculate daily returns for all stocks."""
        returns = {}
        for symbol, prices in self.prices_dict.items():
            returns[symbol] = prices.pct_change()
        return pd.DataFrame(returns).dropna()
    
    def _portfolio_stats(self, weights: np.ndarray) -> Tuple[float, float, float]:
        """
        Calculate portfolio return, volatility, and Sharpe ratio.
        
        Returns:
            (annual_return, annual_volatility, sharpe_ratio)
        """
        returns = np.dot(weights, self.mean_returns)
        volatility = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        sharpe = (returns - self.risk_free_rate) / volatility if volatility > 0 else 0
        return returns, volatility, sharpe
    
    def _negative_sharpe(self, weights: np.ndarray) -> float:
        """Negative Sharpe for minimization."""
        return -self._portfolio_stats(weights)[2]
    
    def _portfolio_volatility(self, weights: np.ndarray) -> float:
        """Portfolio volatility for minimization."""
        return self._portfolio_stats(weights)[1]
    
    def optimize_max_sharpe(self) -> Dict:
        """
        Optimize for maximum Sharpe ratio (best risk-adjusted returns).
        
        Returns:
            {
                'weights': dict,
                'return': float,
                'volatility': float,
                'sharpe_ratio': float
            }
        """
        n = len(self.symbols)
        
        # Constraints: weights sum to 1
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        
        # Bounds: 0 <= weight <= 1
        bounds = tuple((0, 1) for _ in range(n))
        
        # Initial guess: equal weights
        init_guess = np.array([1/n] * n)
        
        # Optimize
        result = minimize(
            self._negative_sharpe,
            init_guess,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-9}
        )
        
        opt_weights = result.x
        ret, vol, sharpe = self._portfolio_stats(opt_weights)
        
        return {
            'weights': {sym: round(w * 100, 2) for sym, w in zip(self.symbols, opt_weights)},
            'annual_return': round(ret * 100, 2),
            'annual_volatility': round(vol * 100, 2),
            'sharpe_ratio': round(sharpe, 3),
            'strategy': 'Maximum Sharpe Ratio'
        }
    
    def optimize_min_volatility(self) -> Dict:
        """
        Optimize for minimum volatility (most conservative).
        
        Returns:
            {
                'weights': dict,
                'return': float,
                'volatility': float,
                'sharpe_ratio': float
            }
        """
        n = len(self.symbols)
        
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(n))
        init_guess = np.array([1/n] * n)
        
        result = minimize(
            self._portfolio_volatility,
            init_guess,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-9}
        )
        
        opt_weights = result.x
        ret, vol, sharpe = self._portfolio_stats(opt_weights)
        
        return {
            'weights': {sym: round(w * 100, 2) for sym, w in zip(self.symbols, opt_weights)},
            'annual_return': round(ret * 100, 2),
            'annual_volatility': round(vol * 100, 2),
            'sharpe_ratio': round(sharpe, 3),
            'strategy': 'Minimum Volatility'
        }
    
    def optimize_target_return(self, target_return: float) -> Dict:
        """
        Optimize for target return with minimum volatility.
        
        Args:
            target_return: Target annual return (e.g., 0.12 for 12%)
        
        Returns:
            Portfolio with minimum volatility achieving target return
        """
        n = len(self.symbols)
        
        constraints = (
            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
            {'type': 'eq', 'fun': lambda x: np.dot(x, self.mean_returns) - target_return}
        )
        bounds = tuple((0, 1) for _ in range(n))
        init_guess = np.array([1/n] * n)
        
        result = minimize(
            self._portfolio_volatility,
            init_guess,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-9}
        )
        
        if result.success:
            opt_weights = result.x
            ret, vol, sharpe = self._portfolio_stats(opt_weights)
            
            return {
                'weights': {sym: round(w * 100, 2) for sym, w in zip(self.symbols, opt_weights)},
                'annual_return': round(ret * 100, 2),
                'annual_volatility': round(vol * 100, 2),
                'sharpe_ratio': round(sharpe, 3),
                'strategy': f'Target Return: {target_return*100:.1f}%',
                'achievable': True
            }
        else:
            return {
                'error': f'Target return {target_return*100:.1f}% not achievable with this portfolio',
                'achievable': False,
                'max_possible_return': round(self.mean_returns.max() * 100, 2)
            }
    
    def generate_efficient_frontier(self, num_portfolios: int = 100) -> Dict:
        """
        Generate efficient frontier for visualization.
        
        Args:
            num_portfolios: Number of portfolio points to generate
        
        Returns:
            {
                'frontier_points': list of (volatility, return) tuples,
                'max_sharpe': dict with optimal point,
                'min_vol': dict with minimum volatility point
            }
        """
        n = len(self.symbols)
        results = np.zeros((3, num_portfolios))
        
        for i in range(num_portfolios):
            # Generate random weights
            weights = np.random.random(n)
            weights /= np.sum(weights)
            
            ret, vol, sharpe = self._portfolio_stats(weights)
            results[0, i] = vol
            results[1, i] = ret
            results[2, i] = sharpe
        
        frontier_df = pd.DataFrame({
            'volatility': results[0],
            'return': results[1],
            'sharpe': results[2]
        })
        
        # Find max Sharpe and min volatility
        max_sharpe_idx = frontier_df['sharpe'].idxmax()
        min_vol_idx = frontier_df['volatility'].idxmin()
        
        return {
            'frontier_points': [
                {'volatility': round(float(v), 4), 'return': round(float(r), 4)}
                for v, r in zip(frontier_df['volatility'], frontier_df['return'])
            ],
            'max_sharpe_point': {
                'volatility': round(float(frontier_df.loc[max_sharpe_idx, 'volatility']), 4),
                'return': round(float(frontier_df.loc[max_sharpe_idx, 'return']), 4),
                'sharpe': round(float(frontier_df.loc[max_sharpe_idx, 'sharpe']), 3)
            },
            'min_vol_point': {
                'volatility': round(float(frontier_df.loc[min_vol_idx, 'volatility']), 4),
                'return': round(float(frontier_df.loc[min_vol_idx, 'return']), 4),
                'sharpe': round(float(frontier_df.loc[min_vol_idx, 'sharpe']), 3)
            }
        }
    
    def optimize_by_risk_tolerance(self, risk_tolerance: str) -> Dict:
        """
        Get recommended allocation based on risk tolerance.
        
        Args:
            risk_tolerance: 'low', 'medium', 'high'
        
        Returns:
            Optimized portfolio recommendation
        """
        if risk_tolerance.lower() == 'low':
            return self.optimize_min_volatility()
        elif risk_tolerance.lower() == 'high':
            return self.optimize_max_sharpe()
        else:  # medium
            # Target 70% of max Sharpe return with reduced volatility
            max_sharpe = self.optimize_max_sharpe()
            target_return = (max_sharpe['annual_return'] / 100) * 0.7
            return self.optimize_target_return(target_return)
    
    def get_correlation_matrix(self) -> pd.DataFrame:
        """Get correlation matrix between stocks."""
        daily_returns = self.returns_df
        return daily_returns.corr()
    
    def generate_optimization_report(self, capital: float = 100000) -> Dict:
        """
        Generate comprehensive optimization report.
        
        Args:
            capital: Total investment capital
        
        Returns:
            Complete optimization analysis
        """
        max_sharpe = self.optimize_max_sharpe()
        min_vol = self.optimize_min_volatility()
        frontier = self.generate_efficient_frontier()
        correlation = self.get_correlation_matrix()
        
        return {
            'max_sharpe_portfolio': {
                **max_sharpe,
                'allocation_rupees': {
                    sym: round(w / 100 * capital, 0)
                    for sym, w in max_sharpe['weights'].items()
                }
            },
            'min_volatility_portfolio': {
                **min_vol,
                'allocation_rupees': {
                    sym: round(w / 100 * capital, 0)
                    for sym, w in min_vol['weights'].items()
                }
            },
            'efficient_frontier': frontier,
            'correlation_matrix': correlation.to_dict(),
            'individual_stats': {
                sym: {
                    'annual_return': round(self.mean_returns[sym] * 100, 2),
                    'annual_volatility': round(np.sqrt(self.cov_matrix.loc[sym, sym]) * 100, 2)
                }
                for sym in self.symbols
            },
            'recommendations': self._generate_recommendations(max_sharpe, min_vol)
        }
    
    def _generate_recommendations(self, max_sharpe: Dict, min_vol: Dict) -> List[str]:
        """Generate recommendations based on optimization results."""
        recommendations = []
        
        # Check correlation
        corr_matrix = self.get_correlation_matrix()
        high_corr_pairs = []
        for i, sym1 in enumerate(self.symbols):
            for sym2 in self.symbols[i+1:]:
                if corr_matrix.loc[sym1, sym2] > 0.8:
                    high_corr_pairs.append((sym1, sym2))
        
        if high_corr_pairs:
            recommendations.append(f"⚠️ High correlation detected between: {high_corr_pairs}. "
                                 "Consider reducing overlap for better diversification.")
        
        sharpe_diff = max_sharpe['sharpe_ratio'] - min_vol['sharpe_ratio']
        if sharpe_diff > 0.2:
            recommendations.append(f"✅ Max Sharpe portfolio offers {sharpe_diff:.2f} better risk-adjusted returns "
                                 "than minimum volatility portfolio.")
        
        # Return expectation
        expected_return = max_sharpe['annual_return']
        if expected_return > 15:
            recommendations.append(f"⚡ Aggressive portfolio targeting {expected_return:.1f}% annual return. "
                                 "Suitable for long-term investors with high risk tolerance.")
        elif expected_return < 8:
            recommendations.append(f"🛡️ Conservative portfolio targeting {expected_return:.1f}% annual return. "
                                 "Suitable for risk-averse investors.")
        else:
            recommendations.append(f"⚖️ Balanced portfolio targeting {expected_return:.1f}% annual return. "
                                 "Suitable for moderate risk investors.")
        
        recommendations.append("💡 Rebalance quarterly to maintain optimal allocation.")
        
        return recommendations
