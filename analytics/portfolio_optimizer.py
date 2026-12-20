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
        if not prices_dict or len(prices_dict) < 2:
            raise ValueError("PortfolioOptimizer requires at least 2 assets")

        self.prices_dict = prices_dict
        self.risk_free_rate = float(risk_free_rate)
        self.symbols = list(prices_dict.keys())
        self.returns_df = self._calculate_returns()
        if self.returns_df.empty or len(self.returns_df) < 20:
            raise ValueError(
                f"Insufficient aligned return history for optimization (got {len(self.returns_df)} common rows, need >= 20)"
            )
        self.aligned_data_points = len(self.returns_df)
        self.cov_matrix = self.returns_df.cov() * 252  # Annualized
        self.mean_returns = self.returns_df.mean() * 252  # Annualized

    def _calculate_returns(self) -> pd.DataFrame:
        """Calculate aligned daily returns for all stocks."""
        price_df = pd.DataFrame({
            symbol: pd.to_numeric(prices, errors='coerce')
            for symbol, prices in self.prices_dict.items()
        })
        # Normalize timezone-aware indices to dates if needed so NSE/BSE calendars align cleanly
        if hasattr(price_df.index, 'tz') and price_df.index.tz is not None:
            price_df.index = price_df.index.tz_convert('UTC').normalize()
        returns_df = price_df.sort_index().pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        return returns_df

    def _portfolio_stats(self, weights: np.ndarray) -> Tuple[float, float, float]:
        """
        Calculate portfolio return, volatility, and Sharpe ratio.

        Returns:
            (annual_return, annual_volatility, sharpe_ratio)
        """
        w = np.asarray(weights, dtype=float)
        returns = float(np.dot(w, self.mean_returns.values))
        var = float(np.dot(w.T, np.dot(self.cov_matrix.values, w)))
        volatility = float(np.sqrt(max(0.0, var)))
        sharpe = (returns - self.risk_free_rate) / volatility if volatility > 1e-12 else 0.0
        return returns, volatility, sharpe

    def _normalize_weights(self, weights: np.ndarray) -> np.ndarray:
        w = np.clip(np.asarray(weights, dtype=float), 0.0, 1.0)
        total = float(np.sum(w))
        if total <= 0:
            return np.full(len(self.symbols), 1.0 / len(self.symbols))
        return w / total

    def _negative_sharpe(self, weights: np.ndarray) -> float:
        """Negative Sharpe for minimization."""
        return -self._portfolio_stats(weights)[2]

    def _portfolio_volatility(self, weights: np.ndarray) -> float:
        """Portfolio volatility for minimization."""
        return self._portfolio_stats(weights)[1]

    def optimize_max_sharpe(self) -> Dict:
        """Optimize for maximum Sharpe ratio (deterministic multi-start SLSQP)."""
        n = len(self.symbols)
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0},)
        bounds = tuple((0.0, 1.0) for _ in range(n))

        starts = [np.full(n, 1.0 / n)]
        for i in range(n):
            v = np.zeros(n)
            v[i] = 1.0
            starts.append(v)

        best_result = None
        best_sharpe = -np.inf
        for init_guess in starts:
            result = minimize(
                self._negative_sharpe,
                init_guess,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'ftol': 1e-10, 'maxiter': 500}
            )
            if result.success:
                w = self._normalize_weights(result.x)
                _, _, sharpe = self._portfolio_stats(w)
                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_result = w

        if best_result is None:
            raise RuntimeError("SLSQP failed to converge for maximum Sharpe optimization")

        ret, vol, sharpe = self._portfolio_stats(best_result)
        return {
            'weights': {sym: round(float(w) * 100, 2) for sym, w in zip(self.symbols, best_result)},
            'annual_return': round(ret * 100, 2),
            'annual_volatility': round(vol * 100, 2),
            'sharpe_ratio': round(sharpe, 3),
            'strategy': 'Maximum Sharpe Ratio',
            'converged': True,
        }

    def optimize_min_volatility(self) -> Dict:
        """Optimize for minimum volatility (SLSQP)."""
        n = len(self.symbols)
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0},)
        bounds = tuple((0.0, 1.0) for _ in range(n))
        init_guess = np.full(n, 1.0 / n)

        result = minimize(
            self._portfolio_volatility,
            init_guess,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-10, 'maxiter': 500}
        )

        if not result.success:
            raise RuntimeError(f"SLSQP failed to converge for minimum volatility optimization: {result.message}")

        opt_weights = self._normalize_weights(result.x)
        ret, vol, sharpe = self._portfolio_stats(opt_weights)
        return {
            'weights': {sym: round(float(w) * 100, 2) for sym, w in zip(self.symbols, opt_weights)},
            'annual_return': round(ret * 100, 2),
            'annual_volatility': round(vol * 100, 2),
            'sharpe_ratio': round(sharpe, 3),
            'strategy': 'Minimum Volatility',
            'converged': True,
        }

    def optimize_target_return(self, target_return: float) -> Dict:
        """Optimize for target return with minimum volatility (long-only)."""
        n = len(self.symbols)
        min_possible = float(self.mean_returns.min())
        max_possible = float(self.mean_returns.max())

        if target_return < min_possible - 1e-8 or target_return > max_possible + 1e-8:
            return {
                'error': f'Target return {target_return*100:.2f}% outside feasible range [{min_possible*100:.2f}%, {max_possible*100:.2f}%]',
                'achievable': False,
                'min_possible_return': round(min_possible * 100, 2),
                'max_possible_return': round(max_possible * 100, 2),
            }

        constraints = (
            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0},
            {'type': 'eq', 'fun': lambda x: np.dot(x, self.mean_returns.values) - target_return},
        )
        bounds = tuple((0.0, 1.0) for _ in range(n))
        init_guess = np.full(n, 1.0 / n)

        result = minimize(
            self._portfolio_volatility,
            init_guess,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-10, 'maxiter': 500}
        )

        if result.success:
            opt_weights = self._normalize_weights(result.x)
            ret, vol, sharpe = self._portfolio_stats(opt_weights)
            return {
                'weights': {sym: round(float(w) * 100, 2) for sym, w in zip(self.symbols, opt_weights)},
                'annual_return': round(ret * 100, 2),
                'annual_volatility': round(vol * 100, 2),
                'sharpe_ratio': round(sharpe, 3),
                'strategy': f'Target Return: {target_return*100:.1f}%',
                'achievable': True,
                'converged': True,
            }

        return {
            'error': f'Target return {target_return*100:.1f}% did not converge with this portfolio',
            'achievable': False,
            'min_possible_return': round(min_possible * 100, 2),
            'max_possible_return': round(max_possible * 100, 2),
        }

    def generate_efficient_frontier(self, num_portfolios: int = 30) -> Dict:
        """
        Compute the mathematically valid Markowitz efficient frontier via deterministic
        SLSQP minimum-volatility solves across target returns in [min_vol_return, max_return].
        """
        n_points = max(5, int(num_portfolios))
        min_vol = self.optimize_min_volatility()
        max_sharpe = self.optimize_max_sharpe()

        min_vol_ret = float(min_vol['annual_return']) / 100.0
        max_ret = float(self.mean_returns.max())
        n = len(self.symbols)
        bounds = tuple((0.0, 1.0) for _ in range(n))

        raw_points: List[Dict] = []
        if max_ret <= min_vol_ret + 1e-7:
            target_returns = np.array([min_vol_ret])
        else:
            target_returns = np.linspace(min_vol_ret, max_ret, n_points)

        prev_weights = np.array([min_vol['weights'][s] / 100.0 for s in self.symbols], dtype=float)
        for target in target_returns:
            constraints = (
                {'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0},
                {'type': 'eq', 'fun': lambda x, t=target: np.dot(x, self.mean_returns.values) - t},
            )
            res = minimize(
                self._portfolio_volatility,
                prev_weights,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'ftol': 1e-10, 'maxiter': 500}
            )
            if res.success:
                w = self._normalize_weights(res.x)
                prev_weights = w
                ret, vol, sharpe = self._portfolio_stats(w)
                raw_points.append({
                    'volatility': round(float(vol), 6),
                    'return': round(float(ret), 6),
                    'sharpe': round(float(sharpe), 4),
                    'weights': {sym: round(float(wt) * 100, 2) for sym, wt in zip(self.symbols, w)},
                })

        # Ensure exact min-vol endpoint is included and filter strictly non-dominated Pareto points
        raw_points.sort(key=lambda p: (p['volatility'], -p['return']))
        pareto_points: List[Dict] = []
        best_ret_so_far = -np.inf
        for pt in raw_points:
            if pt['return'] >= best_ret_so_far - 1e-6:
                if pareto_points and abs(pt['volatility'] - pareto_points[-1]['volatility']) < 1e-6:
                    if pt['return'] > pareto_points[-1]['return']:
                        pareto_points[-1] = pt
                        best_ret_so_far = pt['return']
                elif pt['return'] > best_ret_so_far + 1e-6 or not pareto_points:
                    pareto_points.append(pt)
                    best_ret_so_far = pt['return']

        return {
            'method': 'SLSQP minimum-volatility frontier (long-only, Pareto optimal)',
            'frontier_points': [
                {'volatility': round(p['volatility'], 4), 'return': round(p['return'], 4), 'sharpe': round(p['sharpe'], 3)}
                for p in pareto_points
            ],
            'max_sharpe_point': {
                'volatility': round(max_sharpe['annual_volatility'] / 100.0, 4),
                'return': round(max_sharpe['annual_return'] / 100.0, 4),
                'sharpe': max_sharpe['sharpe_ratio'],
            },
            'min_vol_point': {
                'volatility': round(min_vol['annual_volatility'] / 100.0, 4),
                'return': round(min_vol['annual_return'] / 100.0, 4),
                'sharpe': min_vol['sharpe_ratio'],
            }
        }

    def optimize_by_risk_tolerance(self, risk_tolerance: str) -> Dict:
        """
        Get recommended allocation based on risk tolerance.
        'medium' targets the midpoint between min-vol and max-sharpe return
        so it remains feasible even when historical returns are negative.
        """
        rt = risk_tolerance.lower()
        if rt == 'low':
            return self.optimize_min_volatility()
        elif rt == 'high':
            return self.optimize_max_sharpe()
        else:  # medium
            min_vol = self.optimize_min_volatility()
            max_sharpe = self.optimize_max_sharpe()
            min_ret = float(min_vol['annual_return']) / 100.0
            max_sh_ret = float(max_sharpe['annual_return']) / 100.0
            if max_sh_ret <= min_ret + 1e-5:
                out = min_vol.copy()
                out['strategy'] = 'Balanced (Minimum Volatility fallback — no higher-return efficient point)'
                out['achievable'] = True
                return out
            target_return = 0.5 * (min_ret + max_sh_ret)
            res = self.optimize_target_return(target_return)
            if not res.get('achievable'):
                fallback = min_vol.copy()
                fallback['strategy'] = 'Balanced (Minimum Volatility fallback)'
                fallback['achievable'] = True
                return fallback
            return res

    def get_correlation_matrix(self) -> pd.DataFrame:
        """Get correlation matrix between stocks."""
        return self.returns_df.corr().fillna(0.0)

    def generate_optimization_report(self, capital: float = 100000) -> Dict:
        """Generate comprehensive optimization report."""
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
            'aligned_data_points': self.aligned_data_points,
            'individual_stats': {
                sym: {
                    'annual_return': round(float(self.mean_returns[sym]) * 100, 2),
                    'annual_volatility': round(float(np.sqrt(max(0.0, self.cov_matrix.loc[sym, sym]))) * 100, 2)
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
