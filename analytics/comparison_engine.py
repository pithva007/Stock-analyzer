"""
Stock Comparison Dashboard Engine
Compare 2-4 stocks on fundamentals, growth metrics, risk metrics, and predicted returns
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _safe_float(value) -> Optional[float]:
    """Convert value to a finite float, returning None for None/NaN/inf."""
    if value is None:
        return None
    try:
        f = float(value)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _safe_round(value, ndigits: int = 2) -> Optional[float]:
    f = _safe_float(value)
    return round(f, ndigits) if f is not None else None


def _extract_dividend_yield_pct(info: Dict, current_price: Optional[float] = None) -> Optional[float]:
    """
    Extract dividend yield in percentage points accurately.
    Prefer dividendRate / price * 100; fall back to yfinance's dividendYield
    (already in percentage points in yfinance 1.5.1, e.g. 0.48 means 0.48%).
    """
    div_rate = _safe_float(info.get('dividendRate'))
    price = _safe_float(current_price)
    if price is None or price <= 0:
        price = _safe_float(info.get('currentPrice')) or _safe_float(info.get('regularMarketPrice'))
    if div_rate is not None and div_rate >= 0 and price is not None and price > 0:
        return round((div_rate / price) * 100.0, 2)

    raw_yield = _safe_float(info.get('dividendYield'))
    if raw_yield is None or raw_yield < 0:
        return None
    return round(raw_yield, 2)


class StockComparator:
    """Compare multiple stocks comprehensively."""

    def __init__(self, stocks_data: Dict[str, Dict]):
        """
        Args:
            stocks_data: {
                'symbol': {
                    'price': float,
                    'info': yfinance.info dict,
                    'historical': DataFrame with OHLCV,
                    'fundamentals': dict with P/E, ROE, etc.
                }
            }
        """
        self.stocks_data = stocks_data
        self.symbols = list(stocks_data.keys())

    def compare_fundamentals(self) -> Dict:
        """Compare fundamental metrics across stocks, handling None values cleanly."""
        fundamentals = {
            'P/E Ratio': {},
            'P/B Ratio': {},
            'ROE': {},
            'ROA': {},
            'Debt-to-Equity': {},
            'Dividend Yield': {},
            'Current Ratio': {},
        }

        for symbol, data in self.stocks_data.items():
            info = data.get('info') or {}
            price = _safe_float(data.get('price'))

            pe = _safe_float(info.get('trailingPE'))
            if pe is None:
                pe = _safe_float(info.get('forwardPE'))
            pb = _safe_float(info.get('priceToBook'))
            roe = _safe_float(info.get('returnOnEquity'))
            roa = _safe_float(info.get('returnOnAssets'))
            dte = _safe_float(info.get('debtToEquity'))
            cr = _safe_float(info.get('currentRatio'))

            fundamentals['P/E Ratio'][symbol] = round(pe, 2) if pe is not None else None
            fundamentals['P/B Ratio'][symbol] = round(pb, 2) if pb is not None else None
            fundamentals['ROE'][symbol] = round(roe * 100, 2) if roe is not None else None
            fundamentals['ROA'][symbol] = round(roa * 100, 2) if roa is not None else None
            fundamentals['Debt-to-Equity'][symbol] = round(dte, 2) if dte is not None else None
            fundamentals['Dividend Yield'][symbol] = _extract_dividend_yield_pct(info, price)
            fundamentals['Current Ratio'][symbol] = round(cr, 2) if cr is not None else None

        # Find rankings using valid positive values where applicable
        rankings = {}
        for metric, values in fundamentals.items():
            if metric in ['P/E Ratio', 'P/B Ratio']:
                valid_values = {k: v for k, v in values.items() if v is not None and v > 0}
                if valid_values:
                    rankings[metric] = {
                        'best': min(valid_values, key=valid_values.get),
                        'worst': max(valid_values, key=valid_values.get)
                    }
            elif metric == 'Debt-to-Equity':
                valid_values = {k: v for k, v in values.items() if v is not None and v >= 0}
                if valid_values:
                    rankings[metric] = {
                        'best': min(valid_values, key=valid_values.get),
                        'worst': max(valid_values, key=valid_values.get)
                    }
            else:
                valid_values = {k: v for k, v in values.items() if v is not None}
                if valid_values:
                    rankings[metric] = {
                        'best': max(valid_values, key=valid_values.get),
                        'worst': min(valid_values, key=valid_values.get)
                    }

        return {
            'comparison': fundamentals,
            'rankings': rankings,
            'summary': self._generate_fundamental_summary(fundamentals, rankings)
        }

    def compare_growth_metrics(self) -> Dict:
        """Compare growth metrics using real fields only (no placeholder book-value growth)."""
        growth = {
            'Revenue Growth (1Y)': {},
            'Earnings Growth (1Y)': {},
            'Book Value Growth': {},
            'Price Growth (1Y)': {},
            'Price Growth (3Y)': {},
            'Price Growth (5Y)': {}
        }

        for symbol, data in self.stocks_data.items():
            info = data.get('info') or {}
            historical = data.get('historical')
            if historical is None:
                historical = pd.DataFrame()

            rev_g = _safe_float(info.get('revenueGrowth'))
            earn_g = _safe_float(info.get('earningsGrowth'))
            growth['Revenue Growth (1Y)'][symbol] = round(rev_g * 100, 2) if rev_g is not None else None
            growth['Earnings Growth (1Y)'][symbol] = round(earn_g * 100, 2) if earn_g is not None else None

            # Real book value growth only if supplied explicitly or derivable from balance sheet
            bv_growth = _safe_float(data.get('book_value_growth'))
            if bv_growth is None:
                bs = data.get('balance_sheet')
                if isinstance(bs, pd.DataFrame) and not bs.empty and bs.shape[1] >= 2:
                    for row_name in ('Stockholders Equity', 'Total Stockholder Equity', 'Common Stock Equity'):
                        if row_name in bs.index:
                            vals = pd.to_numeric(bs.loc[row_name], errors='coerce').dropna()
                            if len(vals) >= 2 and vals.iloc[1] > 0:
                                bv_growth = float((vals.iloc[0] - vals.iloc[1]) / vals.iloc[1] * 100.0)
                                break
            growth['Book Value Growth'][symbol] = _safe_round(bv_growth, 2)

            # Price growth from historical data
            if not historical.empty and 'Close' in historical.columns and len(historical) > 1:
                closes = pd.to_numeric(historical['Close'], errors='coerce').dropna()
                if len(closes) > 1:
                    current_price = float(closes.iloc[-1])

                    if len(closes) >= 252 and closes.iloc[-252] > 0:
                        growth['Price Growth (1Y)'][symbol] = round(
                            (current_price - float(closes.iloc[-252])) / float(closes.iloc[-252]) * 100, 2
                        )
                    elif len(closes) >= 200 and closes.iloc[0] > 0:
                        # 1y calendar history often has ~245-251 trading days
                        growth['Price Growth (1Y)'][symbol] = round(
                            (current_price - float(closes.iloc[0])) / float(closes.iloc[0]) * 100, 2
                        )

                    if len(closes) >= 756 and closes.iloc[-756] > 0:
                        growth['Price Growth (3Y)'][symbol] = round(
                            (current_price - float(closes.iloc[-756])) / float(closes.iloc[-756]) * 100, 2
                        )

                    if len(closes) >= 1260 and closes.iloc[-1260] > 0:
                        growth['Price Growth (5Y)'][symbol] = round(
                            (current_price - float(closes.iloc[-1260])) / float(closes.iloc[-1260]) * 100, 2
                        )

        return {
            'growth_metrics': growth,
            'best_performers': self._find_best_performers(growth),
            'trend_analysis': self._analyze_growth_trends(growth)
        }

    def compare_risk_metrics(self) -> Dict:
        """Compare risk metrics across stocks."""
        risk_metrics = {
            'Volatility (Annual)': {},
            'Beta': {},
            'Sharpe Ratio': {},
            'Max Drawdown': {},
            'Correlation': {}
        }

        for symbol, data in self.stocks_data.items():
            info = data.get('info') or {}
            historical = data.get('historical')
            if historical is None:
                historical = pd.DataFrame()

            beta = _safe_float(info.get('beta'))
            risk_metrics['Beta'][symbol] = round(beta, 2) if beta is not None else None

            if not historical.empty and 'Close' in historical.columns and len(historical) > 2:
                returns = pd.to_numeric(historical['Close'], errors='coerce').pct_change().dropna()
                if len(returns) > 1:
                    annual_vol = float(returns.std() * np.sqrt(252))
                    risk_metrics['Volatility (Annual)'][symbol] = _safe_round(annual_vol * 100, 2)

                    annual_return = float(returns.mean() * 252)
                    sharpe = (annual_return - 0.06) / annual_vol if annual_vol > 0 else None
                    risk_metrics['Sharpe Ratio'][symbol] = _safe_round(sharpe, 3)

                    cumulative_returns = (1 + returns).cumprod()
                    running_max = cumulative_returns.expanding().max()
                    drawdown = (cumulative_returns - running_max) / running_max
                    risk_metrics['Max Drawdown'][symbol] = _safe_round(float(drawdown.min()) * 100, 2)

        return {
            'risk_metrics': risk_metrics,
            'risk_ranking': self._rank_by_risk(risk_metrics),
            'recommendations': self._get_risk_recommendations(risk_metrics)
        }

    def compare_predicted_returns(self, ml_forecasts: Optional[Dict[str, float]] = None) -> Dict:
        """
        Compare predicted returns strictly from supplied ML forecasts.
        Does not fabricate heuristic return forecasts when ML forecasts are absent.
        """
        predictions: Dict[str, float] = {}
        if ml_forecasts:
            for sym, val in ml_forecasts.items():
                f = _safe_float(val)
                if f is not None:
                    predictions[sym] = round(f, 2)

        if not predictions:
            return {
                'predictions': {},
                'ranking': [],
                'best_upside': None,
                'lowest_upside': None,
                'status': 'unavailable',
                'source': None,
                'summary': 'Predicted return forecasts unavailable (no ML forecasts supplied).'
            }

        ranked = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
        return {
            'predictions': predictions,
            'ranking': [{'symbol': sym, 'predicted_return': ret} for sym, ret in ranked],
            'best_upside': ranked[0],
            'lowest_upside': ranked[-1],
            'status': 'ok',
            'source': 'ml_forecasts',
            'summary': self._generate_prediction_summary(predictions)
        }

    def generate_detailed_comparison(self, ml_forecasts: Optional[Dict] = None) -> Dict:
        """Generate comprehensive side-by-side comparison."""
        fundamentals = self.compare_fundamentals()
        growth = self.compare_growth_metrics()
        risk = self.compare_risk_metrics()
        predictions = self.compare_predicted_returns(ml_forecasts)

        overall_ranking = self._calculate_overall_ranking(fundamentals, growth, risk, predictions)
        best_value = self._find_best_value_stock(fundamentals)
        best_performance = self._find_best_performance_stock(growth, risk)

        return {
            'symbols': self.symbols,
            'comparison_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'fundamentals': fundamentals,
            'growth': growth,
            'risk': risk,
            'predictions': predictions,
            'best_value': best_value,
            'best_performance': best_performance,
            'overall_ranking': overall_ranking,
            'investment_recommendation': self._generate_recommendation(
                fundamentals, growth, risk, predictions, overall_ranking
            )
        }

    def create_comparison_table(self, metric_categories: Optional[List[str]] = None) -> pd.DataFrame:
        """Create a consolidated comparison table."""
        if metric_categories is None:
            metric_categories = ['fundamentals', 'growth', 'risk', 'predictions']

        data = {symbol: {} for symbol in self.symbols}
        comp = self.generate_detailed_comparison()

        if 'fundamentals' in metric_categories:
            for metric, values in comp['fundamentals']['comparison'].items():
                for symbol, value in values.items():
                    data[symbol][f"Fund_{metric}"] = value

        if 'growth' in metric_categories:
            for metric, values in comp['growth']['growth_metrics'].items():
                for symbol, value in values.items():
                    data[symbol][f"Growth_{metric}"] = value

        if 'risk' in metric_categories:
            for metric, values in comp['risk']['risk_metrics'].items():
                for symbol, value in values.items():
                    data[symbol][f"Risk_{metric}"] = value

        if 'predictions' in metric_categories:
            for symbol, value in comp['predictions']['predictions'].items():
                data[symbol]['Predicted_Return'] = value

        return pd.DataFrame(data).T

    # Helper methods

    def _find_best_value_stock(self, fundamentals: Dict) -> Optional[str]:
        """Select best value stock by lowest positive P/E, falling back to lowest positive P/B."""
        rankings = fundamentals.get('rankings', {})
        if rankings.get('P/E Ratio', {}).get('best'):
            return rankings['P/E Ratio']['best']
        if rankings.get('P/B Ratio', {}).get('best'):
            return rankings['P/B Ratio']['best']
        return None

    def _find_best_performance_stock(self, growth: Dict, risk: Dict) -> Optional[str]:
        """Select best performance stock by 1Y price growth, falling back to Sharpe ratio."""
        best_1y = growth.get('best_performers', {}).get('Price Growth (1Y)')
        if best_1y:
            return best_1y
        sharpes = {
            k: v for k, v in risk.get('risk_metrics', {}).get('Sharpe Ratio', {}).items()
            if v is not None
        }
        if sharpes:
            return max(sharpes, key=sharpes.get)
        return None

    def _generate_fundamental_summary(self, fundamentals: Dict, rankings: Dict) -> str:
        """Generate summary of fundamental comparison."""
        best_value = rankings.get('P/E Ratio', {}).get('best') or rankings.get('P/B Ratio', {}).get('best') or 'N/A'
        most_profitable = rankings.get('ROE', {}).get('best', 'N/A')
        return (
            f"{best_value} has the most attractive valuation (lowest positive P/E or P/B). "
            f"{most_profitable} shows strongest profitability (highest ROE)."
        )

    def _find_best_performers(self, growth: Dict) -> Dict:
        """Find best growth performers."""
        best = {}
        for metric, values in growth.items():
            valid = {k: v for k, v in values.items() if v is not None and np.isfinite(v)}
            if valid:
                best[metric] = max(valid, key=valid.get)
        return best

    def _analyze_growth_trends(self, growth: Dict) -> str:
        """Analyze and describe growth trends."""
        vals = [
            v for metric_vals in growth.values()
            for v in metric_vals.values()
            if v is not None and np.isfinite(v)
        ]
        if not vals:
            return "Insufficient growth data"

        avg_growth = float(np.mean(vals))
        if avg_growth > 20:
            return "High growth portfolio"
        elif avg_growth > 10:
            return "Moderate growth portfolio"
        elif avg_growth > 0:
            return "Slow growth portfolio"
        return "Value/declining portfolio"

    def _normalize_metric(self, values: Dict[str, Optional[float]]) -> Dict[str, float]:
        """Min-max normalize available finite values into [0, 1] (higher = higher risk)."""
        valid = {k: float(v) for k, v in values.items() if v is not None and np.isfinite(v)}
        if len(valid) < 2:
            return {k: 0.5 for k in valid}
        lo, hi = min(valid.values()), max(valid.values())
        if hi == lo:
            return {k: 0.5 for k in valid}
        return {k: (v - lo) / (hi - lo) for k, v in valid.items()}

    def _rank_by_risk(self, risk_metrics: Dict) -> List[str]:
        """Rank stocks from lowest to highest risk using normalized Volatility, Beta, Max Drawdown."""
        vol_norm = self._normalize_metric(risk_metrics.get('Volatility (Annual)', {}))
        beta_norm = self._normalize_metric(risk_metrics.get('Beta', {}))
        dd_abs = {
            k: abs(v) for k, v in risk_metrics.get('Max Drawdown', {}).items()
            if v is not None and np.isfinite(v)
        }
        dd_norm = self._normalize_metric(dd_abs)

        weights = [('vol', vol_norm, 0.4), ('beta', beta_norm, 0.3), ('dd', dd_norm, 0.3)]
        risk_scores = {}
        for symbol in self.symbols:
            weighted_sum = 0.0
            total_w = 0.0
            for _name, norm_map, w in weights:
                if symbol in norm_map:
                    weighted_sum += norm_map[symbol] * w
                    total_w += w
            risk_scores[symbol] = (weighted_sum / total_w) if total_w > 0 else 0.5

        return sorted(risk_scores, key=risk_scores.get)

    def _get_risk_recommendations(self, risk_metrics: Dict) -> List[str]:
        """Get risk-based recommendations."""
        recommendations = []
        for symbol in self.symbols:
            vol = risk_metrics.get('Volatility (Annual)', {}).get(symbol)
            if vol is None:
                recommendations.append(f"ℹ️ {symbol}: Volatility unavailable")
            elif vol < 15:
                recommendations.append(f"✅ {symbol}: Low volatility, suitable for conservative investors")
            elif vol < 25:
                recommendations.append(f"⚖️ {symbol}: Moderate volatility, balanced risk-reward")
            else:
                recommendations.append(f"⚡ {symbol}: High volatility, suitable for aggressive investors")
        return recommendations

    def _generate_prediction_summary(self, predictions: Dict) -> str:
        """Generate summary of predictions."""
        if not predictions:
            return "No prediction forecasts available."
        best = max(predictions, key=predictions.get)
        worst = min(predictions, key=predictions.get)
        avg = float(np.mean(list(predictions.values())))
        return (
            f"Expected returns range from {predictions[worst]:.1f}% ({worst}) to "
            f"{predictions[best]:.1f}% ({best}). Average expected return: {avg:.1f}%"
        )

    def _calculate_overall_ranking(self, fundamentals, growth, risk, predictions) -> List[Dict]:
        """Calculate overall investment score (0-100) weighted across available categories."""
        scores = {}
        n_sym = max(len(self.symbols), 1)
        preds = predictions.get('predictions', {})

        for symbol in self.symbols:
            weighted_score = 0.0
            total_weight = 0.0

            # Fundamental valuation + profitability (weight 30)
            pe = fundamentals['comparison'].get('P/E Ratio', {}).get(symbol)
            roe = fundamentals['comparison'].get('ROE', {}).get(symbol)
            fund_parts = []
            if pe is not None and pe > 0:
                fund_parts.append(min(100.0, (25.0 / pe) * 60.0))
            if roe is not None:
                fund_parts.append(min(100.0, max(0.0, roe * 4.0)))
            if fund_parts:
                weighted_score += float(np.mean(fund_parts)) * 0.30
                total_weight += 0.30

            # Growth score using common available metrics (weight 25)
            growth_vals = [
                metric_map.get(symbol)
                for metric_map in growth['growth_metrics'].values()
                if isinstance(metric_map, dict) and metric_map.get(symbol) is not None
            ]
            if growth_vals:
                avg_growth = float(np.mean(growth_vals))
                growth_score = min(100.0, max(0.0, 50.0 + avg_growth * 2.0))
                weighted_score += growth_score * 0.25
                total_weight += 0.25

            # Risk score (weight 25)
            risk_ranking = risk.get('risk_ranking', [])
            if symbol in risk_ranking:
                risk_rank = risk_ranking.index(symbol)
                risk_score = ((n_sym - risk_rank) / n_sym) * 100.0
                weighted_score += risk_score * 0.25
                total_weight += 0.25

            # Optional ML prediction score (weight 20)
            if symbol in preds and preds[symbol] is not None:
                pred_score = min(100.0, max(0.0, 50.0 + float(preds[symbol]) * 2.5))
                weighted_score += pred_score * 0.20
                total_weight += 0.20

            scores[symbol] = round(weighted_score / total_weight, 1) if total_weight > 0 else 0.0

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [{'symbol': sym, 'overall_score': sc} for sym, sc in ranked]

    def _generate_recommendation(self, fundamentals, growth, risk, predictions, overall_ranking=None) -> Dict:
        """Generate investment recommendation."""
        ranking = overall_ranking if overall_ranking is not None else self._calculate_overall_ranking(
            fundamentals, growth, risk, predictions
        )
        if ranking:
            top_pick = ranking[0]['symbol']
            return {
                'top_pick': top_pick,
                'reason': f"{top_pick} offers the best overall combination of available valuation, growth, and risk metrics.",
                'all_rankings': ranking,
                'action': 'COMPARE' if len(self.symbols) > 1 else 'ANALYZE'
            }
        return {'error': 'Insufficient data for recommendation'}
