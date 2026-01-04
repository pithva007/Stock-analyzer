"""
Stock Comparison Dashboard Engine
Compare 2-4 stocks on fundamentals, growth metrics, risk metrics, and predicted returns
"""

import pandas as pd
import numpy as np
from typing import Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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
        """
        Compare fundamental metrics across stocks.
        
        Returns:
            {
                'metrics': dict with comparison,
                'rankings': dict with best/worst performers
            }
        """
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
            info = data.get('info', {})
            fundamentals['P/E Ratio'][symbol] = round(info.get('trailingPE', 0), 2)
            fundamentals['P/B Ratio'][symbol] = round(info.get('priceToBook', 0), 2)
            fundamentals['ROE'][symbol] = round(info.get('returnOnEquity', 0) * 100, 2)
            fundamentals['ROA'][symbol] = round(info.get('returnOnAssets', 0) * 100, 2)
            fundamentals['Debt-to-Equity'][symbol] = round(info.get('debtToEquity', 0), 2)
            fundamentals['Dividend Yield'][symbol] = round(info.get('dividendYield', 0) * 100, 2)
            fundamentals['Current Ratio'][symbol] = round(info.get('currentRatio', 0), 2)
        
        # Find rankings
        rankings = {}
        for metric, values in fundamentals.items():
            valid_values = {k: v for k, v in values.items() if v > 0}
            if valid_values:
                if metric in ['P/E Ratio', 'P/B Ratio', 'Debt-to-Equity']:
                    # Lower is better
                    rankings[metric] = {
                        'best': min(valid_values, key=valid_values.get),
                        'worst': max(valid_values, key=valid_values.get)
                    }
                else:
                    # Higher is better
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
        """
        Compare growth metrics.
        
        Returns:
            Growth rates and historical trends
        """
        growth = {
            'Revenue Growth (1Y)': {},
            'Earnings Growth (1Y)': {},
            'Book Value Growth': {},
            'Price Growth (1Y)': {},
            'Price Growth (3Y)': {},
            'Price Growth (5Y)': {}
        }
        
        for symbol, data in self.stocks_data.items():
            info = data.get('info', {})
            historical = data.get('historical', pd.DataFrame())
            
            # Revenue and earnings growth
            growth['Revenue Growth (1Y)'][symbol] = round(info.get('revenueGrowth', 0) * 100, 2)
            growth['Earnings Growth (1Y)'][symbol] = round(info.get('earningsGrowth', 0) * 100, 2)
            growth['Book Value Growth'][symbol] = round(info.get('bookValue', 0) * 0.05, 2)  # Placeholder
            
            # Price growth from historical data
            if not historical.empty and len(historical) > 1:
                current_price = historical['Close'].iloc[-1]
                
                # 1Y growth
                if len(historical) >= 252:
                    price_1y_ago = historical['Close'].iloc[-252]
                    growth['Price Growth (1Y)'][symbol] = round(
                        ((current_price - price_1y_ago) / price_1y_ago * 100), 2
                    )
                
                # 3Y growth
                if len(historical) >= 756:
                    price_3y_ago = historical['Close'].iloc[-756]
                    growth['Price Growth (3Y)'][symbol] = round(
                        ((current_price - price_3y_ago) / price_3y_ago * 100), 2
                    )
                
                # 5Y growth
                if len(historical) >= 1260:
                    price_5y_ago = historical['Close'].iloc[-1260]
                    growth['Price Growth (5Y)'][symbol] = round(
                        ((current_price - price_5y_ago) / price_5y_ago * 100), 2
                    )
        
        return {
            'growth_metrics': growth,
            'best_performers': self._find_best_performers(growth),
            'trend_analysis': self._analyze_growth_trends(growth)
        }
    
    def compare_risk_metrics(self) -> Dict:
        """
        Compare risk metrics across stocks.
        
        Returns:
            Risk assessment comparison
        """
        risk_metrics = {
            'Volatility (Annual)': {},
            'Beta': {},
            'Sharpe Ratio': {},
            'Max Drawdown': {},
            'Correlation': {}
        }
        
        for symbol, data in self.stocks_data.items():
            info = data.get('info', {})
            historical = data.get('historical', pd.DataFrame())
            
            # Beta and volatility from info
            risk_metrics['Beta'][symbol] = round(info.get('beta', 1.0), 2)
            
            # Calculate volatility
            if not historical.empty:
                returns = historical['Close'].pct_change()
                annual_vol = returns.std() * np.sqrt(252)
                risk_metrics['Volatility (Annual)'][symbol] = round(annual_vol * 100, 2)
                
                # Sharpe ratio (assuming 6% risk-free rate)
                annual_return = returns.mean() * 252
                sharpe = (annual_return - 0.06) / annual_vol if annual_vol > 0 else 0
                risk_metrics['Sharpe Ratio'][symbol] = round(sharpe, 3)
                
                # Max drawdown
                cumulative_returns = (1 + returns).cumprod()
                running_max = cumulative_returns.expanding().max()
                drawdown = (cumulative_returns - running_max) / running_max
                risk_metrics['Max Drawdown'][symbol] = round(drawdown.min() * 100, 2)
        
        return {
            'risk_metrics': risk_metrics,
            'risk_ranking': self._rank_by_risk(risk_metrics),
            'recommendations': self._get_risk_recommendations(risk_metrics)
        }
    
    def compare_predicted_returns(self, ml_forecasts: Dict[str, float] = None) -> Dict:
        """
        Compare predicted returns (ML-based).
        
        Args:
            ml_forecasts: {symbol: predicted_return}
        
        Returns:
            Predicted returns comparison
        """
        predictions = {}
        
        if ml_forecasts:
            predictions = ml_forecasts.copy()
        else:
            # Use fundamental metrics as proxy
            for symbol, data in self.stocks_data.items():
                info = data.get('info', {})
                
                # Simple prediction model based on fundamentals
                pe_ratio = info.get('trailingPE', 30)
                roe = info.get('returnOnEquity', 0.1)
                growth = info.get('revenueGrowth', 0)
                
                # Normalize and create score
                pe_score = max(0, (30 - pe_ratio) / 30)  # Lower PE is better
                roe_score = min(1, roe / 0.15)  # Higher ROE is better
                growth_score = min(1, growth / 0.2)  # Higher growth is better
                
                predicted_return = (pe_score * 0.3 + roe_score * 0.4 + growth_score * 0.3) * 0.20
                predictions[symbol] = round(predicted_return * 100, 2)
        
        # Rank predictions
        ranked = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'predictions': predictions,
            'ranking': [{'symbol': sym, 'predicted_return': ret} for sym, ret in ranked],
            'best_upside': ranked[0] if ranked else None,
            'highest_risk': ranked[-1] if ranked else None,
            'summary': self._generate_prediction_summary(predictions)
        }
    
    def generate_detailed_comparison(self, ml_forecasts: Dict = None) -> Dict:
        """
        Generate comprehensive side-by-side comparison.
        
        Returns:
            Complete comparison report
        """
        fundamentals = self.compare_fundamentals()
        growth = self.compare_growth_metrics()
        risk = self.compare_risk_metrics()
        predictions = self.compare_predicted_returns(ml_forecasts)
        
        return {
            'symbols': self.symbols,
            'comparison_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'fundamentals': fundamentals,
            'growth': growth,
            'risk': risk,
            'predictions': predictions,
            'overall_ranking': self._calculate_overall_ranking(
                fundamentals, growth, risk, predictions
            ),
            'investment_recommendation': self._generate_recommendation(
                fundamentals, growth, risk, predictions
            )
        }
    
    def create_comparison_table(self, metric_categories: List[str] = None) -> pd.DataFrame:
        """
        Create a consolidated comparison table.
        
        Args:
            metric_categories: List of categories to include
        
        Returns:
            DataFrame for easy visualization
        """
        if metric_categories is None:
            metric_categories = ['fundamentals', 'growth', 'risk', 'predictions']
        
        data = {}
        for symbol in self.symbols:
            data[symbol] = {}
        
        # Add metrics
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
    
    def _generate_fundamental_summary(self, fundamentals: Dict, rankings: Dict) -> str:
        """Generate summary of fundamental comparison."""
        best_value = rankings.get('P/E Ratio', {}).get('best', 'N/A')
        most_profitable = rankings.get('ROE', {}).get('best', 'N/A')
        
        return f"{best_value} has the most attractive valuation (lowest P/E). " \
               f"{most_profitable} shows strongest profitability (highest ROE)."
    
    def _find_best_performers(self, growth: Dict) -> Dict:
        """Find best growth performers."""
        best = {}
        for metric, values in growth.items():
            valid = {k: v for k, v in values.items() if v is not None}
            if valid:
                best[metric] = max(valid, key=valid.get)
        return best
    
    def _analyze_growth_trends(self, growth: Dict) -> str:
        """Analyze and describe growth trends."""
        avg_growth = np.mean([v for vals in growth.values() for v in vals.values() if v is not None])
        
        if avg_growth > 20:
            trend = "High growth portfolio"
        elif avg_growth > 10:
            trend = "Moderate growth portfolio"
        elif avg_growth > 0:
            trend = "Slow growth portfolio"
        else:
            trend = "Value/declining portfolio"
        
        return trend
    
    def _rank_by_risk(self, risk_metrics: Dict) -> List[str]:
        """Rank stocks from lowest to highest risk."""
        risk_scores = {}
        
        for symbol in self.symbols:
            score = 0
            score += risk_metrics['Volatility (Annual)'].get(symbol, 0) * 0.4
            score += risk_metrics['Beta'].get(symbol, 1) * 0.3
            score += abs(risk_metrics['Max Drawdown'].get(symbol, 0)) * 0.3
            risk_scores[symbol] = score
        
        return sorted(risk_scores, key=risk_scores.get)
    
    def _get_risk_recommendations(self, risk_metrics: Dict) -> List[str]:
        """Get risk-based recommendations."""
        recommendations = []
        
        for symbol in self.symbols:
            vol = risk_metrics['Volatility (Annual)'].get(symbol, 0)
            
            if vol < 15:
                recommendations.append(f"✅ {symbol}: Low volatility, suitable for conservative investors")
            elif vol < 25:
                recommendations.append(f"⚖️ {symbol}: Moderate volatility, balanced risk-reward")
            else:
                recommendations.append(f"⚡ {symbol}: High volatility, suitable for aggressive investors")
        
        return recommendations
    
    def _generate_prediction_summary(self, predictions: Dict) -> str:
        """Generate summary of predictions."""
        best = max(predictions, key=predictions.get)
        worst = min(predictions, key=predictions.get)
        avg = np.mean(list(predictions.values()))
        
        return f"Expected returns range from {predictions[worst]:.1f}% ({worst}) to {predictions[best]:.1f}% ({best}). " \
               f"Average expected return: {avg:.1f}%"
    
    def _calculate_overall_ranking(self, fundamentals, growth, risk, predictions) -> List[Dict]:
        """Calculate overall investment score for each stock."""
        scores = {}
        
        for symbol in self.symbols:
            score = 0
            
            # Fundamental score (30%)
            pe = fundamentals['comparison'].get('P/E Ratio', {}).get(symbol, 0)
            if pe > 0:
                fund_score = min(30, (30 / pe) * 10)
                score += fund_score
            
            # Growth score (25%)
            growth_scores = [v for v in growth['growth_metrics'].values() 
                            if isinstance(v, dict) and symbol in v]
            if growth_scores:
                avg_growth = np.mean([v[symbol] for v in growth_scores if symbol in v])
                score += min(25, max(0, avg_growth / 2))
            
            # Risk score (25%)
            risk_rank = risk['risk_ranking'].index(symbol) if symbol in risk['risk_ranking'] else len(self.symbols)
            score += (len(self.symbols) - risk_rank) * (25 / len(self.symbols))
            
            # Prediction score (20%)
            pred = predictions['predictions'].get(symbol, 0)
            score += min(20, max(0, pred))
            
            scores[symbol] = round(score, 1)
        
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [{'symbol': sym, 'overall_score': sc} for sym, sc in ranked]
    
    def _generate_recommendation(self, fundamentals, growth, risk, predictions) -> Dict:
        """Generate investment recommendation."""
        ranking = self._calculate_overall_ranking(fundamentals, growth, risk, predictions)
        
        if ranking:
            top_pick = ranking[0]['symbol']
            
            return {
                'top_pick': top_pick,
                'reason': f"{top_pick} offers the best overall combination of valuation, growth, and risk metrics.",
                'all_rankings': ranking,
                'action': 'COMPARE' if len(self.symbols) > 1 else 'ANALYZE'
            }
        
        return {'error': 'Insufficient data for recommendation'}
