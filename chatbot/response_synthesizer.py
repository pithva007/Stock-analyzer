"""
Response Synthesizer - Synthesizes analytics data into coherent decisions
"""
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


class ResponseSynthesizer:
    """
    Synthesize analytics data from multiple engines into unified recommendation.
    Always returns `risk_factors` as a list of dicts.
    """

    def synthesize(self, analytics_data: Dict, intent: str, entities: Dict) -> Dict:
        """Synthesize analytics into actionable decision."""
        result = {
            'action': 'HOLD',
            'confidence': 'MEDIUM',
            'confidence_score': 50,
            'key_factors': [],
            'risk_factors': [],
            'explanation': '',
        }

        try:
            # Check both top-level router errors and inner analytics errors
            if 'error' in analytics_data:
                result['error'] = analytics_data['error']
                result['action'] = 'ERROR'
                return result

            analytics = analytics_data.get('analytics', {})
            if 'error' in analytics and not (intent == 'MARKET_OVERVIEW' and analytics.get('status') == 'unavailable'):
                result['error'] = analytics['error']
                result['action'] = 'ERROR'
                return result

            if intent in ['BUY_RECOMMENDATION', 'SELL_RECOMMENDATION', 'STOCK_ANALYSIS']:
                result = self._synthesize_stock_decision(analytics, intent)

            elif intent == 'PORTFOLIO_ANALYSIS':
                result = self._synthesize_portfolio_analysis(analytics)

            elif intent == 'RISK_ASSESSMENT':
                result = self._synthesize_risk_assessment(analytics)

            elif intent == 'MARKET_OVERVIEW':
                result = self._synthesize_market_overview(analytics)

            elif intent == 'INVESTMENT_PLANNING':
                result = self._synthesize_investment_plan(analytics)

        except Exception as e:
            logger.error(f"Error in synthesis: {e}", exc_info=True)
            result['error'] = f"Failed to synthesize recommendation: {str(e)}"
            result['action'] = 'ERROR'

        # Guarantee list contract for downstream formatters
        if not isinstance(result.get('risk_factors'), list):
            result['risk_factors'] = []
        if not isinstance(result.get('key_factors'), list):
            result['key_factors'] = []
        return result

    def _synthesize_stock_decision(self, analytics: Dict, intent: str) -> Dict:
        """Synthesize stock buy/sell decision using multi-factor scoring."""
        prediction = analytics.get('prediction', {})
        technicals = analytics.get('technicals', {})
        sentiment = analytics.get('sentiment', {}) or {}
        verdict = analytics.get('verdict', {})
        pros = analytics.get('pros', [])
        cons = analytics.get('cons', [])

        return_7d_str = str(prediction.get('return_7d', '0%')).replace('%', '').replace('+', '')
        try:
            return_7d = float(return_7d_str)
        except ValueError:
            return_7d = 0.0

        try:
            rsi = float(technicals.get('rsi', '50'))
        except (TypeError, ValueError):
            rsi = 50.0

        score = 0
        factors: List[Dict] = []
        risks: List[Dict] = []

        # Factor 1: AI Prediction
        if return_7d > 5:
            score += 40
            factors.append({
                'factor': 'AI Price Prediction',
                'detail': f"Strong upside predicted: {prediction.get('return_7d')} in 7 days",
                'impact': 'POSITIVE',
                'confidence': prediction.get('confidence', 'MEDIUM'),
            })
        elif return_7d > 2:
            score += 25
            factors.append({
                'factor': 'AI Price Prediction',
                'detail': f"Moderate upside: {prediction.get('return_7d')} expected",
                'impact': 'POSITIVE',
                'confidence': prediction.get('confidence', 'MEDIUM'),
            })
        elif return_7d < -5:
            score -= 40
            risks.append({
                'risk': 'Downside Risk',
                'detail': f"AI predicts {prediction.get('return_7d')} decline",
                'severity': 'HIGH',
            })
        elif return_7d < -2:
            score -= 25
            risks.append({
                'risk': 'Downside Risk',
                'detail': f"Potential decline of {prediction.get('return_7d')}",
                'severity': 'MEDIUM',
            })

        # Factor 2: Technical Indicators
        if rsi < 30:
            score += 20
            factors.append({
                'factor': 'Oversold Conditions',
                'detail': f"RSI at {rsi:.1f} indicates oversold - potential bounce",
                'impact': 'POSITIVE',
                'confidence': 'HIGH',
            })
        elif rsi > 70:
            score -= 20
            risks.append({
                'risk': 'Overbought Territory',
                'detail': f"RSI at {rsi:.1f} suggests overbought conditions",
                'severity': 'MEDIUM',
            })
        else:
            score += 5

        # Factor 3: News Sentiment (skip cleanly when unavailable / None)
        sentiment_score = sentiment.get('score')
        if isinstance(sentiment_score, (int, float)):
            if sentiment_score > 0.2:
                score += 15
                factors.append({
                    'factor': 'Positive News Sentiment',
                    'detail': f"{sentiment.get('positive', 0)} positive article(s) in last 30 days",
                    'impact': 'POSITIVE',
                    'confidence': 'MEDIUM',
                })
            elif sentiment_score < -0.2:
                score -= 15
                risks.append({
                    'risk': 'Negative News',
                    'detail': f"{sentiment.get('negative', 0)} negative article(s) detected",
                    'severity': 'MEDIUM',
                })

        # Factor 4: System Verdict
        if verdict.get('verdict_class') == 'buy':
            score += 10
        elif verdict.get('verdict_class') == 'sell':
            score -= 10

        # Enrich with real RiskAnalyzer metrics if connected
        risk_metrics = analytics.get('risk_metrics') or {}
        vol_info = risk_metrics.get('volatility') or {}
        if vol_info.get('risk_classification') == 'High':
            risks.append({
                'risk': 'High Volatility',
                'detail': f"Annualized volatility at {vol_info.get('annual_volatility')}%",
                'severity': 'HIGH',
            })

        for pro in pros[:3]:
            if pro not in [f['detail'] for f in factors]:
                factors.append({
                    'factor': 'Supporting Factor',
                    'detail': pro,
                    'impact': 'POSITIVE',
                    'confidence': 'MEDIUM',
                })

        for con in cons[:2]:
            if con not in [r['detail'] for r in risks]:
                risks.append({
                    'risk': 'Risk Factor',
                    'detail': con,
                    'severity': 'MEDIUM',
                })

        if score >= 60:
            action = 'STRONG_BUY'
            confidence = 'HIGH'
        elif score >= 30:
            action = 'BUY'
            confidence = 'MEDIUM'
        elif score >= -30:
            action = 'HOLD'
            confidence = 'MEDIUM'
        elif score >= -60:
            action = 'SELL'
            confidence = 'MEDIUM'
        else:
            action = 'STRONG_SELL'
            confidence = 'HIGH'

        if intent == 'SELL_RECOMMENDATION' and action in ['HOLD', 'BUY', 'STRONG_BUY']:
            action = 'HOLD_POSITION'

        return {
            'action': action,
            'confidence': confidence,
            'confidence_score': min(100, max(0, score + 50)),
            'key_factors': factors,
            'risk_factors': risks,
            'market_regime': analytics.get('market_regime', {}).get('current_regime', 'NEUTRAL'),
            'current_price': analytics.get('fundamentals', {}).get('Current Price', 'N/A'),
            'target_price': prediction.get('target_7d', 'N/A'),
            'return_7d': prediction.get('return_7d', 'N/A'),
            'return_30d': prediction.get('return_30d', 'N/A'),
            'model_accuracy': prediction.get('model_accuracy_7d', 'N/A'),
            'rsi': technicals.get('rsi', 'N/A'),
            'macd': technicals.get('macd', 'N/A'),
            'volume_ratio': technicals.get('volume_ratio', 'N/A'),
            'sentiment_label': sentiment.get('label', 'Unavailable'),
            'sentiment_score': sentiment_score,
            'verdict': verdict.get('recommendation', 'N/A'),
            'verdict_class': verdict.get('verdict_class', 'neutral'),
            'annual_volatility': vol_info.get('annual_volatility'),
        }

    def _synthesize_portfolio_analysis(self, analytics: Dict) -> Dict:
        """Synthesize portfolio-level analysis."""
        if 'error' in analytics:
            return {'error': analytics['error'], 'action': 'NO_ACTION', 'risk_factors': [], 'key_factors': []}

        if analytics.get('no_portfolio'):
            guidance = analytics.get('guidance', {})
            return {
                'action': 'NO_PORTFOLIO',
                'confidence': 'HIGH',
                'confidence_score': 100,
                'message': guidance.get('message', 'No portfolio data yet'),
                'suggestions': guidance.get('suggestions', []),
                'quick_actions': guidance.get('quick_actions', []),
                'key_factors': [],
                'risk_factors': [],
            }

        holdings = analytics.get('holdings', [])
        total_value = analytics.get('total_value', 0)

        strong_performers = []
        weak_performers = []
        for holding in holdings:
            analysis = holding.get('current_analysis', {})
            verdict = analysis.get('verdict', {})
            if verdict.get('verdict_class') == 'buy':
                strong_performers.append(holding['ticker'])
            elif verdict.get('verdict_class') == 'sell':
                weak_performers.append(holding['ticker'])

        return {
            'action': 'PORTFOLIO_REVIEW',
            'confidence': 'MEDIUM',
            'confidence_score': 70,
            'total_holdings': len(holdings),
            'total_value': total_value,
            'strong_positions': strong_performers,
            'weak_positions': weak_performers,
            'optimization': analytics.get('optimization'),
            'key_factors': [
                {
                    'factor': 'Portfolio Diversification',
                    'detail': f"{len(holdings)} holdings across portfolio",
                    'impact': 'POSITIVE' if len(holdings) >= 3 else 'NEUTRAL',
                }
            ],
            'risk_factors': [],
        }

    def _synthesize_risk_assessment(self, analytics: Dict) -> Dict:
        """Synthesize risk assessment with `risk_factors` always returned as a list."""
        if analytics.get('no_target'):
            return {
                'action': 'NO_PORTFOLIO',
                'confidence': 'HIGH',
                'confidence_score': 100,
                'message': 'No portfolio or stock specified for risk analysis.',
                'key_factors': [],
                'risk_factors': [],
            }

        stock_risk = analytics.get('stock_risk')
        portfolio_risk = analytics.get('portfolio_risk')
        risk_factors: List[Dict] = []
        key_factors: List[Dict] = []

        if isinstance(stock_risk, dict):
            if 'error' in stock_risk:
                risk_factors.append({
                    'risk': 'Data Unavailable',
                    'detail': stock_risk['error'],
                    'severity': 'LOW',
                })
            else:
                rating = stock_risk.get('overall_rating', 'Unknown')
                vol = stock_risk.get('volatility')
                dd = stock_risk.get('max_drawdown')
                severity = 'HIGH' if 'High' in str(rating) else 'MEDIUM' if 'Medium' in str(rating) else 'LOW'
                if vol is not None:
                    risk_factors.append({
                        'risk': f"{stock_risk.get('ticker')} Volatility",
                        'detail': f"Annualized volatility {vol}% ({stock_risk.get('risk_classification', 'N/A')})",
                        'severity': severity,
                    })
                if dd is not None:
                    risk_factors.append({
                        'risk': f"{stock_risk.get('ticker')} Max Drawdown",
                        'detail': f"Historical peak-to-trough drawdown {dd}%",
                        'severity': 'HIGH' if abs(dd) >= 25 else 'MEDIUM' if abs(dd) >= 15 else 'LOW',
                    })
                key_factors.append({
                    'factor': 'Risk Rating',
                    'detail': f"{stock_risk.get('ticker')} rated {rating}",
                    'impact': 'NEUTRAL',
                })

        if isinstance(portfolio_risk, dict):
            holdings_count = portfolio_risk.get('holdings_count', 0)
            top_holding = portfolio_risk.get('top_holding')
            concentration = portfolio_risk.get('max_concentration_pct')
            port_vol = portfolio_risk.get('portfolio_volatility')
            unavailable = portfolio_risk.get('unavailable_holdings') or []

            if holdings_count < 3:
                risk_factors.append({
                    'risk': 'Low Diversification',
                    'detail': f"Only {holdings_count} holding(s) in portfolio.",
                    'severity': 'HIGH' if holdings_count == 1 else 'MEDIUM',
                })
            if concentration is not None and concentration >= 40:
                risk_factors.append({
                    'risk': 'Concentration Risk',
                    'detail': f"{top_holding} represents {concentration}% of analyzed portfolio value.",
                    'severity': 'HIGH' if concentration >= 60 else 'MEDIUM',
                })
            if port_vol is not None:
                risk_factors.append({
                    'risk': 'Portfolio Volatility',
                    'detail': f"Annualized portfolio volatility estimated at {port_vol}%.",
                    'severity': 'HIGH' if port_vol >= 30 else 'MEDIUM' if port_vol >= 18 else 'LOW',
                })
            if unavailable:
                risk_factors.append({
                    'risk': 'Missing Market Data',
                    'detail': f"Could not fetch live risk history for: {', '.join(unavailable)}",
                    'severity': 'LOW',
                })

            key_factors.append({
                'factor': 'Holdings Analyzed',
                'detail': f"{portfolio_risk.get('analyzed_count', 0)} of {holdings_count} holding(s) analyzed",
                'impact': 'NEUTRAL',
            })

        return {
            'action': 'RISK_REVIEW',
            'confidence': 'MEDIUM',
            'confidence_score': 70 if risk_factors else 40,
            'stock_risk': stock_risk,
            'portfolio_risk': portfolio_risk,
            'key_factors': key_factors,
            'risk_factors': risk_factors,
        }

    def _synthesize_market_overview(self, analytics: Dict) -> Dict:
        """Synthesize market overview honestly."""
        market_indicators = analytics.get('market_indicators', [])
        sentiment = analytics.get('overall_sentiment', 'UNAVAILABLE')

        if sentiment == 'UNAVAILABLE' or not market_indicators:
            return {
                'action': 'MARKET_INFO',
                'confidence': 'LOW',
                'confidence_score': 0,
                'market_sentiment': 'UNAVAILABLE',
                'market_indicators': [],
                'key_factors': [],
                'risk_factors': [{
                    'risk': 'Data Unavailable',
                    'detail': analytics.get('error', 'Unable to fetch market benchmark data.'),
                    'severity': 'LOW',
                }],
            }

        if sentiment == 'BULLISH':
            message = 'Benchmarks show bullish trend consensus'
        elif sentiment == 'BEARISH':
            message = 'Benchmarks show bearish trend consensus'
        else:
            message = 'Benchmarks show mixed or sideways movement'

        return {
            'action': 'MARKET_INFO',
            'confidence': 'MEDIUM',
            'confidence_score': 65,
            'market_sentiment': sentiment,
            'market_indicators': market_indicators,
            'key_factors': [{
                'factor': 'Market Trend',
                'detail': message,
                'impact': 'NEUTRAL',
            }],
            'risk_factors': [],
        }

    def _synthesize_investment_plan(self, analytics: Dict) -> Dict:
        """Synthesize investment recommendations from GoalPlanner output."""
        amount = analytics.get('amount', 0)
        return {
            'action': 'INVESTMENT_PLAN',
            'confidence': 'MEDIUM',
            'confidence_score': 65,
            'amount': amount,
            'market_context': analytics.get('market_context', 'UNAVAILABLE'),
            'allocation': analytics.get('allocation', {}),
            'amount_by_class': analytics.get('amount_by_class', {}),
            'rationale': analytics.get('rationale', ''),
            'risk_level': analytics.get('risk_level', 'Moderate'),
            'key_factors': [{
                'factor': 'Investment Amount',
                'detail': f"₹{amount:,.0f} available for investment",
                'impact': 'NEUTRAL',
            }],
            'risk_factors': [],
        }
