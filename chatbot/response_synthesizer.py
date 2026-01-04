"""
Response Synthesizer - Synthesizes analytics data into coherent decisions
"""
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


class ResponseSynthesizer:
    """
    Synthesize analytics data from multiple engines into unified recommendation
    Uses multi-factor weighted scoring
    """
    
    def synthesize(self, analytics_data: Dict, intent: str, entities: Dict) -> Dict:
        """
        Synthesize analytics into actionable decision
        
        Args:
            analytics_data: Aggregated analytics from query router
            intent: User's intent
            entities: Extracted entities
            
        Returns:
            Synthesized decision with explanation
        """
        result = {
            'action': 'HOLD',
            'confidence': 'MEDIUM',
            'confidence_score': 50,
            'key_factors': [],
            'risk_factors': [],
            'explanation': ''
        }
        
        try:
            if 'error' in analytics_data.get('analytics', {}):
                result['error'] = analytics_data['analytics']['error']
                return result
            
            # Route to appropriate synthesis method
            if intent in ['BUY_RECOMMENDATION', 'SELL_RECOMMENDATION', 'STOCK_ANALYSIS']:
                result = self._synthesize_stock_decision(analytics_data['analytics'], intent)
            
            elif intent == 'PORTFOLIO_ANALYSIS':
                result = self._synthesize_portfolio_analysis(analytics_data['analytics'])
            
            elif intent == 'RISK_ASSESSMENT':
                result = self._synthesize_risk_assessment(analytics_data['analytics'])
            
            elif intent == 'MARKET_OVERVIEW':
                result = self._synthesize_market_overview(analytics_data['analytics'])
            
            elif intent == 'INVESTMENT_PLANNING':
                result = self._synthesize_investment_plan(analytics_data['analytics'])
            
        except Exception as e:
            logger.error(f"Error in synthesis: {e}")
            result['error'] = f"Failed to synthesize recommendation: {str(e)}"
        
        return result
    
    def _synthesize_stock_decision(self, analytics: Dict, intent: str) -> Dict:
        """Synthesize stock buy/sell decision using multi-factor scoring"""
        
        # Extract signals
        prediction = analytics.get('prediction', {})
        technicals = analytics.get('technicals', {})
        sentiment = analytics.get('sentiment', {})
        verdict = analytics.get('verdict', {})
        pros = analytics.get('pros', [])
        cons = analytics.get('cons', [])
        
        # Parse prediction signals
        return_7d_str = prediction.get('return_7d', '0%').replace('%', '').replace('+', '')
        try:
            return_7d = float(return_7d_str)
        except:
            return_7d = 0
        
        # Parse technical indicators
        try:
            rsi = float(technicals.get('rsi', '50'))
        except:
            rsi = 50
        
        # Calculate overall score (-100 to +100)
        score = 0
        factors = []
        risks = []
        
        # Factor 1: AI Prediction (40% weight)
        if return_7d > 5:
            score += 40
            factors.append({
                'factor': 'AI Price Prediction',
                'detail': f"Strong upside predicted: {prediction.get('return_7d')} in 7 days",
                'impact': 'POSITIVE',
                'confidence': prediction.get('confidence', 'MEDIUM')
            })
        elif return_7d > 2:
            score += 25
            factors.append({
                'factor': 'AI Price Prediction',
                'detail': f"Moderate upside: {prediction.get('return_7d')} expected",
                'impact': 'POSITIVE',
                'confidence': prediction.get('confidence', 'MEDIUM')
            })
        elif return_7d < -5:
            score -= 40
            risks.append({
                'risk': 'Downside Risk',
                'detail': f"AI predicts {prediction.get('return_7d')} decline",
                'severity': 'HIGH'
            })
        elif return_7d < -2:
            score -= 25
            risks.append({
                'risk': 'Downside Risk',
                'detail': f"Potential decline of {prediction.get('return_7d')}",
                'severity': 'MEDIUM'
            })
        
        # Factor 2: Technical Indicators (30% weight)
        if rsi < 30:
            score += 20
            factors.append({
                'factor': 'Oversold Conditions',
                'detail': f"RSI at {rsi:.1f} indicates oversold - potential bounce",
                'impact': 'POSITIVE',
                'confidence': 'HIGH'
            })
        elif rsi > 70:
            score -= 20
            risks.append({
                'risk': 'Overbought Territory',
                'detail': f"RSI at {rsi:.1f} suggests overbought conditions",
                'severity': 'MEDIUM'
            })
        else:
            score += 5  # Neutral RSI
        
        # Factor 3: News Sentiment (20% weight)
        sentiment_score = sentiment.get('score', 0)
        if sentiment_score > 0.2:
            score += 15
            factors.append({
                'factor': 'Positive News Sentiment',
                'detail': f"{sentiment.get('positive', 0)} positive articles in last 30 days",
                'impact': 'POSITIVE',
                'confidence': 'MEDIUM'
            })
        elif sentiment_score < -0.2:
            score -= 15
            risks.append({
                'risk': 'Negative News',
                'detail': f"{sentiment.get('negative', 0)} negative articles detected",
                'severity': 'MEDIUM'
            })
        
        # Factor 4: System Verdict (10% weight)
        if verdict.get('verdict_class') == 'buy':
            score += 10
        elif verdict.get('verdict_class') == 'sell':
            score -= 10
        
        # Add pros and cons
        for pro in pros[:3]:  # Top 3 pros
            if pro not in [f['detail'] for f in factors]:
                factors.append({
                    'factor': 'Supporting Factor',
                    'detail': pro,
                    'impact': 'POSITIVE',
                    'confidence': 'MEDIUM'
                })
        
        for con in cons[:2]:  # Top 2 cons
            if con not in [r['detail'] for r in risks]:
                risks.append({
                    'risk': 'Risk Factor',
                    'detail': con,
                    'severity': 'MEDIUM'
                })
        
        # Convert score to action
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
        
        # Adjust for SELL intent
        if intent == 'SELL_RECOMMENDATION':
            if action in ['HOLD', 'BUY', 'STRONG_BUY']:
                action = 'HOLD_POSITION'  # Don't sell if signals are positive
        
        return {
            'action': action,
            'confidence': confidence,
            'confidence_score': min(100, max(0, score + 50)),
            'key_factors': factors,
            'risk_factors': risks,
            'market_regime': analytics.get('market_regime', {}).get('current_regime', 'NEUTRAL'),
            'current_price': analytics.get('fundamentals', {}).get('Current Price', 'N/A'),
            'target_price': prediction.get('target_7d', 'N/A'),
            # Actual metrics from analysis
            'return_7d': prediction.get('return_7d', 'N/A'),
            'return_30d': prediction.get('return_30d', 'N/A'),
            'model_accuracy': prediction.get('model_accuracy_7d', 'N/A'),
            'rsi': technicals.get('rsi', 'N/A'),
            'macd': technicals.get('macd', 'N/A'),
            'volume_ratio': technicals.get('volume_ratio', 'N/A'),
            'sentiment_label': sentiment.get('label', 'N/A'),
            'sentiment_score': sentiment.get('score', 0),
            'verdict': verdict.get('recommendation', 'N/A'),
            'verdict_class': verdict.get('verdict_class', 'neutral')
        }
    
    def _synthesize_portfolio_analysis(self, analytics: Dict) -> Dict:
        """Synthesize portfolio-level analysis"""
        if 'error' in analytics:
            return {'error': analytics['error'], 'action': 'NO_ACTION'}
        
        # Handle case when user has no portfolio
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
                'risk_factors': []
            }
        
        holdings = analytics.get('holdings', [])
        total_value = analytics.get('total_value', 0)
        
        # Analyze each holding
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
            'key_factors': [
                {
                    'factor': 'Portfolio Diversification',
                    'detail': f"{len(holdings)} holdings across portfolio",
                    'impact': 'POSITIVE' if len(holdings) >= 3 else 'NEUTRAL'
                }
            ],
            'risk_factors': []
        }
    
    def _synthesize_risk_assessment(self, analytics: Dict) -> Dict:
        """Synthesize risk assessment"""
        return {
            'action': 'RISK_REVIEW',
            'confidence': 'MEDIUM',
            'confidence_score': 65,
            'key_factors': [],
            'risk_factors': analytics.get('portfolio_risk', {})
        }
    
    def _synthesize_market_overview(self, analytics: Dict) -> Dict:
        """Synthesize market overview"""
        market_indicators = analytics.get('market_indicators', [])
        
        bullish_count = sum(1 for m in market_indicators if m.get('trend') == 'BULLISH')
        bearish_count = sum(1 for m in market_indicators if m.get('trend') == 'BEARISH')
        
        if bullish_count > bearish_count:
            sentiment = 'BULLISH'
            message = 'Market shows positive momentum'
        elif bearish_count > bullish_count:
            sentiment = 'BEARISH'
            message = 'Market facing headwinds'
        else:
            sentiment = 'MIXED'
            message = 'Market in consolidation phase'
        
        return {
            'action': 'MARKET_INFO',
            'confidence': 'MEDIUM',
            'confidence_score': 60,
            'market_sentiment': sentiment,
            'key_factors': [
                {
                    'factor': 'Market Trend',
                    'detail': message,
                    'impact': 'NEUTRAL'
                }
            ],
            'risk_factors': []
        }
    
    def _synthesize_investment_plan(self, analytics: Dict) -> Dict:
        """Synthesize investment recommendations"""
        amount = analytics.get('amount', 0)
        regime = analytics.get('market_context', 'NEUTRAL')
        
        return {
            'action': 'INVESTMENT_PLAN',
            'confidence': 'MEDIUM',
            'confidence_score': 65,
            'amount': amount,
            'market_context': regime,
            'key_factors': [
                {
                    'factor': 'Investment Amount',
                    'detail': f"₹{amount:,.0f} available for investment",
                    'impact': 'NEUTRAL'
                }
            ],
            'risk_factors': []
        }
