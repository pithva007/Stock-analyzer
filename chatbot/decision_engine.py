"""
Decision Intelligence Engine - Synthesizes all analytics into final strategy
Provides explainable, confidence-scored recommendations with risk awareness
"""
import logging
from typing import Dict, List, Tuple, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class DecisionIntelligenceEngine:
    """
    The brain of the chatbot - synthesizes signals from all analytics engines
    into unified, explainable investment decisions with confidence scoring.
    
    Features:
    - Multi-factor weighted scoring
    - Confidence calibration
    - Risk-adjusted recommendations
    - Explanation generation
    """
    
    # Factor weights for decision scoring
    FACTOR_WEIGHTS = {
        'prediction': 0.30,      # ML price prediction
        'technical': 0.25,       # Technical indicators
        'risk': 0.20,            # Risk assessment
        'regime': 0.15,          # Market regime
        'sentiment': 0.10        # News sentiment
    }
    
    # Action thresholds
    THRESHOLDS = {
        'strong_buy': 75,
        'buy': 60,
        'hold_upper': 55,
        'hold_lower': 45,
        'sell': 40,
        'strong_sell': 25
    }
    
    def __init__(self):
        self.decision_log = []
    
    def generate_decision(self, analytics_data: Dict, intent: str, 
                         entities: Dict) -> Dict:
        """
        Generate unified investment decision from analytics data.
        
        Args:
            analytics_data: Aggregated data from QueryRouter
            intent: User's intent type
            entities: Extracted entities (ticker, amount, etc.)
            
        Returns:
            Decision dict with action, confidence, explanation, and risk factors
        """
        try:
            # Extract scores from each analytics source
            scores = self._extract_factor_scores(analytics_data)
            
            # Calculate weighted composite score
            composite_score = self._calculate_composite_score(scores)
            
            # Determine action based on score
            action = self._determine_action(composite_score)
            
            # Calculate confidence level
            confidence = self._calculate_confidence(scores)
            
            # Generate key factors (positive signals)
            key_factors = self._extract_key_factors(analytics_data, scores)
            
            # Generate risk factors (concerns)
            risk_factors = self._extract_risk_factors(analytics_data, scores)
            
            # Build decision object
            decision = {
                'action': action,
                'confidence': self._confidence_label(confidence),
                'confidence_score': round(confidence, 1),
                'composite_score': round(composite_score, 1),
                'key_factors': key_factors,
                'risk_factors': risk_factors,
                'factor_breakdown': self._format_factor_breakdown(scores),
                'timestamp': datetime.now().isoformat(),
                'decision_id': f"DEC_{datetime.now().strftime('%Y%m%d%H%M%S')}"
            }
            
            # Add price targets if available
            if 'prediction' in analytics_data:
                pred = analytics_data['prediction']
                decision['current_price'] = pred.get('current_price', 'N/A')
                decision['target_price'] = pred.get('predictions', {}).get('Target_7D', 'N/A')
                decision['expected_return'] = pred.get('predictions', {}).get('Return_7D', 'N/A')
            
            # Add market context
            if 'regime' in analytics_data:
                regime_data = analytics_data['regime']
                decision['market_regime'] = regime_data.get('current_regime', 'NEUTRAL')
            
            # Log decision for audit trail
            self._log_decision(decision, entities.get('ticker'), analytics_data)
            
            return decision
            
        except Exception as e:
            logger.error(f"Decision generation error: {e}", exc_info=True)
            return {
                'action': 'HOLD',
                'confidence': 'LOW',
                'confidence_score': 30,
                'key_factors': [],
                'risk_factors': [{'detail': f'Analysis error: {str(e)}'}],
                'error': str(e)
            }
    
    def _extract_factor_scores(self, analytics_data: Dict) -> Dict[str, float]:
        """Extract normalized scores (0-100) from each analytics source."""
        scores = {}
        
        # 1. Prediction Score (from ML model)
        if 'prediction' in analytics_data:
            pred = analytics_data['prediction']
            confidence = pred.get('confidence', 50)
            verdict_class = pred.get('verdict_class', 'wait')
            
            if verdict_class == 'buy':
                scores['prediction'] = min(85, confidence + 20)
            elif verdict_class == 'sell':
                scores['prediction'] = max(15, 50 - confidence/2)
            else:
                scores['prediction'] = 50
        
        # 2. Technical Score (from indicators)
        if 'prediction' in analytics_data:
            pred = analytics_data['prediction']
            tech = pred.get('technical_indicators', {})
            rsi = float(tech.get('RSI', '50').replace('%', ''))
            
            # RSI-based scoring
            if rsi < 30:
                scores['technical'] = 75  # Oversold = bullish
            elif rsi > 70:
                scores['technical'] = 25  # Overbought = bearish
            else:
                scores['technical'] = 50 + (50 - rsi)/2  # Scale around neutral
        
        # 3. Risk Score (inverse - lower risk = higher score)
        if 'risk' in analytics_data:
            risk_data = analytics_data['risk']
            risk_rating = risk_data.get('risk_rating', 'MEDIUM')
            
            if risk_rating == 'LOW':
                scores['risk'] = 70
            elif risk_rating == 'HIGH':
                scores['risk'] = 30
            else:
                scores['risk'] = 50
        
        # 4. Market Regime Score
        if 'regime' in analytics_data:
            regime = analytics_data['regime']
            current = regime.get('current_regime', 'NEUTRAL')
            
            if current in ['BULL', 'BULLISH']:
                scores['regime'] = 75
            elif current in ['BEAR', 'BEARISH']:
                scores['regime'] = 25
            else:
                scores['regime'] = 50
        
        # 5. Sentiment Score
        if 'sentiment' in analytics_data:
            sent = analytics_data['sentiment']
            agg = sent.get('aggregate_sentiment', {})
            label = agg.get('overall_label', 'Neutral')
            
            if 'Positive' in label:
                scores['sentiment'] = 70
            elif 'Negative' in label:
                scores['sentiment'] = 30
            else:
                scores['sentiment'] = 50
        
        # Fill missing with neutral
        for factor in self.FACTOR_WEIGHTS:
            if factor not in scores:
                scores[factor] = 50
        
        return scores
    
    def _calculate_composite_score(self, scores: Dict[str, float]) -> float:
        """Calculate weighted composite score."""
        total = 0
        for factor, weight in self.FACTOR_WEIGHTS.items():
            total += scores.get(factor, 50) * weight
        return total
    
    def _determine_action(self, score: float) -> str:
        """Determine action based on composite score."""
        if score >= self.THRESHOLDS['strong_buy']:
            return 'STRONG_BUY'
        elif score >= self.THRESHOLDS['buy']:
            return 'BUY'
        elif score <= self.THRESHOLDS['strong_sell']:
            return 'STRONG_SELL'
        elif score <= self.THRESHOLDS['sell']:
            return 'SELL'
        else:
            return 'HOLD'
    
    def _calculate_confidence(self, scores: Dict[str, float]) -> float:
        """Calculate confidence based on signal agreement."""
        # Confidence is higher when signals agree
        avg = sum(scores.values()) / len(scores)
        variance = sum((s - avg) ** 2 for s in scores.values()) / len(scores)
        
        # Lower variance = higher confidence
        agreement_factor = max(0, 100 - variance)
        
        # Base confidence from score distance from 50 (neutral)
        direction_confidence = abs(avg - 50) * 2
        
        # Combined confidence
        confidence = (agreement_factor * 0.4 + direction_confidence * 0.6)
        return min(95, max(20, confidence))
    
    def _confidence_label(self, score: float) -> str:
        """Convert confidence score to label."""
        if score >= 75:
            return 'HIGH'
        elif score >= 50:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def _extract_key_factors(self, analytics_data: Dict, 
                            scores: Dict[str, float]) -> List[Dict]:
        """Extract positive/supporting factors."""
        factors = []
        
        # Add factors from prediction
        if 'prediction' in analytics_data:
            pred = analytics_data['prediction']
            
            # Pros from analysis
            for pro in pred.get('pros', [])[:3]:
                factors.append({
                    'factor': 'Technical',
                    'detail': pro,
                    'confidence': 'HIGH' if scores.get('technical', 50) > 60 else 'MEDIUM'
                })
            
            # Prediction insight
            predictions = pred.get('predictions', {})
            if predictions.get('Return_7D'):
                factors.append({
                    'factor': 'AI Prediction',
                    'detail': f"7-Day Target: {predictions.get('Target_7D')} ({predictions.get('Return_7D')})",
                    'confidence': predictions.get('Confidence_7D', 'MEDIUM')
                })
        
        return factors[:5]
    
    def _extract_risk_factors(self, analytics_data: Dict,
                             scores: Dict[str, float]) -> List[Dict]:
        """Extract risk factors and concerns."""
        risks = []
        
        # Add cons from prediction
        if 'prediction' in analytics_data:
            pred = analytics_data['prediction']
            
            for con in pred.get('cons', [])[:3]:
                risks.append({
                    'risk': 'Technical',
                    'detail': con,
                    'severity': 'HIGH' if scores.get('technical', 50) < 40 else 'MEDIUM'
                })
        
        # Add regime risk if bearish
        if scores.get('regime', 50) < 40:
            risks.append({
                'risk': 'Market',
                'detail': 'Market regime is bearish - increased downside risk',
                'severity': 'HIGH'
            })
        
        # Add volatility risk
        if scores.get('risk', 50) < 40:
            risks.append({
                'risk': 'Volatility',
                'detail': 'High volatility detected - expect price swings',
                'severity': 'MEDIUM'
            })
        
        return risks[:5]
    
    def _format_factor_breakdown(self, scores: Dict[str, float]) -> Dict:
        """Format factor breakdown for transparency."""
        return {
            'prediction_score': round(scores.get('prediction', 50), 1),
            'technical_score': round(scores.get('technical', 50), 1),
            'risk_score': round(scores.get('risk', 50), 1),
            'regime_score': round(scores.get('regime', 50), 1),
            'sentiment_score': round(scores.get('sentiment', 50), 1)
        }
    
    def _log_decision(self, decision: Dict, ticker: Optional[str], 
                     analytics_data: Dict):
        """Log decision for audit trail and learning."""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'ticker': ticker,
            'action': decision.get('action'),
            'confidence': decision.get('confidence_score'),
            'composite_score': decision.get('composite_score')
        }
        self.decision_log.append(log_entry)
        
        # Keep only last 100 decisions
        if len(self.decision_log) > 100:
            self.decision_log = self.decision_log[-100:]
        
        logger.info(f"Decision logged: {ticker} -> {decision.get('action')} "
                   f"(score: {decision.get('composite_score')})")
    
    def get_decision_stats(self) -> Dict:
        """Get statistics on recent decisions."""
        if not self.decision_log:
            return {'total_decisions': 0}
        
        actions = [d['action'] for d in self.decision_log]
        return {
            'total_decisions': len(self.decision_log),
            'buy_signals': actions.count('BUY') + actions.count('STRONG_BUY'),
            'sell_signals': actions.count('SELL') + actions.count('STRONG_SELL'),
            'hold_signals': actions.count('HOLD'),
            'avg_confidence': sum(d['confidence'] for d in self.decision_log) / len(self.decision_log)
        }
