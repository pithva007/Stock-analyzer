"""
Chat Orchestrator - Main coordinator for conversational AI
"""
import logging
from typing import Dict, Optional
from datetime import datetime
from .intent_classifier import IntentClassifier, Intent
from .query_router import QueryRouter
from .response_synthesizer import ResponseSynthesizer
from .nlg_generator import NLGGenerator
from .decision_engine import DecisionIntelligenceEngine

logger = logging.getLogger(__name__)


class ConversationContext:
    """Manages conversation history and context"""
    
    def __init__(self, session_id: str, owner_user_id: Optional[int] = None):
        self.session_id = session_id
        self.owner_user_id = owner_user_id
        self.history = []
        self.last_ticker = None
        self.last_intent = None
        self.created_at = datetime.now()
    
    def add_turn(self, user_message: str, bot_response: str, metadata: Dict):
        """Add a conversation turn"""
        self.history.append({
            'user': user_message,
            'bot': bot_response,
            'timestamp': datetime.now().isoformat(),
            'metadata': metadata
        })
        
        # Update context tracking
        if 'ticker' in metadata.get('entities', {}):
            self.last_ticker = metadata['entities']['ticker']
        self.last_intent = metadata.get('intent')
        
        # Keep only last 10 turns
        if len(self.history) > 10:
            self.history = self.history[-10:]
    
    def get_context_dict(self) -> Dict:
        """Get context as dictionary for intent classification"""
        return {
            'last_ticker': self.last_ticker,
            'last_intent': self.last_intent,
            'history_length': len(self.history)
        }


class ChatOrchestrator:
    """
    Main orchestrator for the chatbot
    Coordinates intent classification, analytics routing, and response generation
    """
    
    def __init__(self, prediction_fn, risk_analyzer, market_regime, 
                 sentiment_analyzer, portfolio_optimizer, trading_signals=None,
                 goal_planner=None, history_fetcher=None, news_fetcher=None):
        """
        Initialize orchestrator with analytics engines
        """
        self.intent_classifier = IntentClassifier()
        self.query_router = QueryRouter(
            prediction_fn=prediction_fn,
            risk_analyzer=risk_analyzer,
            market_regime=market_regime,
            sentiment_analyzer=sentiment_analyzer,
            portfolio_optimizer=portfolio_optimizer,
            trading_signals=trading_signals,
            goal_planner=goal_planner,
            history_fetcher=history_fetcher,
            news_fetcher=news_fetcher,
        )
        self.synthesizer = ResponseSynthesizer()
        self.decision_engine = DecisionIntelligenceEngine()  # Decision Intelligence Engine
        self.nlg = NLGGenerator()
        
        # Session management (in-memory, bounded to prevent unbounded growth)
        self.sessions: Dict[str, ConversationContext] = {}
        self.max_sessions = 500
    
    def process_query(self, user_message: str, session_id: str, 
                     user_portfolio: Optional[Dict] = None,
                     owner_user_id: Optional[int] = None) -> Dict:
        """
        Process user query and generate response
        
        Args:
            user_message: Natural language query from user
            session_id: Unique session identifier
            user_portfolio: User's portfolio holdings (optional)
            
        Returns:
            Response dictionary with message, action, insights, etc.
        """
        try:
            # Get or create session context (enforce ownership when owner_user_id is set)
            context = self._get_or_create_session(session_id, owner_user_id=owner_user_id)
            
            # Step 1: Classify intent
            intent_result = self.intent_classifier.classify(
                user_message, 
                context.get_context_dict()
            )
            
            logger.info(f"Intent classified: {intent_result.intent_type} ({intent_result.confidence})")
            
            # Step 2: Route to analytics
            analytics_data = self.query_router.route(
                intent=intent_result.intent_type,
                entities=intent_result.entities,
                user_portfolio=user_portfolio
            )
            
            # Step 3: Synthesize decision
            decision = self.synthesizer.synthesize(
                analytics_data=analytics_data,
                intent=intent_result.intent_type,
                entities=intent_result.entities
            )
            
            # Step 4: Generate natural language response
            response_text = self.nlg.generate(
                decision=decision,
                intent=intent_result.intent_type,
                entities=intent_result.entities
            )
            
            # Step 5: Generate follow-up prompts
            follow_up_prompts = self.nlg.generate_follow_up_prompts(
                intent=intent_result.intent_type,
                entities=intent_result.entities
            )
            
            # Build response
            response = {
                'response': response_text,
                'action': decision.get('action', 'HOLD'),
                'confidence': decision.get('confidence', 'MEDIUM'),
                'confidence_score': decision.get('confidence_score', 50),
                'intent': intent_result.intent_type,
                'entities': intent_result.entities,
                'key_insights': self._format_insights(decision.get('key_factors', [])),
                'risks': self._format_risks(decision.get('risk_factors', [])),
                'follow_up_prompts': follow_up_prompts,
                'session_id': session_id,
                'timestamp': datetime.now().isoformat()
            }
            
            # Update conversation context
            context.add_turn(
                user_message=user_message,
                bot_response=response_text,
                metadata={
                    'intent': intent_result.intent_type,
                    'entities': intent_result.entities,
                    'action': decision.get('action')
                }
            )
            
            return response
        
        except PermissionError:
            raise
        except Exception as e:
            logger.error(f"Error processing query: {e}", exc_info=True)
            return {
                'response': f"❌ I encountered an error processing your request: {str(e)}\n\n💡 Please try rephrasing your question or contact support if the issue persists.",
                'action': 'ERROR',
                'confidence': 'LOW',
                'confidence_score': 0,
                'error': str(e),
                'session_id': session_id,
                'timestamp': datetime.now().isoformat()
            }
    
    def _get_or_create_session(self, session_id: str, owner_user_id: Optional[int] = None) -> ConversationContext:
        """Get existing session or create new one, enforcing owner isolation."""
        if session_id in self.sessions:
            ctx = self.sessions[session_id]
            if owner_user_id is not None and ctx.owner_user_id is not None and ctx.owner_user_id != owner_user_id:
                raise PermissionError("Session belongs to another user")
            if ctx.owner_user_id is None and owner_user_id is not None:
                ctx.owner_user_id = owner_user_id
            return ctx
        if len(self.sessions) >= self.max_sessions:
            oldest_key = min(self.sessions, key=lambda k: self.sessions[k].created_at)
            del self.sessions[oldest_key]
        self.sessions[session_id] = ConversationContext(session_id, owner_user_id=owner_user_id)
        return self.sessions[session_id]
    
    def get_conversation_history(self, session_id: str, owner_user_id: Optional[int] = None) -> list:
        """Get conversation history for a session"""
        if session_id in self.sessions:
            ctx = self.sessions[session_id]
            if owner_user_id is not None and ctx.owner_user_id is not None and ctx.owner_user_id != owner_user_id:
                raise PermissionError("Session belongs to another user")
            return ctx.history
        return []
    
    def clear_session(self, session_id: str, owner_user_id: Optional[int] = None) -> bool:
        """Clear a conversation session"""
        if session_id in self.sessions:
            ctx = self.sessions[session_id]
            if owner_user_id is not None and ctx.owner_user_id is not None and ctx.owner_user_id != owner_user_id:
                raise PermissionError("Session belongs to another user")
            del self.sessions[session_id]
            return True
        return False
    
    def get_suggested_prompts(self) -> list:
        """Get suggested prompts for users"""
        return self.intent_classifier.get_suggested_prompts()
    
    def _format_insights(self, factors: list) -> list:
        """Format factors as insights"""
        insights = []
        for factor in factors[:3]:  # Top 3 insights
            if isinstance(factor, dict):
                insights.append({
                    'type': factor.get('factor', 'insight'),
                    'message': factor.get('detail', str(factor)),
                    'confidence': factor.get('confidence', 'MEDIUM')
                })
            elif isinstance(factor, str):
                insights.append({
                    'type': 'insight',
                    'message': factor,
                    'confidence': 'MEDIUM'
                })
        return insights
    
    def _format_risks(self, risk_factors) -> list:
        """Format risk factors safely whether supplied as a list or dict."""
        if not risk_factors:
            return []
        if isinstance(risk_factors, dict):
            risk_items = [
                {'risk': str(k), 'detail': str(v), 'severity': 'MEDIUM'}
                for k, v in risk_factors.items()
            ]
        elif isinstance(risk_factors, list):
            risk_items = risk_factors
        else:
            risk_items = [str(risk_factors)]

        risks = []
        for risk in risk_items[:3]:  # Top 3 risks
            if isinstance(risk, dict):
                risks.append({
                    'type': risk.get('risk', 'risk'),
                    'message': risk.get('detail', str(risk)),
                    'severity': risk.get('severity', 'MEDIUM')
                })
            elif isinstance(risk, str):
                risks.append({
                    'type': 'risk',
                    'message': risk,
                    'severity': 'MEDIUM'
                })
        return risks
