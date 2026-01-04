"""
Query Router - Routes queries to appropriate analytics engines
"""
import logging
from typing import Dict, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class QueryRouter:
    """
    Routes queries to appropriate analytics engines based on intent
    Aggregates results from multiple sources
    """
    
    def __init__(self, 
                 prediction_fn,
                 risk_analyzer,
                 market_regime,
                 sentiment_analyzer,
                 portfolio_optimizer,
                 trading_signals = None):
        """
        Initialize router with analytics engines
        
        Args:
            prediction_fn: Function to get price predictions
            risk_analyzer: Risk analysis module
            market_regime: Market regime detector
            sentiment_analyzer: Sentiment analysis module
            portfolio_optimizer: Portfolio optimization module
            trading_signals: Trading signals engine (optional)
        """
        self.prediction_fn = prediction_fn
        self.risk_analyzer = risk_analyzer
        self.market_regime = market_regime
        self.sentiment_analyzer = sentiment_analyzer
        self.portfolio_optimizer = portfolio_optimizer
        self.trading_signals = trading_signals
    
    def route(self, intent: str, entities: Dict, user_portfolio: Optional[Dict] = None) -> Dict:
        """
        Route query to appropriate analytics engines
        
        Args:
            intent: Classified intent type
            entities: Extracted entities (ticker, amount, etc.)
            user_portfolio: User's current portfolio holdings
            
        Returns:
            Aggregated analytics data
        """
        result = {
            'intent': intent,
            'entities': entities,
            'timestamp': datetime.now().isoformat(),
            'analytics': {}
        }
        
        ticker = entities.get('ticker')
        amount = entities.get('amount')
        
        try:
            # Route based on intent
            if intent in ['BUY_RECOMMENDATION', 'SELL_RECOMMENDATION', 'STOCK_ANALYSIS']:
                if ticker:
                    result['analytics'] = self._get_stock_analytics(ticker)
                else:
                    result['error'] = "No ticker specified. Please mention a stock symbol."
                    
            elif intent == 'PORTFOLIO_ANALYSIS':
                result['analytics'] = self._get_portfolio_analytics(user_portfolio)
                
            elif intent == 'RISK_ASSESSMENT':
                result['analytics'] = self._get_risk_analytics(user_portfolio, ticker)
                
            elif intent == 'MARKET_OVERVIEW':
                result['analytics'] = self._get_market_analytics()
                
            elif intent == 'INVESTMENT_PLANNING':
                result['analytics'] = self._get_investment_plan(user_portfolio, amount)
                
            else:
                result['analytics'] = {'message': 'I can help with stock recommendations, portfolio analysis, and market insights.'}
        
        except Exception as e:
            logger.error(f"Error routing query: {e}")
            result['error'] = f"Unable to process request: {str(e)}"
        
        return result
    
    def _get_stock_analytics(self, ticker: str) -> Dict:
        """Get comprehensive analytics for a stock"""
        analytics = {}
        
        try:
            # Get price prediction from main analysis function
            prediction_data = self.prediction_fn(ticker, 0.0)
            
            if 'error' in prediction_data:
                return {'error': prediction_data['error']}
            
            analytics['prediction'] = {
                'target_7d': prediction_data['predictions']['Target_7D'],
                'return_7d': prediction_data['predictions']['Return_7D'],
                'target_30d': prediction_data['predictions']['Target_30D'],
                'return_30d': prediction_data['predictions']['Return_30D'],
                'action': prediction_data['predictions']['Action'],
                'long_term': prediction_data['predictions']['Long_Term'],
                'model_accuracy_7d': prediction_data['predictions']['Model_Accuracy_7D'],
                'confidence': prediction_data['predictions']['Confidence_7D']
            }
            
            analytics['technicals'] = {
                'rsi': prediction_data['technical_indicators']['RSI'],
                'macd': prediction_data['technical_indicators']['MACD'],
                'stochastic': prediction_data['technical_indicators']['Stochastic_K'],
                'adx': prediction_data['technical_indicators']['ADX'],
                'volume_ratio': prediction_data['technical_indicators']['Volume_Ratio']
            }
            
            analytics['fundamentals'] = prediction_data.get('overview', {})
            
            analytics['sentiment'] = prediction_data.get('sentiment_summary', {
                'label': 'No Data',
                'score': 0,
                'total_news': 0
            })
            
            analytics['verdict'] = {
                'recommendation': prediction_data['verdict'],
                'confidence_score': prediction_data['confidence'],
                'verdict_class': prediction_data['verdict_class']
            }
            
            analytics['pros'] = prediction_data.get('pros', [])
            analytics['cons'] = prediction_data.get('cons', [])
            
            # Determine market regime from prediction signals
            long_term = prediction_data['predictions'].get('Long_Term', 'NEUTRAL')
            analytics['market_regime'] = {
                'current_regime': 'BULLISH' if long_term == 'BULLISH' else 'BEARISH' if long_term == 'BEARISH' else 'NEUTRAL'
            }
            
        except Exception as e:
            logger.error(f"Error getting stock analytics: {e}")
            return {'error': f"Failed to analyze {ticker}: {str(e)}"}
        
        return analytics
    
    def _get_portfolio_analytics(self, user_portfolio: Optional[Dict]) -> Dict:
        """Get portfolio-level analytics"""
        # Check if portfolio has holdings
        has_holdings = user_portfolio and user_portfolio.get('holdings') and len(user_portfolio.get('holdings', [])) > 0
        
        if not has_holdings:
            # Return helpful guidance instead of error
            return {
                'no_portfolio': True,
                'guidance': {
                    'message': 'You don\'t have any holdings uploaded yet.',
                    'suggestions': [
                        'Upload your portfolio using the Import button on the dashboard',
                        'Or ask me about specific stocks like "Should I buy TCS?"',
                        'I can also provide market overview or investment planning advice'
                    ],
                    'quick_actions': [
                        'Should I buy TCS?',
                        'What\'s the market outlook?',
                        'Where should I invest ₹50,000?'
                    ]
                }
            }
        
        analytics = {}
        
        try:
            # Analyze each holding
            holdings_analysis = []
            for holding in user_portfolio['holdings']:
                ticker = holding['ticker']
                stock_data = self._get_stock_analytics(ticker)
                holdings_analysis.append({
                    'ticker': ticker,
                    'quantity': holding['quantity'],
                    'avg_price': holding['avg_price'],
                    'current_analysis': stock_data
                })
            
            analytics['holdings'] = holdings_analysis
            
            # Portfolio-level metrics
            total_value = sum(h['quantity'] * h.get('current_price', h['avg_price']) 
                            for h in user_portfolio['holdings'])
            analytics['total_value'] = total_value
            analytics['cash_balance'] = user_portfolio.get('cash_balance', 0)
            
        except Exception as e:
            logger.error(f"Error analyzing portfolio: {e}")
            analytics['error'] = str(e)
        
        return analytics
    
    def _get_risk_analytics(self, user_portfolio: Optional[Dict], ticker: Optional[str]) -> Dict:
        """Get risk assessment"""
        analytics = {}
        
        try:
            if ticker:
                # Risk for specific stock
                stock_data = self._get_stock_analytics(ticker)
                analytics['stock_risk'] = {
                    'ticker': ticker,
                    'volatility': stock_data.get('technicals', {}).get('adx', 'N/A'),
                    'risk_factors': stock_data.get('cons', [])
                }
            
            if user_portfolio:
                # Portfolio risk
                analytics['portfolio_risk'] = {
                    'diversification': len(user_portfolio.get('holdings', [])),
                    'message': 'Risk analysis in progress'
                }
        
        except Exception as e:
            logger.error(f"Error in risk assessment: {e}")
            analytics['error'] = str(e)
        
        return analytics
    
    def _get_market_analytics(self) -> Dict:
        """Get overall market overview"""
        analytics = {}
        
        try:
            # Analyze major indices as proxy for market
            major_stocks = ['NIFTY50.NS', 'RELIANCE.NS', 'TCS.NS']
            market_data = []
            
            for ticker in major_stocks:
                try:
                    data = self._get_stock_analytics(ticker)
                    market_data.append({
                        'ticker': ticker,
                        'trend': data.get('prediction', {}).get('long_term', 'N/A'),
                        'sentiment': data.get('sentiment', {}).get('label', 'N/A')
                    })
                except:
                    pass
            
            analytics['market_indicators'] = market_data
            analytics['overall_sentiment'] = 'Mixed'  # Calculate from data
            
        except Exception as e:
            logger.error(f"Error getting market overview: {e}")
            analytics['error'] = str(e)
        
        return analytics
    
    def _get_investment_plan(self, user_portfolio: Optional[Dict], amount: Optional[float]) -> Dict:
        """Get investment recommendations for new capital"""
        analytics = {}
        
        try:
            if not amount:
                return {'error': 'Please specify the investment amount'}
            
            analytics['amount'] = amount
            analytics['recommendation'] = {
                'message': f'For ₹{amount:,.0f}, I recommend a diversified approach',
                'suggested_allocation': []
            }
            
            # Default market context without calling external engine
            analytics['market_context'] = 'NEUTRAL'
            
        except Exception as e:
            logger.error(f"Error in investment planning: {e}")
            analytics['error'] = str(e)
        
        return analytics
