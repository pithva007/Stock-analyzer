"""
Intent Classifier - Detects user intent from natural language queries
"""
import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class Intent:
    """Classified intent with metadata"""
    intent_type: str
    confidence: float
    entities: Dict[str, any]
    raw_query: str


class IntentClassifier:
    """
    Pattern-based intent classification for financial queries
    Detects user intent and extracts entities (ticker, amount, timeframe)
    """
    
    # Intent categories
    INTENT_TYPES = {
        'BUY_RECOMMENDATION': 'User wants to know if they should buy a stock',
        'SELL_RECOMMENDATION': 'User wants to know if they should sell a stock',
        'PORTFOLIO_ANALYSIS': 'User wants portfolio analysis',
        'RISK_ASSESSMENT': 'User wants risk evaluation',
        'MARKET_OVERVIEW': 'User wants market status',
        'INVESTMENT_PLANNING': 'User wants investment advice for new capital',
        'EXPLANATION_REQUEST': 'User wants explanation of previous recommendation',
        'STOCK_ANALYSIS': 'User wants general stock analysis',
        'GENERAL_QUERY': 'General financial question'
    }
    
    # Pattern definitions for intent matching
    INTENT_PATTERNS = {
        'BUY_RECOMMENDATION': [
            r'should (?:i|we) buy\s+(\w+)',
            r'(?:is|are)\s+(\w+)\s+(?:a )?good (?:buy|investment)',
            r'recommend.*buy.*(\w+)',
            r'buy\s+(\w+)\s+(?:now|today)',
            r'good time to buy\s+(\w+)',
        ],
        'SELL_RECOMMENDATION': [
            r'should (?:i|we) sell\s+(\w+)',
            r'exit.*(?:position|stock).*(\w+)',
            r'book profit.*(\w+)',
            r'sell\s+(\w+)\s+(?:now|today)',
        ],
        'PORTFOLIO_ANALYSIS': [
            r'(?:how|what).*(?:is|are) my portfolio',
            r'analyze my (?:portfolio|holdings)',
            r'portfolio (?:analysis|performance|review)',
            r'my (?:stocks|investments)',
        ],
        'RISK_ASSESSMENT': [
            r'(?:how )?risk(?:y|ier)',
            r'(?:risk|volatility).*(?:portfolio|stock)',
            r'safe.*(?:investment|portfolio)',
        ],
        'MARKET_OVERVIEW': [
            r'market (?:status|condition|overview)',
            r'how(?:\'s| is) the market',
            r'what(?:\'s| is) happening (?:in|with) (?:the )?market',
        ],
        'INVESTMENT_PLANNING': [
            r'(?:what|where) (?:should|can) (?:i|we) invest.*₹?([\d,]+)',
            r'invest.*₹?([\d,]+)',
            r'₹?([\d,]+).*(?:invest|put)',
            r'what (?:to )?do with.*₹?([\d,]+)',
        ],
        'EXPLANATION_REQUEST': [
            r'why (?:did you|should)',
            r'explain.*(?:recommendation|decision|choice)',
            r'(?:reason|rationale) (?:for|behind)',
        ],
        'STOCK_ANALYSIS': [
            r'(?:analyze|analysis|tell me about)\s+(\w+)',
            r'(?:how|what).*(?:is|are)\s+(\w+)\s+(?:doing|performing)',
            r'(\w+)\s+(?:stock|share)',
        ],
    }
    
    # Ticker patterns (Indian stocks)
    TICKER_PATTERNS = [
        r'\b([A-Z]{2,}(?:\.NS|\.BO)?)\b',  # RELIANCE.NS or RELIANCE
        r'\b(TCS|INFY|WIPRO|HDFC|ICICI|SBI|ITC|RELIANCE|TATASTEEL|TATA)\b',
    ]
    
    # Amount patterns 
    AMOUNT_PATTERNS = [
        r'₹\s*([\d,]+)',
        r'([\d,]+)\s*(?:rupees|rs|inr)',
        r'([\d,]+)\s*(?:thousand|lakh|crore)',
    ]
    
    # Common words to exclude from ticker detection
    EXCLUDED_WORDS = {
        'SHOULD', 'TODAY', 'BUY', 'SELL', 'HOLD', 'THE', 'FOR', 'AND', 'NOW',
        'GOOD', 'BAD', 'WHAT', 'HOW', 'WHY', 'WHEN', 'WHERE', 'WHICH', 'MY',
        'IS', 'ARE', 'THIS', 'THAT', 'INVEST', 'STOCK', 'STOCKS', 'SHARE',
        'PORTFOLIO', 'MARKET', 'ANALYSIS', 'ANALYZE', 'RISK', 'RISKY'
    }
    
    def classify(self, query: str, context: Optional[Dict] = None) -> Intent:
        """
        Classify user intent from query
        
        Args:
            query: Natural language query from user
            context: Previous conversation context
            
        Returns:
            Intent object with classification and entities
        """
        query_lower = query.lower()
        entities = {}
        
        # Extract ticker symbol FIRST (prioritize explicit ticker detection)
        ticker = self._extract_ticker(query)
        if ticker:
            entities['ticker'] = ticker
        elif context and context.get('last_ticker'):
            # Use ticker from context if not found in query
            entities['ticker'] = context['last_ticker']
        
        # Extract amount
        amount = self._extract_amount(query)
        if amount:
            entities['amount'] = amount
        
        # Match intent patterns
        for intent_type, patterns in self.INTENT_PATTERNS.items():
            for pattern in patterns:
                match = re.search(pattern, query_lower)
                if match:
                    # Only extract ticker from pattern if we don't already have one
                    if match.groups() and not entities.get('ticker'):
                        potential_ticker = match.group(1).upper()
                        # Filter out common words
                        if len(potential_ticker) >= 2 and potential_ticker not in self.EXCLUDED_WORDS:
                            entities['ticker'] = self._normalize_ticker(potential_ticker)
                    
                    return Intent(
                        intent_type=intent_type,
                        confidence=0.9,
                        entities=entities,
                        raw_query=query
                    )
        
        # Default to general query if no pattern matched
        return Intent(
            intent_type='GENERAL_QUERY',
            confidence=0.5,
            entities=entities,
            raw_query=query
        )
    
    def _extract_ticker(self, query: str) -> Optional[str]:
        """Extract ticker symbol from query"""
        query_upper = query.upper()
        
        # First, try to find known stock symbols explicitly
        known_stocks = ['TCS', 'INFY', 'WIPRO', 'HDFCBANK', 'ICICIBANK', 
                       'RELIANCE', 'ITC', 'TATASTEEL', 'SBIN', 'BHARTIARTL',
                       'HDFC', 'ICICI', 'SBI', 'TATA', 'NIFTY', 'BANKNIFTY',
                       'ZOMATO', 'IREDA', 'NHPC', 'NTPC', 'ONGC', 'COALINDIA',
                       'MARUTI', 'BAJFINANCE', 'HCLTECH', 'SUNPHARMA', 'LT',
                       'AXISBANK', 'KOTAKBANK', 'ADANIENT', 'ADANIPORTS']
        
        for stock in known_stocks:
            if stock in query_upper:
                return self._normalize_ticker(stock)
        
        # Then try pattern matching, excluding common words
        for pattern in self.TICKER_PATTERNS:
            for match in re.finditer(pattern, query_upper):
                ticker = match.group(1)
                # Skip common English words
                if ticker not in self.EXCLUDED_WORDS and len(ticker) >= 2:
                    return self._normalize_ticker(ticker)
        
        return None
    
    def _normalize_ticker(self, ticker: str) -> str:
        """Normalize ticker to Yahoo Finance format"""
        ticker = ticker.upper().strip()
        
        # Add .NS suffix if not present
        if not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            # Check if it's a known Indian stock
            known_stocks = ['TCS', 'INFY', 'WIPRO', 'HDFCBANK', 'ICICIBANK', 
                          'RELIANCE', 'ITC', 'TATASTEEL', 'SBIN', 'BHARTIARTL']
            if ticker in known_stocks or len(ticker) >= 2:
                ticker += '.NS'
        
        return ticker
    
    def _extract_amount(self, query: str) -> Optional[float]:
        """Extract investment amount from query"""
        for pattern in self.AMOUNT_PATTERNS:
            match = re.search(pattern, query)
            if match:
                amount_str = match.group(1).replace(',', '')
                try:
                    amount = float(amount_str)
                    
                    # Handle Indian number system
                    if 'lakh' in query.lower():
                        amount *= 100000
                    elif 'crore' in query.lower():
                        amount *= 10000000
                    elif 'thousand' in query.lower():
                        amount *= 1000
                    
                    return amount
                except ValueError:
                    pass
        return None
    
    def get_suggested_prompts(self) -> List[str]:
        """Get suggested prompts for users"""
        return [
            "Should I buy TCS today?",
            "Analyze my portfolio risk",
            "What's the market outlook?",
            "Where should I invest ₹50,000?",
            "Is RELIANCE a good buy?",
            "Should I sell INFY?",
            "How is my portfolio performing?",
        ]
