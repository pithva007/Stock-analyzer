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
    # NOTE: RISK_ASSESSMENT precedes PORTFOLIO_ANALYSIS so "How risky is my portfolio?"
    # routes to risk assessment rather than general portfolio analysis.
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
        'RISK_ASSESSMENT': [
            r'(?:how )?risk(?:y|ier)',
            r'(?:risk|volatility).*(?:portfolio|stock)',
            r'\brisks?\s+(?:of|for|in)\b',
            r'\b(?:risk|risks|volatility)\b',
            r'safe.*(?:investment|portfolio)',
            r'what are the risks',
        ],
        'PORTFOLIO_ANALYSIS': [
            r'(?:how|what).*(?:is|are) my portfolio',
            r'analyze my (?:portfolio|holdings)',
            r'portfolio (?:analysis|performance|review)',
            r'my (?:stocks|investments)',
        ],
        'MARKET_OVERVIEW': [
            r'market (?:status|condition|overview|outlook)',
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
    
    # Amount patterns (currency, Indian units, or invest-context bare integer)
    AMOUNT_PATTERNS = [
        r'₹\s*([\d,]+)',
        r'([\d,]+)\s*(?:rupees|rs|inr)\b',
        r'([\d,]+)\s*(?:thousand|lakh|crore)\b',
        r'invest(?:\s+\w+){0,3}\s+([\d,]{3,})\b',
    ]
    
    # Common words to exclude from ticker detection
    EXCLUDED_WORDS = {
        'SHOULD', 'TODAY', 'BUY', 'SELL', 'HOLD', 'THE', 'FOR', 'AND', 'NOW',
        'GOOD', 'BAD', 'WHAT', 'HOW', 'WHY', 'WHEN', 'WHERE', 'WHICH', 'MY',
        'IS', 'ARE', 'THIS', 'THAT', 'INVEST', 'INVESTMENT', 'INVESTMENTS',
        'STOCK', 'STOCKS', 'SHARE', 'SHARES', 'PORTFOLIO', 'HOLDINGS', 'MARKET',
        'ANALYSIS', 'ANALYZE', 'RISK', 'RISKS', 'RISKY', 'RISKIER', 'VOLATILITY',
        'SAFE', 'TELL', 'ME', 'ABOUT', 'IT', 'CAN', 'DO', 'YOU', 'LIKE', 'SAVE',
        'MONEY', 'PUT', 'CASH', 'TO', 'IN', 'ON', 'OF', 'WITH', 'FROM', 'INTO',
        'EXPLAIN', 'YOUR', 'DECISION', 'RECOMMENDATION', 'REASON', 'RATIONALE',
        'OUTLOOK', 'STATUS', 'CONDITION', 'OVERVIEW', 'PERFORMANCE', 'REVIEW',
        'HELLO', 'HI', 'HEY', 'HELP', 'PLEASE', 'THANKS', 'THANK', 'DOING',
        'PERFORMING', 'TIME', 'OPTIONS', 'MORE', 'COMPARE', 'SIMILAR', 'SWITCH',
        'ALLOCATION', 'DEFAULT', 'RESULT', 'HAPPENING', 'RUPEES', 'RS', 'INR',
        'LAKH', 'CRORE', 'THOUSAND',
    }
    
    KNOWN_STOCKS = [
        'HDFCBANK', 'ICICIBANK', 'TATASTEEL', 'BHARTIARTL', 'RELIANCE',
        'BAJFINANCE', 'COALINDIA', 'SUNPHARMA', 'AXISBANK', 'KOTAKBANK',
        'ADANIENT', 'ADANIPORTS', 'BANKNIFTY', 'HCLTECH', 'ZOMATO',
        'WIPRO', 'MARUTI', 'IREDA', 'NIFTY', 'INFY', 'HDFC', 'ICICI',
        'SBIN', 'ONGC', 'NHPC', 'NTPC', 'TATA', 'TCS', 'ITC', 'SBI', 'LT',
    ]

    def classify(self, query: str, context: Optional[Dict] = None) -> Intent:
        """
        Classify user intent from query
        """
        query_lower = query.lower()
        entities = {}

        # Extract explicit ticker symbol from query first
        ticker = self._extract_ticker(query)
        if ticker:
            entities['ticker'] = ticker

        # Extract amount
        amount = self._extract_amount(query)
        if amount:
            entities['amount'] = amount

        # Match intent patterns
        for intent_type, patterns in self.INTENT_PATTERNS.items():
            for pattern in patterns:
                match = re.search(pattern, query_lower)
                if match:
                    if match.groups() and not entities.get('ticker'):
                        potential_ticker = match.group(1).upper()
                        if (
                            len(potential_ticker) >= 2
                            and not potential_ticker.replace(',', '').isdigit()
                            and potential_ticker not in self.EXCLUDED_WORDS
                        ):
                            entities['ticker'] = self._normalize_ticker(potential_ticker)

                    # Only inherit last_ticker for follow-up stock/risk intents
                    if (
                        not entities.get('ticker')
                        and context
                        and context.get('last_ticker')
                        and intent_type in ('BUY_RECOMMENDATION', 'SELL_RECOMMENDATION', 'STOCK_ANALYSIS', 'EXPLANATION_REQUEST')
                    ):
                        entities['ticker'] = context['last_ticker']

                    return Intent(
                        intent_type=intent_type,
                        confidence=0.9,
                        entities=entities,
                        raw_query=query,
                    )

        if not entities.get('ticker') and context and context.get('last_ticker'):
            entities['ticker'] = context['last_ticker']

        return Intent(
            intent_type='GENERAL_QUERY',
            confidence=0.5,
            entities=entities,
            raw_query=query,
        )
    
    def _extract_ticker(self, query: str) -> Optional[str]:
        """Extract ticker symbol from query using word boundaries."""
        query_upper = query.upper()

        # First, try explicit known stock symbols with word boundaries
        for stock in self.KNOWN_STOCKS:
            if re.search(rf'\b{re.escape(stock)}\b', query_upper):
                return self._normalize_ticker(stock)

        # Then try general ticker pattern, excluding common words
        for pattern in self.TICKER_PATTERNS:
            for match in re.finditer(pattern, query_upper):
                ticker = match.group(1)
                if ticker not in self.EXCLUDED_WORDS and len(ticker) >= 2:
                    return self._normalize_ticker(ticker)

        return None
    
    def _normalize_ticker(self, ticker: str) -> str:
        """Normalize ticker to Yahoo Finance format"""
        ticker = ticker.upper().strip()
        if ticker == 'NIFTY':
            return '^NSEI'
        if ticker == 'BANKNIFTY':
            return '^NSEBANK'
        if not ticker.startswith('^') and not ticker.endswith('.NS') and not ticker.endswith('.BO'):
            ticker += '.NS'
        return ticker
    
    def _extract_amount(self, query: str) -> Optional[float]:
        """Extract investment amount from query"""
        for pattern in self.AMOUNT_PATTERNS:
            match = re.search(pattern, query, re.IGNORECASE)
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
