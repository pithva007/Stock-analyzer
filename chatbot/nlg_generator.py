"""
Natural Language Generator - Conversational responses using actual stock analysis
"""
from typing import Dict, List


class NLGGenerator:
    """
    Generate conversational responses using actual analysis data
    """
    
    DISCLAIMER = "_⚠️ AI analysis. Not financial advice._"
    
    def generate(self, decision: Dict, intent: str, entities: Dict) -> str:
        """Generate conversational response using actual analysis data"""
        action = decision.get('action', 'HOLD')
        ticker = entities.get('ticker', 'the stock')
        
        # Handle errors
        if 'error' in decision:
            return f"Hey! I couldn't analyze that stock. {decision['error']}\n\nTry asking about TCS, RELIANCE, or INFY instead!"
        
        # Handle no portfolio
        if action == 'NO_PORTFOLIO':
            return self._generate_no_portfolio_response(decision)
        
        # Generate conversational response based on action
        if action in ['STRONG_BUY', 'BUY', 'HOLD', 'SELL', 'STRONG_SELL', 'HOLD_POSITION']:
            return self._generate_stock_response(decision, action, ticker)
        elif action == 'PORTFOLIO_REVIEW':
            return self._generate_portfolio_response(decision)
        elif action == 'MARKET_INFO':
            return self._generate_market_response(decision)
        elif action == 'INVESTMENT_PLAN':
            return self._generate_investment_response(decision)
        else:
            return f"I've analyzed your request. My verdict: {action}.\n\n{self.DISCLAIMER}"
    
    def _generate_stock_response(self, decision: Dict, action: str, ticker: str) -> str:
        """Generate conversational stock analysis response"""
        
        # Get all the actual data
        return_7d = decision.get('return_7d', 'N/A')
        return_30d = decision.get('return_30d', 'N/A')
        rsi = decision.get('rsi', 'N/A')
        macd = decision.get('macd', 'N/A')
        current_price = decision.get('current_price', 'N/A')
        target_price = decision.get('target_price', 'N/A')
        model_accuracy = decision.get('model_accuracy', 'N/A')
        sentiment = decision.get('sentiment_label', 'N/A')
        verdict = decision.get('verdict', action)
        confidence = decision.get('confidence_score', 50)
        
        # Build conversational response
        if action == 'STRONG_BUY':
            greeting = f"🚀 Great question about **{ticker}**! This looks very promising!"
            opinion = "I'm seeing strong bullish signals here."
        elif action == 'BUY':
            greeting = f"👍 Hey! Let me tell you about **{ticker}**."
            opinion = "The indicators are looking positive."
        elif action == 'HOLD':
            greeting = f"🤔 Interesting choice, **{ticker}**..."
            opinion = "Signals are mixed right now. I'd wait for clarity."
        elif action == 'SELL':
            greeting = f"⚠️ About **{ticker}**..."
            opinion = "I'm seeing some warning signs here."
        elif action == 'STRONG_SELL':
            greeting = f"🚨 Careful with **{ticker}**!"
            opinion = "Multiple red flags. Consider exiting."
        else:
            greeting = f"📊 Here's my take on **{ticker}**:"
            opinion = "No sell trigger detected. Hold your position."
        
        # Build the response with actual data
        response = f"""{greeting}

{opinion}

**What the data says:**
📈 Expected 7-day return: **{return_7d}**
📊 30-day outlook: {return_30d}
💰 Price: {current_price} → Target: {target_price}

**Technical signals:**
• RSI: {rsi} {'(oversold - good for buying!)' if self._parse_float(rsi) < 30 else '(overbought - be careful)' if self._parse_float(rsi) > 70 else '(neutral zone)'}
• MACD: {macd}
• Sentiment: {sentiment}

**My verdict:** {verdict}
**Confidence:** {confidence}% (Model accuracy: {model_accuracy})

{self.DISCLAIMER}"""
        
        return response
    
    def _generate_no_portfolio_response(self, decision: Dict) -> str:
        """Generate friendly response when no portfolio exists"""
        return f"""Hey! I'd love to analyze your portfolio, but I don't see any holdings yet.

**Here's what you can do:**
1. Click the **Import** button to upload your portfolio
2. Or ask me about specific stocks like:
   • "Should I buy TCS?"
   • "What do you think about RELIANCE?"
   • "Analyze INFY for me"

I'm here to help! 🤖"""
    
    def _generate_portfolio_response(self, decision: Dict) -> str:
        """Generate portfolio analysis response"""
        total = decision.get('total_holdings', 0)
        value = decision.get('total_value', 0)
        strong = decision.get('strong_positions', [])
        weak = decision.get('weak_positions', [])
        score = decision.get('confidence_score', 50)
        
        strong_str = ', '.join(strong) if strong else 'None identified'
        weak_str = ', '.join(weak) if weak else 'None - looking good!'
        
        return f"""📊 **Your Portfolio Analysis**

You have **{total} stocks** worth approximately **₹{value:,.0f}**

**Strong performers:** {strong_str}
**Needs attention:** {weak_str}

**Health Score:** {score}/100

{'Great job! Your portfolio looks healthy.' if score >= 70 else 'Consider rebalancing some positions.' if score >= 50 else 'I recommend reviewing your holdings carefully.'}

{self.DISCLAIMER}"""
    
    def _generate_market_response(self, decision: Dict) -> str:
        """Generate market overview response"""
        sentiment = decision.get('market_sentiment', 'Mixed')
        return f"""🌐 **Market Overview**

Current sentiment: **{sentiment}**

{'Markets look favorable for buying quality stocks.' if sentiment == 'BULLISH' else 'Exercise caution. Consider defensive positions.' if sentiment == 'BEARISH' else 'Markets are range-bound. Good for selective picks.'}

{self.DISCLAIMER}"""
    
    def _generate_investment_response(self, decision: Dict) -> str:
        """Generate investment planning response"""
        amount = decision.get('amount', 0)
        return f"""💰 **Investment Plan for ₹{amount:,.0f}**

Here's my suggestion:
• 50% in large-cap stocks (₹{amount*0.5:,.0f})
• 30% in mid-caps (₹{amount*0.3:,.0f})  
• 20% keep as cash buffer (₹{amount*0.2:,.0f})

Want me to suggest specific stocks? Just ask!

{self.DISCLAIMER}"""
    
    def _parse_float(self, value) -> float:
        """Safely parse float from string"""
        try:
            if isinstance(value, (int, float)):
                return float(value)
            return float(str(value).replace('%', '').replace('+', ''))
        except:
            return 50.0
    
    def generate_follow_up_prompts(self, intent: str, entities: Dict) -> List[str]:
        """Generate contextual follow-up prompts"""
        ticker = entities.get('ticker')
        
        if ticker:
            return [
                f"Tell me more about {ticker}",
                "What are the risks?",
                "Compare with similar stocks"
            ]
        
        return [
            "Should I buy TCS?",
            "Analyze RELIANCE",
            "What's the market outlook?"
        ]
