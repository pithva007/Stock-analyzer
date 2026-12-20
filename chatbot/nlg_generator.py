"""
Natural Language Generator - Conversational responses using actual stock analysis
"""
from typing import Dict, List


class NLGGenerator:
    """Generate conversational responses using actual analysis data."""

    DISCLAIMER = "_⚠️ AI analysis. Not financial advice._"

    def generate(self, decision: Dict, intent: str, entities: Dict) -> str:
        """Generate conversational response using actual analysis data."""
        action = decision.get('action', 'HOLD')
        ticker = entities.get('ticker', 'the stock')

        if 'error' in decision:
            err = decision['error']
            if intent == 'INVESTMENT_PLANNING':
                return f"I couldn't build an investment plan yet: {err}"
            if intent == 'RISK_ASSESSMENT':
                return f"I couldn't complete the risk assessment right now: {err}"
            return f"I couldn't complete that request: {err}"

        if action == 'NO_PORTFOLIO':
            return self._generate_no_portfolio_response(decision)

        if action in ['STRONG_BUY', 'BUY', 'HOLD', 'SELL', 'STRONG_SELL', 'HOLD_POSITION']:
            return self._generate_stock_response(decision, action, ticker)
        elif action == 'PORTFOLIO_REVIEW':
            return self._generate_portfolio_response(decision)
        elif action == 'RISK_REVIEW':
            return self._generate_risk_response(decision)
        elif action == 'MARKET_INFO':
            return self._generate_market_response(decision)
        elif action == 'INVESTMENT_PLAN':
            return self._generate_investment_response(decision)
        else:
            return f"I've analyzed your request. My verdict: {action}.\n\n{self.DISCLAIMER}"

    def _generate_stock_response(self, decision: Dict, action: str, ticker: str) -> str:
        return_7d = decision.get('return_7d', 'N/A')
        return_30d = decision.get('return_30d', 'N/A')
        rsi = decision.get('rsi', 'N/A')
        macd = decision.get('macd', 'N/A')
        current_price = decision.get('current_price', 'N/A')
        target_price = decision.get('target_price', 'N/A')
        model_accuracy = decision.get('model_accuracy', 'N/A')
        sentiment = decision.get('sentiment_label', 'Unavailable')
        verdict = decision.get('verdict', action)
        confidence = decision.get('confidence_score', 50)
        vol = decision.get('annual_volatility')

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

        rsi_val = self._parse_float(rsi)
        rsi_note = (
            '(oversold - potential bounce)' if rsi_val < 30
            else '(overbought - be careful)' if rsi_val > 70
            else '(neutral zone)'
        )
        vol_line = f"\n• Annual Volatility: {vol}%" if vol is not None else ""

        return f"""{greeting}

{opinion}

**What the data says:**
📈 Expected 7-day return: **{return_7d}**
📊 30-day outlook: {return_30d}
💰 Price: {current_price} → Target: {target_price}

**Technical signals:**
• RSI: {rsi} {rsi_note}
• MACD: {macd}
• Sentiment: {sentiment}{vol_line}

**My verdict:** {verdict}
**Score:** {confidence}/100 (Model accuracy: {model_accuracy})

{self.DISCLAIMER}"""

    def _generate_no_portfolio_response(self, decision: Dict) -> str:
        return """Hey! I'd love to analyze your portfolio, but I don't see any holdings yet.

**Here's what you can do:**
1. Click the **Import** button to upload your portfolio
2. Or ask me about specific stocks like:
   • "Should I buy TCS?"
   • "What is the risk of RELIANCE?"
   • "Analyze INFY for me"

I'm here to help! 🤖"""

    def _generate_portfolio_response(self, decision: Dict) -> str:
        total = decision.get('total_holdings', 0)
        value = decision.get('total_value', 0)
        strong = decision.get('strong_positions', [])
        weak = decision.get('weak_positions', [])
        score = decision.get('confidence_score', 50)

        strong_str = ', '.join(strong) if strong else 'None identified'
        weak_str = ', '.join(weak) if weak else 'None - looking good!'

        opt_line = ""
        opt = decision.get('optimization') or {}
        if isinstance(opt, dict) and opt.get('annual_volatility') is not None:
            opt_line = (
                f"\n**Max-Sharpe Optimized Volatility:** {opt.get('annual_volatility')}% "
                f"(Sharpe: {opt.get('sharpe_ratio')})"
            )

        return f"""📊 **Your Portfolio Analysis**

You have **{total} stocks** with cost basis of approximately **₹{value:,.0f}**

**Strong performers:** {strong_str}
**Needs attention:** {weak_str}{opt_line}

**Health Score:** {score}/100

{self.DISCLAIMER}"""

    def _generate_risk_response(self, decision: Dict) -> str:
        stock_risk = decision.get('stock_risk')
        portfolio_risk = decision.get('portfolio_risk')
        lines = ["⚖️ **Risk Assessment**"]

        if isinstance(stock_risk, dict):
            ticker = stock_risk.get('ticker', 'Stock')
            if 'error' in stock_risk:
                lines.append(f"\n**{ticker}:** {stock_risk['error']}")
            else:
                lines.append(f"\n**{ticker} Risk Profile**")
                lines.append(f"• Overall Rating: **{stock_risk.get('overall_rating', 'N/A')}**")
                lines.append(f"• Annual Volatility: {stock_risk.get('volatility', 'N/A')}% ({stock_risk.get('risk_classification', 'N/A')})")
                lines.append(f"• Max Drawdown: {stock_risk.get('max_drawdown', 'N/A')}%")
                lines.append(f"• Sharpe Ratio: {stock_risk.get('sharpe_ratio', 'N/A')}")
                lines.append(f"• 95% Daily VaR / CVaR: {stock_risk.get('var_95', 'N/A')}% / {stock_risk.get('cvar_95', 'N/A')}%")

        if isinstance(portfolio_risk, dict):
            lines.append("\n**Portfolio Risk Summary**")
            lines.append(
                f"• Holdings Analyzed: {portfolio_risk.get('analyzed_count', 0)} / {portfolio_risk.get('holdings_count', 0)}"
            )
            if portfolio_risk.get('portfolio_volatility') is not None:
                lines.append(f"• Estimated Portfolio Volatility: **{portfolio_risk['portfolio_volatility']}%**")
            if portfolio_risk.get('portfolio_sharpe_ratio') is not None:
                lines.append(f"• Portfolio Sharpe Ratio: {portfolio_risk['portfolio_sharpe_ratio']}")
            if portfolio_risk.get('top_holding') and portfolio_risk.get('max_concentration_pct') is not None:
                lines.append(
                    f"• Largest Position: {portfolio_risk['top_holding']} ({portfolio_risk['max_concentration_pct']}%)"
                )
            for h in (portfolio_risk.get('holding_risks') or [])[:5]:
                lines.append(
                    f"• {h['ticker']}: {h.get('overall_rating', 'N/A')} (Vol: {h.get('annual_volatility', 'N/A')}%, DD: {h.get('max_drawdown', 'N/A')}%)"
                )
            unavailable = portfolio_risk.get('unavailable_holdings') or []
            if unavailable:
                lines.append(f"• Unavailable data: {', '.join(unavailable)}")

        if len(lines) == 1:
            lines.append("\nNo stock or portfolio holdings were available to assess.")

        lines.append(f"\n{self.DISCLAIMER}")
        return "\n".join(lines)

    def _generate_market_response(self, decision: Dict) -> str:
        sentiment = decision.get('market_sentiment', 'UNAVAILABLE')
        indicators = decision.get('market_indicators') or []

        if sentiment == 'UNAVAILABLE' or not indicators:
            return (
                "🌐 **Market Overview**\n\n"
                "Live benchmark market data is currently unavailable. Please try again later.\n\n"
                f"{self.DISCLAIMER}"
            )

        rows = [
            f"• {m.get('name', m.get('ticker'))}: {m.get('price', 'N/A')} — **{m.get('regime', 'Unknown')}**"
            for m in indicators
        ]
        summary_line = (
            'Benchmarks lean bullish.' if sentiment == 'BULLISH'
            else 'Benchmarks lean bearish; consider caution.' if sentiment == 'BEARISH'
            else 'Benchmarks are mixed or sideways.'
        )

        return (
            f"🌐 **Market Overview**\n\n"
            f"Current regime consensus: **{sentiment}**\n\n"
            + "\n".join(rows)
            + f"\n\n{summary_line}\n\n{self.DISCLAIMER}"
        )

    def _generate_investment_response(self, decision: Dict) -> str:
        amount = decision.get('amount', 0)
        allocation = decision.get('allocation') or {}
        amount_by_class = decision.get('amount_by_class') or {}
        market_context = decision.get('market_context', 'UNAVAILABLE')
        rationale = decision.get('rationale', '')

        if not allocation:
            return (
                f"💰 **Investment Plan for ₹{amount:,.0f}**\n\n"
                "Unable to compute an asset allocation right now.\n\n"
                f"{self.DISCLAIMER}"
            )

        lines = [
            f"💰 **Investment Plan for ₹{amount:,.0f}**",
            f"Market context: **{market_context}**",
            "",
            "**Suggested allocation (medium-term, moderate risk):**",
        ]
        for asset_class, pct in allocation.items():
            rupees = amount_by_class.get(asset_class, amount * (pct / 100.0))
            lines.append(f"• {asset_class.title()}: **{pct}%** (₹{rupees:,.0f})")

        if rationale:
            lines.append(f"\n{rationale}")
        lines.append(f"\n{self.DISCLAIMER}")
        return "\n".join(lines)

    def _parse_float(self, value) -> float:
        try:
            if isinstance(value, (int, float)):
                return float(value)
            return float(str(value).replace('%', '').replace('+', ''))
        except (TypeError, ValueError):
            return 50.0

    def generate_follow_up_prompts(self, intent: str, entities: Dict) -> List[str]:
        ticker = entities.get('ticker')
        if ticker:
            return [
                f"What is the risk of {ticker}?",
                f"Analyze {ticker}",
                "What's the market outlook?",
            ]
        return [
            "Should I buy TCS?",
            "How risky is my portfolio?",
            "What's the market outlook?",
        ]
