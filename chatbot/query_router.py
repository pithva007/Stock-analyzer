"""
Query Router - Routes queries to connected analytics engines without fabricating data
"""
import logging
from datetime import datetime
from typing import Callable, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def _normalize_ticker(ticker: str) -> str:
    sym = str(ticker or '').strip().upper()
    if not sym:
        return ''
    if sym.startswith('^') or sym.endswith('.NS') or sym.endswith('.BO'):
        return sym
    return f"{sym}.NS"


class QueryRouter:
    """
    Routes queries to appropriate analytics engines based on intent
    and aggregates real analytics results.
    """

    def __init__(
        self,
        prediction_fn,
        risk_analyzer=None,
        market_regime=None,
        sentiment_analyzer=None,
        portfolio_optimizer=None,
        trading_signals=None,
        goal_planner=None,
        history_fetcher: Optional[Callable[[str], pd.DataFrame]] = None,
        news_fetcher: Optional[Callable[[str], Dict]] = None,
    ):
        self.prediction_fn = prediction_fn
        self.risk_analyzer = risk_analyzer
        self.market_regime = market_regime
        self.sentiment_analyzer = sentiment_analyzer
        self.portfolio_optimizer = portfolio_optimizer
        self.trading_signals = trading_signals
        self.goal_planner = goal_planner
        self.history_fetcher = history_fetcher
        self.news_fetcher = news_fetcher

    def route(self, intent: str, entities: Dict, user_portfolio: Optional[Dict] = None) -> Dict:
        """Route query to appropriate analytics engines."""
        result = {
            'intent': intent,
            'entities': entities,
            'timestamp': datetime.now().isoformat(),
            'analytics': {},
        }

        ticker = entities.get('ticker')
        amount = entities.get('amount')

        try:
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
                result['analytics'] = {
                    'message': 'I can help with stock recommendations, portfolio analysis, risk assessment, and market insights.'
                }

        except Exception as e:
            logger.error(f"Error routing query: {e}", exc_info=True)
            result['error'] = f"Unable to process request: {str(e)}"

        return result

    def _fetch_history(self, ticker: str) -> pd.DataFrame:
        """Fetch real historical OHLCV data without synthetic fallbacks."""
        if not self.history_fetcher:
            return pd.DataFrame()
        try:
            df = self.history_fetcher(ticker)
            return df if isinstance(df, pd.DataFrame) else pd.DataFrame()
        except Exception as exc:
            logger.warning(f"History fetch failed for {ticker}: {exc}")
            return pd.DataFrame()

    def _get_stock_analytics(self, ticker: str) -> Dict:
        """Get comprehensive analytics for a single stock."""
        analytics: Dict = {}
        norm_ticker = _normalize_ticker(ticker)

        try:
            prediction_data = self.prediction_fn(norm_ticker, 0.0)
            if not isinstance(prediction_data, dict):
                return {'error': f"Invalid analysis response for {norm_ticker}"}
            if 'error' in prediction_data:
                return {'error': prediction_data['error']}

            preds = prediction_data.get('predictions', {})
            techs = prediction_data.get('technical_indicators', {})

            analytics['prediction'] = {
                'target_7d': preds.get('Target_7D', 'N/A'),
                'return_7d': preds.get('Return_7D', 'N/A'),
                'target_30d': preds.get('Target_30D', 'N/A'),
                'return_30d': preds.get('Return_30D', 'N/A'),
                'action': preds.get('Action', 'HOLD'),
                'long_term': preds.get('Long_Term', 'NEUTRAL'),
                'model_accuracy_7d': preds.get('Model_Accuracy_7D', 'N/A'),
                'confidence': preds.get('Confidence_7D', 'MEDIUM'),
            }

            analytics['technicals'] = {
                'rsi': techs.get('RSI', 'N/A'),
                'macd': techs.get('MACD', 'N/A'),
                'stochastic': techs.get('Stochastic_K', 'N/A'),
                'adx': techs.get('ADX', 'N/A'),
                'volume_ratio': techs.get('Volume_Ratio', 'N/A'),
            }

            analytics['fundamentals'] = prediction_data.get('overview', {})
            analytics['sentiment'] = prediction_data.get('sentiment_summary') or {
                'status': 'unavailable',
                'label': 'No Data',
                'score': None,
                'total_news': 0,
            }
            analytics['verdict'] = {
                'recommendation': prediction_data.get('verdict', 'HOLD'),
                'confidence_score': prediction_data.get('confidence', 50),
                'verdict_class': prediction_data.get('verdict_class', 'wait'),
            }
            analytics['pros'] = prediction_data.get('pros', [])
            analytics['cons'] = prediction_data.get('cons', [])

            # Enrich with real SentimentAnalyzer report if prediction sentiment unavailable and fetcher provided
            if (
                analytics['sentiment'].get('status') in ('unavailable', None)
                and self.sentiment_analyzer
                and self.news_fetcher
                and analytics['sentiment'].get('total_news', 0) == 0
            ):
                news_result = self.news_fetcher(norm_ticker)
                if news_result.get('status') == 'ok' and news_result.get('news'):
                    try:
                        report = self.sentiment_analyzer(news_result['news']).generate_sentiment_report()
                        agg = report.get('aggregate_sentiment', {})
                        analytics['sentiment'] = {
                            'status': 'ok',
                            'label': agg.get('overall_label', 'Neutral'),
                            'score': agg.get('overall_score'),
                            'total_news': agg.get('total_news', 0),
                            'positive': agg.get('positive_count', 0),
                            'negative': agg.get('negative_count', 0),
                            'neutral': agg.get('neutral_count', 0),
                        }
                    except Exception as exc:
                        logger.warning(f"Sentiment enrichment failed for {norm_ticker}: {exc}")

            # Enrich with real RiskAnalyzer and MarketRegimeDetector when history fetcher is connected
            hist = self._fetch_history(norm_ticker) if (self.risk_analyzer or self.market_regime) else pd.DataFrame()
            if not hist.empty and len(hist) >= 30 and self.risk_analyzer:
                try:
                    analytics['risk_metrics'] = self.risk_analyzer(hist).generate_risk_report()
                except Exception as exc:
                    logger.warning(f"Risk analysis failed for {norm_ticker}: {exc}")

            if not hist.empty and len(hist) >= 50 and self.market_regime:
                try:
                    regime_report = self.market_regime(hist).detect_regime()
                    analytics['market_regime'] = {
                        'current_regime': str(regime_report.get('regime', 'Unknown')).upper(),
                        'confidence': regime_report.get('confidence'),
                    }
                except Exception as exc:
                    logger.warning(f"Regime detection failed for {norm_ticker}: {exc}")

            if 'market_regime' not in analytics:
                long_term = preds.get('Long_Term', 'NEUTRAL')
                analytics['market_regime'] = {
                    'current_regime': (
                        'BULLISH' if long_term == 'BULLISH'
                        else 'BEARISH' if long_term == 'BEARISH'
                        else 'NEUTRAL'
                    )
                }

        except Exception as e:
            logger.error(f"Error getting stock analytics for {norm_ticker}: {e}", exc_info=True)
            return {'error': f"Failed to analyze {norm_ticker}: {str(e)}"}

        return analytics

    def _normalize_holdings(self, user_portfolio: Optional[Dict]) -> List[Dict]:
        """Accept both {ticker, quantity, avg_price} and {symbol, qty, avg} shapes."""
        if not user_portfolio or not isinstance(user_portfolio, dict):
            return []
        raw_holdings = user_portfolio.get('holdings') or []
        normalized = []
        for h in raw_holdings:
            if not isinstance(h, dict):
                continue
            ticker = _normalize_ticker(h.get('ticker') or h.get('symbol') or '')
            if not ticker:
                continue
            try:
                qty = float(h.get('quantity') if h.get('quantity') is not None else (h.get('qty') or 0))
                avg = float(h.get('avg_price') if h.get('avg_price') is not None else (h.get('avg') or 0))
            except (TypeError, ValueError):
                continue
            if qty <= 0:
                continue
            normalized.append({'ticker': ticker, 'quantity': qty, 'avg_price': avg})
        return normalized

    def _get_portfolio_analytics(self, user_portfolio: Optional[Dict]) -> Dict:
        """Get portfolio-level analytics using connected engines."""
        holdings = self._normalize_holdings(user_portfolio)
        if not holdings:
            return {
                'no_portfolio': True,
                'guidance': {
                    'message': "You don't have any holdings uploaded yet.",
                    'suggestions': [
                        'Upload your portfolio using the Import button on the dashboard',
                        'Or ask me about specific stocks like "Should I buy TCS?"',
                        'I can also provide market overview or investment planning advice',
                    ],
                    'quick_actions': [
                        'Should I buy TCS?',
                        "What's the market outlook?",
                        'Where should I invest ₹50,000?',
                    ],
                },
            }

        analytics: Dict = {}
        try:
            holdings_analysis = []
            for holding in holdings:
                ticker = holding['ticker']
                stock_data = self._get_stock_analytics(ticker)
                holdings_analysis.append({
                    'ticker': ticker,
                    'quantity': holding['quantity'],
                    'avg_price': holding['avg_price'],
                    'current_analysis': stock_data,
                })

            analytics['holdings'] = holdings_analysis
            analytics['total_value'] = sum(h['quantity'] * h['avg_price'] for h in holdings)
            analytics['cash_balance'] = user_portfolio.get('cash_balance', 0) if user_portfolio else 0

            if self.portfolio_optimizer and self.history_fetcher and len(holdings) >= 2:
                prices_dict = {}
                for h in holdings:
                    hist = self._fetch_history(h['ticker'])
                    if not hist.empty and 'Close' in hist.columns and len(hist) >= 30:
                        series = hist['Close'].copy()
                        if hasattr(series.index, 'tz') and series.index.tz is not None:
                            series.index = series.index.tz_localize(None)
                        prices_dict[h['ticker']] = series
                if len(prices_dict) >= 2:
                    try:
                        opt = self.portfolio_optimizer(prices_dict)
                        analytics['optimization'] = opt.optimize_max_sharpe()
                    except Exception as exc:
                        logger.warning(f"Portfolio optimization inside chatbot failed: {exc}")

        except Exception as e:
            logger.error(f"Error analyzing portfolio: {e}", exc_info=True)
            analytics['error'] = str(e)

        return analytics

    def _get_risk_analytics(self, user_portfolio: Optional[Dict], ticker: Optional[str]) -> Dict:
        """Get real risk assessment using RiskAnalyzer and PortfolioOptimizer."""
        holdings = self._normalize_holdings(user_portfolio)
        analytics: Dict = {}

        if not ticker and not holdings:
            analytics['no_target'] = True
            return analytics

        if ticker:
            norm_ticker = _normalize_ticker(ticker)
            hist = self._fetch_history(norm_ticker)
            if not hist.empty and len(hist) >= 30 and self.risk_analyzer:
                try:
                    report = self.risk_analyzer(hist).generate_risk_report()
                    analytics['stock_risk'] = {
                        'ticker': norm_ticker,
                        'volatility': report['volatility'].get('annual_volatility'),
                        'risk_classification': report['volatility'].get('risk_classification'),
                        'max_drawdown': report['drawdown'].get('max_drawdown'),
                        'sharpe_ratio': report['sharpe_ratio'].get('sharpe_ratio'),
                        'var_95': report['var_analysis'].get('var_95'),
                        'cvar_95': report['var_analysis'].get('cvar_95'),
                        'overall_rating': report['overall_risk_rating'].get('rating'),
                        'recommendation': report['overall_risk_rating'].get('recommendation'),
                    }
                except Exception as exc:
                    logger.warning(f"Stock risk analysis failed for {norm_ticker}: {exc}")
                    analytics['stock_risk'] = {
                        'ticker': norm_ticker,
                        'error': f"Unable to compute risk metrics for {norm_ticker}: {exc}",
                    }
            else:
                analytics['stock_risk'] = {
                    'ticker': norm_ticker,
                    'error': f"Insufficient historical market data available for {norm_ticker}.",
                }

        if holdings:
            holding_risks = []
            unavailable_holdings = []
            prices_dict = {}
            total_cost_basis = sum(h['quantity'] * h['avg_price'] for h in holdings)
            holding_values = {}

            for h in holdings:
                sym = h['ticker']
                hist = self._fetch_history(sym)
                if hist.empty or 'Close' not in hist.columns or len(hist) < 30:
                    unavailable_holdings.append(sym)
                    continue

                latest_price = float(hist['Close'].iloc[-1])
                holding_values[sym] = h['quantity'] * latest_price

                series = hist['Close'].copy()
                if hasattr(series.index, 'tz') and series.index.tz is not None:
                    series.index = series.index.tz_localize(None)
                prices_dict[sym] = series

                if self.risk_analyzer:
                    try:
                        report = self.risk_analyzer(hist).generate_risk_report()
                        holding_risks.append({
                            'ticker': sym,
                            'annual_volatility': report['volatility'].get('annual_volatility'),
                            'risk_classification': report['volatility'].get('risk_classification'),
                            'max_drawdown': report['drawdown'].get('max_drawdown'),
                            'sharpe_ratio': report['sharpe_ratio'].get('sharpe_ratio'),
                            'overall_rating': report['overall_risk_rating'].get('rating'),
                        })
                    except Exception as exc:
                        logger.warning(f"Holding risk analysis failed for {sym}: {exc}")
                        unavailable_holdings.append(sym)

            total_market_value = sum(holding_values.values())
            max_concentration_pct = None
            top_holding = None
            if total_market_value > 0 and holding_values:
                top_holding = max(holding_values, key=holding_values.get)
                max_concentration_pct = round((holding_values[top_holding] / total_market_value) * 100, 1)

            portfolio_volatility = None
            portfolio_sharpe = None
            if self.portfolio_optimizer and len(prices_dict) >= 2 and total_market_value > 0:
                try:
                    opt = self.portfolio_optimizer(prices_dict)
                    if not opt.returns_df.empty and len(opt.returns_df) >= 20:
                        import numpy as np
                        weights = np.array([holding_values[s] / total_market_value for s in opt.symbols])
                        _, p_vol, p_sharpe = opt._portfolio_stats(weights)
                        if np.isfinite(p_vol):
                            portfolio_volatility = round(float(p_vol * 100), 2)
                        if np.isfinite(p_sharpe):
                            portfolio_sharpe = round(float(p_sharpe), 3)
                except Exception as exc:
                    logger.warning(f"Portfolio-level volatility calculation failed: {exc}")

            analytics['portfolio_risk'] = {
                'holdings_count': len(holdings),
                'analyzed_count': len(holding_risks),
                'unavailable_holdings': unavailable_holdings,
                'top_holding': top_holding,
                'max_concentration_pct': max_concentration_pct,
                'total_market_value': round(total_market_value, 2) if total_market_value > 0 else None,
                'total_cost_basis': round(total_cost_basis, 2) if total_cost_basis > 0 else None,
                'portfolio_volatility': portfolio_volatility,
                'portfolio_sharpe_ratio': portfolio_sharpe,
                'holding_risks': holding_risks,
            }

        return analytics

    def _get_market_analytics(self) -> Dict:
        """Get real market overview using MarketRegimeDetector on Indian benchmarks."""
        benchmarks = [
            ('^NSEI', 'NIFTY 50'),
            ('^BSESN', 'SENSEX'),
            ('^NSEBANK', 'NIFTY BANK'),
        ]
        market_data = []

        for ticker, label in benchmarks:
            hist = self._fetch_history(ticker)
            if hist.empty or len(hist) < 50:
                continue

            entry = {
                'ticker': ticker,
                'name': label,
                'price': round(float(hist['Close'].iloc[-1]), 2),
                'regime': 'Unknown',
                'confidence': None,
            }
            if self.market_regime:
                try:
                    report = self.market_regime(hist).detect_regime()
                    entry['regime'] = report.get('regime', 'Unknown')
                    entry['confidence'] = report.get('confidence')
                except Exception as exc:
                    logger.warning(f"Market regime failed for {ticker}: {exc}")
            elif len(hist) >= 200:
                sma200 = float(hist['Close'].rolling(200).mean().iloc[-1])
                entry['regime'] = 'Bull' if entry['price'] > sma200 else 'Bear'
            market_data.append(entry)

        if not market_data:
            return {
                'status': 'unavailable',
                'market_indicators': [],
                'overall_sentiment': 'UNAVAILABLE',
                'error': 'Unable to fetch benchmark market data right now.',
            }

        bull_count = sum(1 for m in market_data if str(m['regime']).lower() == 'bull')
        bear_count = sum(1 for m in market_data if str(m['regime']).lower() == 'bear')
        if bull_count > bear_count:
            overall = 'BULLISH'
        elif bear_count > bull_count:
            overall = 'BEARISH'
        else:
            overall = 'SIDEWAYS'

        return {
            'status': 'ok',
            'market_indicators': market_data,
            'overall_sentiment': overall,
        }

    def _get_investment_plan(self, user_portfolio: Optional[Dict], amount: Optional[float]) -> Dict:
        """Get investment allocation using GoalPlanner + real market context."""
        if not amount or amount <= 0:
            return {'error': 'Please specify a positive investment amount (for example, "Where should I invest ₹50,000?").'}

        market_data = self._get_market_analytics()
        market_context = market_data.get('overall_sentiment', 'UNAVAILABLE')

        allocation_result = None
        if self.goal_planner:
            try:
                planner = self.goal_planner(amount, 'medium_term', 'medium')
                allocation_result = planner.get_allocation()
            except Exception as exc:
                logger.warning(f"GoalPlanner failed in chatbot: {exc}")

        if allocation_result:
            return {
                'amount': amount,
                'market_context': market_context,
                'allocation': allocation_result.get('allocation', {}),
                'amount_by_class': allocation_result.get('amount_by_class', {}),
                'rationale': allocation_result.get('rationale', ''),
                'risk_level': allocation_result.get('risk_level', 'Moderate'),
                'horizon': 'medium_term',
            }

        return {
            'amount': amount,
            'market_context': market_context,
            'error': 'Goal planner engine is not available right now.',
        }
