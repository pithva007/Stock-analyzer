"""
Enhanced Sentiment Analysis System
Supports Yahoo Finance v2 nested news schema (with legacy flat fallback)
and VADER sentiment scoring without fabricated results.
"""

import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    import nltk
    try:
        nltk.data.find('sentiment/vader_lexicon.zip')
    except LookupError:
        nltk.download('vader_lexicon', quiet=True)
    VADER_AVAILABLE = True
except Exception:
    VADER_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _parse_publish_datetime(value) -> Optional[datetime]:
    """Parse ISO-8601 strings or Unix timestamps into timezone-aware UTC datetimes."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        if value <= 0:
            return None
        try:
            # Handle millisecond timestamps if ever encountered
            ts = value / 1000.0 if value > 1e12 else value
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            iso = raw.replace('Z', '+00:00')
            dt = datetime.fromisoformat(iso)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def _extract_url(content: Dict, item: Dict) -> str:
    """Extract canonical/click-through article URL from v2 or legacy item."""
    for container in (content.get('canonicalUrl'), content.get('clickThroughUrl')):
        if isinstance(container, dict) and isinstance(container.get('url'), str):
            return container['url'].strip()
    if isinstance(content.get('link'), str):
        return content['link'].strip()
    if isinstance(item.get('link'), str):
        return item['link'].strip()
    return ''


def _extract_publisher(content: Dict, item: Dict) -> str:
    """Extract publisher name from v2 or legacy item."""
    provider = content.get('provider')
    if isinstance(provider, dict) and isinstance(provider.get('displayName'), str):
        return provider['displayName'].strip()
    if isinstance(item.get('publisher'), str):
        return item['publisher'].strip()
    return ''


def parse_yahoo_news_items(raw_news: Optional[List[Dict]], days: int = 30) -> List[Dict]:
    """
    Normalize Yahoo Finance news entries from either the v2 nested `content` schema
    or the legacy flat schema, keeping only recent, non-ad, deduplicated articles.
    """
    if not raw_news or not isinstance(raw_news, list):
        return []

    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    seen = set()
    parsed = []

    for item in raw_news:
        if not isinstance(item, dict):
            continue
        # Skip sponsored/ad items returned by Yahoo's ncp stream
        if item.get('ad'):
            continue

        content = item.get('content') if isinstance(item.get('content'), dict) else {}

        # Title (v2 nested first, then legacy flat)
        title = content.get('title') if isinstance(content.get('title'), str) else item.get('title')
        if not isinstance(title, str):
            continue
        title = title.strip()
        if not title:
            continue

        # Publish timestamp (never fabricate today's date when missing)
        pub_dt = (
            _parse_publish_datetime(content.get('pubDate'))
            or _parse_publish_datetime(content.get('displayTime'))
            or _parse_publish_datetime(item.get('providerPublishTime'))
        )
        if pub_dt is None or pub_dt < cutoff:
            continue

        link = _extract_url(content, item)
        publisher = _extract_publisher(content, item)
        summary = content.get('summary') if isinstance(content.get('summary'), str) else ''

        dedupe_key = (title.lower(), link.lower())
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        parsed.append({
            'title': title,
            'link': link,
            'publisher': publisher,
            'summary': summary.strip(),
            'date': pub_dt.isoformat(),
        })

    # Sort newest first
    parsed.sort(key=lambda x: x['date'], reverse=True)
    return parsed


def fetch_yahoo_news(
    symbol: str,
    days: int = 30,
    raw_fetcher: Optional[Callable[[str], List[Dict]]] = None,
) -> Dict:
    """
    Fetch and parse Yahoo Finance news safely without raising on upstream outages.

    Returns:
        {
            'status': 'ok' | 'no_data' | 'no_recent_news' | 'unavailable',
            'news': List[Dict],
            'total_fetched': int,
            'error': Optional[str],
        }
    """
    try:
        if raw_fetcher is not None:
            raw_news = raw_fetcher(symbol)
        else:
            import yfinance as yf
            stock = yf.Ticker(symbol)
            raw_news = stock.get_news() if hasattr(stock, 'get_news') else stock.news
    except Exception as exc:
        logger.warning(f"Yahoo Finance news fetch failed for {symbol}: {exc}")
        return {
            'status': 'unavailable',
            'news': [],
            'total_fetched': 0,
            'error': str(exc),
        }

    if not raw_news:
        return {
            'status': 'no_data',
            'news': [],
            'total_fetched': 0,
            'error': None,
        }

    parsed = parse_yahoo_news_items(raw_news, days=days)
    if not parsed:
        return {
            'status': 'no_recent_news',
            'news': [],
            'total_fetched': len(raw_news) if isinstance(raw_news, list) else 0,
            'error': None,
        }

    return {
        'status': 'ok',
        'news': parsed,
        'total_fetched': len(raw_news),
        'error': None,
    }


class SentimentAnalyzer:
    """Enhanced sentiment analysis with word-boundary keyword fallback and honest empty states."""

    POSITIVE_KEYWORDS = [
        'profit', 'growth', 'gain', 'surge', 'rally', 'bullish', 'strong',
        'positive', 'beat', 'outperform', 'upgrade', 'soar', 'record', 'boom',
    ]

    NEGATIVE_KEYWORDS = [
        'loss', 'decline', 'fall', 'crash', 'bearish', 'weak', 'negative',
        'miss', 'underperform', 'downgrade', 'plunge', 'recession', 'crisis',
    ]

    _POS_PATTERNS = [re.compile(rf'\b{re.escape(w)}\b', re.IGNORECASE) for w in POSITIVE_KEYWORDS]
    _NEG_PATTERNS = [re.compile(rf'\b{re.escape(w)}\b', re.IGNORECASE) for w in NEGATIVE_KEYWORDS]

    def __init__(self, news_data: List[Dict], historical_prices: pd.DataFrame = None):
        """
        Args:
            news_data: List of news items [{title, link, publisher, date}, ...]
            historical_prices: DataFrame with Close prices for optional future correlation
        """
        self.news_data = news_data or []
        self.historical_prices = historical_prices

        if VADER_AVAILABLE:
            self.vader = SentimentIntensityAnalyzer()
        else:
            self.vader = None
            logger.warning("VADER not available, using keyword-based sentiment")

    def analyze_news_sentiment(self) -> List[Dict]:
        """Analyze sentiment for each news item."""
        analyzed_news = []

        for news_item in self.news_data:
            if not isinstance(news_item, dict):
                continue
            title = str(news_item.get('title', '') or '').strip()
            if not title:
                continue

            if self.vader:
                vader_scores = self.vader.polarity_scores(title)
                sentiment_score = float(vader_scores['compound'])
                confidence = float(max(abs(vader_scores['pos']), abs(vader_scores['neg'])))
            else:
                sentiment_score, confidence = self._keyword_sentiment(title)

            if sentiment_score > 0.05:
                label = 'Positive'
            elif sentiment_score < -0.05:
                label = 'Negative'
            else:
                label = 'Neutral'

            analyzed_news.append({
                'title': title,
                'sentiment_score': round(sentiment_score, 4),
                'sentiment_label': label,
                'confidence': round(confidence, 4),
                'keywords_found': self._extract_keywords(title),
                'link': news_item.get('link'),
                'publisher': news_item.get('publisher'),
                'date': news_item.get('date'),
            })

        return analyzed_news

    def calculate_aggregate_sentiment(self, analyzed: Optional[List[Dict]] = None) -> Dict:
        """Calculate overall sentiment score across analyzed articles."""
        if analyzed is None:
            analyzed = self.analyze_news_sentiment()

        if not analyzed:
            return {
                'overall_score': None,
                'overall_label': 'No Data',
                'positive_count': 0,
                'negative_count': 0,
                'neutral_count': 0,
                'sentiment_trend': 'Unknown',
                'total_news': 0,
            }

        scores = [item['sentiment_score'] for item in analyzed]
        overall_score = float(np.mean(scores))

        positive_count = sum(1 for item in analyzed if item['sentiment_label'] == 'Positive')
        negative_count = sum(1 for item in analyzed if item['sentiment_label'] == 'Negative')
        neutral_count = sum(1 for item in analyzed if item['sentiment_label'] == 'Neutral')

        if overall_score > 0.15:
            overall_label = 'Strong Positive'
        elif overall_score > 0.05:
            overall_label = 'Positive'
        elif overall_score < -0.15:
            overall_label = 'Strong Negative'
        elif overall_score < -0.05:
            overall_label = 'Negative'
        else:
            overall_label = 'Neutral'

        if positive_count > negative_count * 1.5 and positive_count > 0:
            trend = 'Bullish'
        elif negative_count > positive_count * 1.5 and negative_count > 0:
            trend = 'Bearish'
        else:
            trend = 'Mixed'

        return {
            'overall_score': round(overall_score, 3),
            'overall_label': overall_label,
            'positive_count': positive_count,
            'negative_count': negative_count,
            'neutral_count': neutral_count,
            'sentiment_trend': trend,
            'total_news': len(analyzed),
        }

    def predict_price_impact(self, sentiment: Optional[Dict] = None) -> Dict:
        """Estimate directional sentiment impact honestly (returns Unavailable when no articles)."""
        if sentiment is None:
            sentiment = self.calculate_aggregate_sentiment()

        total_news = sentiment.get('total_news', 0)
        score = sentiment.get('overall_score')

        if total_news == 0 or score is None:
            return {
                'expected_impact': 'Unavailable',
                'impact_magnitude': 'None',
                'confidence': 0,
                'explanation': 'No recent news articles available to assess sentiment impact.',
                'sentiment_score': None,
            }

        positive_ratio = sentiment['positive_count'] / total_news
        negative_ratio = sentiment['negative_count'] / total_news

        if score > 0.1:
            expected_impact = 'Positive'
        elif score < -0.1:
            expected_impact = 'Negative'
        else:
            expected_impact = 'Neutral'

        magnitude_score = abs(score)
        consistency = max(positive_ratio, negative_ratio)

        if magnitude_score > 0.3 and consistency > 0.6:
            impact_magnitude = 'High'
            confidence = 75
        elif magnitude_score > 0.15 and consistency > 0.5:
            impact_magnitude = 'Medium'
            confidence = 60
        else:
            impact_magnitude = 'Low'
            confidence = 40

        if expected_impact == 'Positive':
            explanation = (
                f"News sentiment is {sentiment['overall_label'].lower()} with "
                f"{sentiment['positive_count']} positive article(s). Suggests potential upward bias."
            )
        elif expected_impact == 'Negative':
            explanation = (
                f"News sentiment is {sentiment['overall_label'].lower()} with "
                f"{sentiment['negative_count']} negative article(s). Suggests potential downward pressure."
            )
        else:
            explanation = "News sentiment is mixed or neutral. Limited directional impact expected."

        return {
            'expected_impact': expected_impact,
            'impact_magnitude': impact_magnitude,
            'confidence': confidence,
            'explanation': explanation,
            'sentiment_score': score,
        }

    def generate_sentiment_report(self) -> Dict:
        """Generate comprehensive sentiment analysis report."""
        analyzed_news = self.analyze_news_sentiment()
        aggregate = self.calculate_aggregate_sentiment(analyzed=analyzed_news)
        impact = self.predict_price_impact(sentiment=aggregate)
        total = aggregate['total_news']

        return {
            'analyzed_news': analyzed_news,
            'aggregate_sentiment': aggregate,
            'price_impact_prediction': impact,
            'top_positive_news': self._get_top_news(analyzed_news, 'Positive', 3),
            'top_negative_news': self._get_top_news(analyzed_news, 'Negative', 3),
            'sentiment_distribution': {
                'positive_pct': round((aggregate['positive_count'] / total) * 100, 1) if total else 0.0,
                'negative_pct': round((aggregate['negative_count'] / total) * 100, 1) if total else 0.0,
                'neutral_pct': round((aggregate['neutral_count'] / total) * 100, 1) if total else 0.0,
            },
            'analysis_timestamp': datetime.now(timezone.utc).isoformat(),
        }

    def _keyword_sentiment(self, text: str) -> Tuple[float, float]:
        """Word-boundary keyword sentiment fallback."""
        positive_count = sum(1 for pat in self._POS_PATTERNS if pat.search(text))
        negative_count = sum(1 for pat in self._NEG_PATTERNS if pat.search(text))

        total = positive_count + negative_count
        if total == 0:
            return (0.0, 0.0)

        score = (positive_count - negative_count) / total
        confidence = min(total / 5.0, 1.0)
        return (score, confidence)

    def _extract_keywords(self, text: str) -> List[str]:
        """Extract financial keywords using word boundaries."""
        keywords = []
        for word, pat in zip(self.POSITIVE_KEYWORDS, self._POS_PATTERNS):
            if pat.search(text):
                keywords.append(word)
        for word, pat in zip(self.NEGATIVE_KEYWORDS, self._NEG_PATTERNS):
            if pat.search(text):
                keywords.append(word)
        return keywords

    def _get_top_news(self, analyzed_news: List[Dict], sentiment_label: str, count: int) -> List[Dict]:
        """Get top N news items of a particular sentiment."""
        filtered = [item for item in analyzed_news if item['sentiment_label'] == sentiment_label]
        sorted_news = sorted(filtered, key=lambda x: abs(x['sentiment_score']), reverse=True)
        return sorted_news[:count]
