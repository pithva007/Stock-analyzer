"""
Enhanced Sentiment Analysis System
Analyzes news sentiment with price impact prediction and confidence scoring
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging
from datetime import datetime, timedelta
try:
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    import nltk
    try:
        nltk.data.find('sentiment/vader_lexicon.zip')
    except LookupError:
        nltk.download('vader_lexicon', quiet=True)
    VADER_AVAILABLE = True
except:
    VADER_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SentimentAnalyzer:
    """Enhanced sentiment analysis with impact prediction."""
    
    # Financial keywords with sentiment weights
    POSITIVE_KEYWORDS = [
        'profit', 'growth', 'gain', 'surge', 'rally', 'bullish', 'strong', 
        'positive', 'beat', 'outperform', 'upgrade', 'soar', 'record', 'boom'
    ]
    
    NEGATIVE_KEYWORDS = [
        'loss', 'decline', 'fall', 'crash', 'bearish', 'weak', 'negative',
        'miss', 'underperform', 'downgrade', 'plunge', 'recession', 'crisis'
    ]
    
    def __init__(self, news_data: List[Dict], historical_prices: pd.DataFrame = None):
        """
        Args:
            news_data: List of news items [{title, link, publisher, date}, ...]
            historical_prices: DataFrame with Close prices for correlation analysis
        """
        self.news_data = news_data
        self.historical_prices = historical_prices
        
        if VADER_AVAILABLE:
            self.vader = SentimentIntensityAnalyzer()
        else:
            self.vader = None
            logger.warning("VADER not available, using keyword-based sentiment")
    
    def analyze_news_sentiment(self) -> List[Dict]:
        """
        Analyze sentiment for each news item.
        
        Returns:
            [
                {
                    'title': str,
                    'sentiment_score': float (-1 to 1),
                    'sentiment_label': 'Positive' | 'Neutral' | 'Negative',
                    'confidence': float (0-1),
                    'keywords_found': list
                }
            ]
        """
        analyzed_news = []
        
        for news_item in self.news_data:
            title = news_item.get('title', '')
            
            if self.vader:
                # Use VADER sentiment
                vader_scores = self.vader.polarity_scores(title)
                sentiment_score = vader_scores['compound']
                confidence = max(abs(vader_scores['pos']), abs(vader_scores['neg']))
            else:
                # Fallback to keyword-based
                sentiment_score, confidence = self._keyword_sentiment(title)
            
            # Classify sentiment
            if sentiment_score > 0.05:
                label = 'Positive'
            elif sentiment_score < -0.05:
                label = 'Negative'
            else:
                label = 'Neutral'
            
            # Find keywords
            keywords_found = self._extract_keywords(title)
            
            analyzed_news.append({
                'title': title,
                'sentiment_score': sentiment_score,
                'sentiment_label': label,
                'confidence': confidence,
                'keywords_found': keywords_found,
                'link': news_item.get('link'),
                'date': news_item.get('date')
            })
        
        return analyzed_news
    
    def calculate_aggregate_sentiment(self) -> Dict:
        """
        Calculate overall sentiment score.
        
        Returns:
            {
                'overall_score': float (-1 to 1),
                'overall_label': str,
                'positive_count': int,
                'negative_count': int,
                'neutral_count': int,
                'sentiment_trend': str
            }
        """
        analyzed = self.analyze_news_sentiment()
        
        if not analyzed:
            return {
                'overall_score': 0,
                'overall_label': 'Neutral',
                'positive_count': 0,
                'negative_count': 0,
                'neutral_count': 0,
                'sentiment_trend': 'No data'
            }
        
        scores = [item['sentiment_score'] for item in analyzed]
        overall_score = np.mean(scores)
        
        # Count sentiment types
        positive_count = sum(1 for item in analyzed if item['sentiment_label'] == 'Positive')
        negative_count = sum(1 for item in analyzed if item['sentiment_label'] == 'Negative')
        neutral_count = sum(1 for item in analyzed if item['sentiment_label'] == 'Neutral')
        
        # Determine overall label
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
        
        # Determine trend
        if positive_count > negative_count * 1.5:
            trend = 'Bullish'
        elif negative_count > positive_count * 1.5:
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
            'total_news': len(analyzed)
        }
    
    def predict_price_impact(self) -> Dict:
        """
        Predict potential price impact based on sentiment.
        
        Returns:
            {
                'expected_impact': str ('Positive' | 'Neutral' | 'Negative'),
                'impact_magnitude': str ('Low' | 'Medium' | 'High'),
                'confidence': float (0-100),
                'explanation': str
            }
        """
        sentiment = self.calculate_aggregate_sentiment()
        score = sentiment['overall_score']
        positive_ratio = sentiment['positive_count'] / max(sentiment['total_news'], 1)
        negative_ratio = sentiment['negative_count'] / max(sentiment['total_news'], 1)
        
        # Determine expected impact
        if score > 0.1:
            expected_impact = 'Positive'
        elif score < -0.1:
            expected_impact = 'Negative'
        else:
            expected_impact = 'Neutral'
        
        # Determine magnitude based on score strength and consistency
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
        
        # Generate explanation
        if expected_impact == 'Positive':
            explanation = f"News sentiment is {sentiment['overall_label'].lower()} with {sentiment['positive_count']} positive articles. This suggests potential upward price movement."
        elif expected_impact == 'Negative':
            explanation = f"News sentiment is {sentiment['overall_label'].lower()} with {sentiment['negative_count']} negative articles. This suggests potential downward price pressure."
        else:
            explanation = "News sentiment is mixed or neutral. Limited directional impact expected."
        
        return {
            'expected_impact': expected_impact,
            'impact_magnitude': impact_magnitude,
            'confidence': confidence,
            'explanation': explanation,
            'sentiment_score': score
        }
    
    def generate_sentiment_report(self) -> Dict:
        """
        Generate comprehensive sentiment analysis report.
        
        Returns:
            Complete sentiment analysis with all metrics
        """
        analyzed_news = self.analyze_news_sentiment()
        aggregate = self.calculate_aggregate_sentiment()
        impact = self.predict_price_impact()
        
        return {
            'analyzed_news': analyzed_news,
            'aggregate_sentiment': aggregate,
            'price_impact_prediction': impact,
            'top_positive_news': self._get_top_news(analyzed_news, 'Positive', 3),
            'top_negative_news': self._get_top_news(analyzed_news, 'Negative', 3),
            'sentiment_distribution': {
                'positive_pct': round((aggregate['positive_count'] / max(aggregate['total_news'], 1)) * 100, 1),
                'negative_pct': round((aggregate['negative_count'] / max(aggregate['total_news'], 1)) * 100, 1),
                'neutral_pct': round((aggregate['neutral_count'] / max(aggregate['total_news'], 1)) * 100, 1)
            },
            'analysis_timestamp': datetime.now().isoformat()
        }
    
    def _keyword_sentiment(self, text: str) -> Tuple[float, float]:
        """Simple keyword-based sentiment analysis fallback."""
        text_lower = text.lower()
        
        positive_count = sum(1 for word in self.POSITIVE_KEYWORDS if word in text_lower)
        negative_count = sum(1 for word in self.NEGATIVE_KEYWORDS if word in text_lower)
        
        total = positive_count + negative_count
        if total == 0:
            return (0.0, 0.0)
        
        score = (positive_count - negative_count) / total
        confidence = min(total / 5, 1.0)
        
        return (score, confidence)
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract financial keywords from text."""
        text_lower = text.lower()
        keywords = []
        
        for word in self.POSITIVE_KEYWORDS + self.NEGATIVE_KEYWORDS:
            if word in text_lower:
                keywords.append(word)
        
        return keywords
    
    def _get_top_news(self, analyzed_news: List[Dict], sentiment_label: str, count: int) -> List[Dict]:
        """Get top N news items of a particular sentiment."""
        filtered = [item for item in analyzed_news if item['sentiment_label'] == sentiment_label]
        sorted_news = sorted(filtered, key=lambda x: abs(x['sentiment_score']), reverse=True)
        return sorted_news[:count]
