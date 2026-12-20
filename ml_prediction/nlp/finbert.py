"""
FinBERT Integration for Financial Text Embeddings
Enhances existing sentiment analysis with deep learning embeddings
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Union
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Check if transformers is available
try:
    from transformers import AutoTokenizer, AutoModel
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("transformers not available. Install with: pip install transformers torch")

# Check if sklearn is available (for PCA)
try:
    from sklearn.decomposition import PCA
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("sklearn not available. Install with: pip install scikit-learn")


class FinBERTEmbedder:
    """
    FinBERT model for generating financial text embeddings.
    Provides both sentiment scores and dense vector embeddings.
    """
    
    def __init__(self, model_name: str = "yiyanghkust/finbert-tone",
                 reduce_dim: bool = True, target_dim: int = 32,
                 cache_dir: Optional[Path] = None):
        """
        Args:
            model_name: HuggingFace model name
            reduce_dim: Whether to reduce embedding dimensionality with PCA
            target_dim: Target dimension if reduce_dim=True
            cache_dir: Directory to cache model files
        """
        self.model_name = model_name
        self.reduce_dim = reduce_dim
        self.target_dim = target_dim
        self.cache_dir = cache_dir
        
        self.tokenizer = None
        self.model = None
        self.pca = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        if TRANSFORMERS_AVAILABLE:
            self._load_model()
        else:
            logger.error("Cannot initialize FinBERT: transformers library not installed")
    
    def _load_model(self):
        """Load FinBERT model and tokenizer"""
        try:
            logger.info(f"Loading FinBERT model: {self.model_name}")
            
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir
            )
            
            self.model = AutoModel.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir
            )
            
            # Move to device and set to eval mode
            self.model = self.model.to(self.device)
            self.model.eval()
            
            logger.info(f"FinBERT loaded successfully on {self.device}")
            
        except Exception as e:
            logger.error(f"Error loading FinBERT model: {e}")
            self.model = None
            self.tokenizer = None
    
    def embed_text(self, text: Union[str, List[str]], 
                   batch_size: int = 16) -> np.ndarray:
        """
        Generate embeddings for text(s).
        
        Args:
            text: Single text string or list of texts
            batch_size: Batch size for processing
        
        Returns:
            numpy array of shape (n_texts, embedding_dim)
            If reduce_dim=True, embedding_dim=target_dim, else 768
        """
        if not TRANSFORMERS_AVAILABLE or self.model is None:
            logger.warning("FinBERT not available, returning zero embeddings")
            n_texts = 1 if isinstance(text, str) else len(text)
            dim = self.target_dim if self.reduce_dim else 768
            return np.zeros((n_texts, dim))
        
        # Convert single text to list
        if isinstance(text, str):
            text = [text]
        
        # Generate embeddings in batches
        all_embeddings = []
        
        for i in range(0, len(text), batch_size):
            batch_texts = text[i:i + batch_size]
            batch_embeddings = self._embed_batch(batch_texts)
            all_embeddings.append(batch_embeddings)
        
        # Concatenate all batches
        embeddings = np.vstack(all_embeddings)
        
        # Apply PCA if requested
        if self.reduce_dim:
            embeddings = self._reduce_dimensions(embeddings)
        
        return embeddings
    
    def _embed_batch(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a batch of texts.
        
        Args:
            texts: List of text strings
        
        Returns:
            numpy array of shape (len(texts), 768)
        """
        # Tokenize
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate embeddings (no gradient needed)
        with torch.no_grad():
            outputs = self.model(**inputs)
            
            # Use [CLS] token embedding (first token)
            # Shape: (batch_size, hidden_size=768)
            embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        
        return embeddings
    
    def _reduce_dimensions(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Reduce embedding dimensions using PCA.
        
        Args:
            embeddings: Array of shape (n_samples, 768)
        
        Returns:
            Array of shape (n_samples, target_dim)
        """
        if not SKLEARN_AVAILABLE:
            logger.warning("sklearn not available, skipping PCA")
            return embeddings
        
        # Fit PCA on first call, guarding when sample count < target_dim
        if self.pca is None:
            n_components = min(self.target_dim, embeddings.shape[0], embeddings.shape[1])
            if n_components < self.target_dim:
                logger.warning(
                    f"Only {embeddings.shape[0]} samples available; reducing PCA from {self.target_dim} to {n_components}"
                )
            logger.info(f"Fitting PCA to reduce from {embeddings.shape[1]} to {n_components} dimensions")
            self.pca = PCA(n_components=n_components, random_state=42)
            reduced = self.pca.fit_transform(embeddings)
            logger.info(f"PCA explained variance: {self.pca.explained_variance_ratio_.sum():.3f}")
        else:
            reduced = self.pca.transform(embeddings)

        # Pad to target_dim if PCA was fitted with fewer components
        if reduced.shape[1] < self.target_dim:
            pad_width = self.target_dim - reduced.shape[1]
            reduced = np.pad(reduced, ((0, 0), (0, pad_width)), mode='constant')

        return reduced
    
    def embed_headlines(self, headlines: List[str],
                       aggregation: str = "mean") -> np.ndarray:
        """
        Embed multiple headlines and aggregate into single vector.
        
        Args:
            headlines: List of headline texts
            aggregation: Method to aggregate ('mean', 'max', 'weighted')
        
        Returns:
            Single embedding vector of shape (embedding_dim,)
        """
        if len(headlines) == 0:
            dim = self.target_dim if self.reduce_dim else 768
            return np.zeros(dim)
        
        # Get embeddings for all headlines
        embeddings = self.embed_text(headlines)
        
        # Aggregate
        if aggregation == "mean":
            aggregated = embeddings.mean(axis=0)
        elif aggregation == "max":
            aggregated = embeddings.max(axis=0)
        elif aggregation == "weighted":
            # Simple weighted by recency (more recent = higher weight)
            weights = np.linspace(0.5, 1.0, len(headlines))
            weights = weights / weights.sum()
            aggregated = (embeddings.T @ weights)
        else:
            logger.warning(f"Unknown aggregation method: {aggregation}, using mean")
            aggregated = embeddings.mean(axis=0)
        
        return aggregated


class SentimentEmbeddingAggregator:
    """
    Aggregate news headlines per day with embeddings and sentiment.
    Integrates with existing Stock1 sentiment analyzer.
    """
    
    def __init__(self, use_finbert: bool = True, reduce_dim: bool = True,
                 target_dim: int = 32):
        """
        Args:
            use_finbert: Whether to use FinBERT embeddings
            reduce_dim: Whether to reduce embedding dimensionality
            target_dim: Target dimension for embeddings
        """
        self.use_finbert = use_finbert and TRANSFORMERS_AVAILABLE
        
        if self.use_finbert:
            from ml_prediction.config import config
            self.embedder = FinBERTEmbedder(
                model_name=config.nlp.finbert_model_name,
                reduce_dim=reduce_dim,
                target_dim=target_dim,
                cache_dir=config.nlp.finbert_cache_dir
            )
        else:
            self.embedder = None
            logger.info("Using sentiment-only features (no FinBERT embeddings)")
    
    def aggregate_daily_news(self, news_items: List[Dict],
                            date: pd.Timestamp) -> Dict:
        """
        Aggregate news for a specific day.
        
        Args:
            news_items: List of news dicts with 'title', 'sentiment_score', etc.
            date: Date to aggregate for
        
        Returns:
            Dictionary with aggregated sentiment and embeddings
        """
        if len(news_items) == 0:
            return self._empty_aggregation()
        
        # Extract headlines
        headlines = [item.get('title', '') for item in news_items if item.get('title')]
        
        if len(headlines) == 0:
            return self._empty_aggregation()
        
        # Get embeddings if using FinBERT
        if self.use_finbert and self.embedder is not None:
            embedding = self.embedder.embed_headlines(headlines, aggregation="mean")
        else:
            embedding = None
        
        # Aggregate sentiment scores (from existing Stock1 sentiment analyzer)
        sentiment_scores = [item.get('sentiment_score', 0.0) for item in news_items]
        avg_sentiment = np.mean(sentiment_scores) if sentiment_scores else 0.0
        
        # Count sentiment types
        positive_count = sum(1 for item in news_items 
                           if item.get('sentiment_label') == 'Positive')
        negative_count = sum(1 for item in news_items 
                           if item.get('sentiment_label') == 'Negative')
        neutral_count = len(news_items) - positive_count - negative_count
        
        return {
            'date': date,
            'sentiment_score': avg_sentiment,
            'sentiment_positive_ratio': positive_count / len(news_items),
            'sentiment_negative_ratio': negative_count / len(news_items),
            'sentiment_neutral_ratio': neutral_count / len(news_items),
            'news_count': len(news_items),
            'embedding': embedding
        }
    
    def _empty_aggregation(self) -> Dict:
        """Return empty aggregation when no news available"""
        dim = 32 if self.use_finbert else 0
        
        result = {
            'date': None,
            'sentiment_score': 0.0,
            'sentiment_positive_ratio': 0.5,
            'sentiment_negative_ratio': 0.5,
            'sentiment_neutral_ratio': 0.0,
            'news_count': 0
        }
        
        if self.use_finbert:
            result['embedding'] = np.zeros(dim)
        
        return result
    
    def create_embedding_features(self, aggregated_data: List[Dict],
                                 prefix: str = "finbert") -> pd.DataFrame:
        """
        Convert aggregated embeddings to DataFrame columns.
        
        Args:
            aggregated_data: List of aggregated news dicts
            prefix: Prefix for embedding column names
        
        Returns:
            DataFrame with embedding features
        """
        if not aggregated_data or not self.use_finbert:
            return pd.DataFrame()
        
        # Extract embeddings
        embeddings = [item.get('embedding') for item in aggregated_data]
        embeddings = [e for e in embeddings if e is not None]
        
        if len(embeddings) == 0:
            return pd.DataFrame()
        
        # Create DataFrame
        embedding_dim = embeddings[0].shape[0]
        embedding_cols = [f"{prefix}_dim_{i}" for i in range(embedding_dim)]
        
        df = pd.DataFrame(embeddings, columns=embedding_cols)
        
        # Add other features
        df['date'] = [item['date'] for item in aggregated_data]
        df['sentiment_score'] = [item['sentiment_score'] for item in aggregated_data]
        df['news_count'] = [item['news_count'] for item in aggregated_data]
        
        return df
