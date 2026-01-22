"""
Advanced Multimodal Stock Prediction Module

This module provides state-of-the-art ML models for stock prediction:
- FinBERT embeddings for news sentiment
- LSTM fusion models (price + sentiment)
- Temporal Fusion Transformer (TFT) with interpretability
- Realistic backtesting engine

Designed to work alongside existing Stock1 analytics without modifications.
"""

__version__ = "0.1.0"
__author__ = "Stock1 Team"

# Import key components for easy access
from .config import Config

__all__ = ["Config"]
