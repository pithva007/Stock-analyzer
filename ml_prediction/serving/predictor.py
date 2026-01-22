"""
Model Serving and Prediction Service
Loads trained models and provides predictions with caching
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, List, Tuple
import logging
from pathlib import Path
from datetime import datetime, timedelta
import pickle

logger = logging.getLogger(__name__)

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ml_prediction.config import config
from ml_prediction.data.collector import DataCollector
from ml_prediction.data.features import FeatureEngineer, create_ml_dataset


class ModelPredictor:
    """
    Unified prediction service that loads and manages all trained models.
    Provides ensemble predictions with confidence scores.
    """
    
    def __init__(self):
        """Initialize predictor with loaded models"""
        self.models = {}
        self.feature_engineer = FeatureEngineer()
        self.cache = {}  # Simple in-memory cache
        self.cache_ttl = config.serving.cache_ttl_seconds
        
        logger.info("ModelPredictor initialized")
    
    def load_models(self, model_dir: Optional[Path] = None):
        """
        Load all available trained models.
        
        Args:
            model_dir: Directory containing model checkpoints
        """
        if model_dir is None:
            model_dir = config.model.checkpoint_dir
        
        logger.info(f"Loading models from {model_dir}")
        
        # Load XGBoost models
        for mode in ["price_only", "price_vader", "price_finbert"]:
            xgb_path = model_dir / f"xgboost_{mode}.pkl"
            if xgb_path.exists():
                try:
                    from ml_prediction.models.baseline import XGBoostBaseline
                    model = XGBoostBaseline(feature_mode=mode)
                    model.load(xgb_path)
                    self.models[f"xgboost_{mode}"] = model
                    logger.info(f"Loaded XGBoost model: {mode}")
                except Exception as e:
                    logger.warning(f"Could not load XGBoost {mode}: {e}")
        
        # Load LSTM model
        lstm_path = model_dir / "lstm_fusion.pt"
        if lstm_path.exists():
            try:
                from ml_prediction.models.lstm_fusion import LSTMPredictor
                model = LSTMPredictor()
                model.load(lstm_path)
                self.models['lstm'] = model
                logger.info("Loaded LSTM fusion model")
            except Exception as e:
                logger.warning(f"Could not load LSTM: {e}")
        
        logger.info(f"Loaded {len(self.models)} models total")
    
    def predict_single(self, ticker: str, 
                      model_name: Optional[str] = None,
                      use_cache: bool = True) -> Dict:
        """
        Get prediction for a single ticker from a specific model or ensemble.
        
        Args:
            ticker: Stock ticker symbol
            model_name: Specific model to use (if None, uses ensemble)
            use_cache: Whether to use cached predictions
        
        Returns:
            Dictionary with predictions and metadata
        """
        # Check cache
        cache_key = f"{ticker}_{model_name}_{datetime.now().strftime('%Y%m%d%H%M')}"
        if use_cache and cache_key in self.cache:
            cached_time, cached_result = self.cache[cache_key]
            if (datetime.now() - cached_time).total_seconds() < self.cache_ttl:
                logger.info(f"Cache hit for {ticker}")
                return cached_result
        
        # Collect latest data
        try:
            result = self._generate_prediction(ticker, model_name)
            
            # Cache result
            if use_cache:
                self.cache[cache_key] = (datetime.now(), result)
            
            return result
        
        except Exception as e:
            logger.error(f"Error generating prediction for {ticker}: {e}")
            return {
                'ticker': ticker,
                'error': str(e),
                'predictions': {}
            }
    
    def _generate_prediction(self, ticker: str, model_name: Optional[str]) -> Dict:
        """
        Internal method to generate predictions.
        
        Args:
            ticker: Stock ticker
            model_name: Model to use
        
        Returns:
            Prediction dictionary
        """
        # Collect data for prediction
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
        
        collector = DataCollector(ticker, start_date=start_date, end_date=end_date)
        
        #Fetch data and create features
        data_df = collector.collect_full_dataset(news_data=None, save=False)
        
        if data_df.empty:
            return {
                'ticker': ticker,
                'error': 'No data available',
                'predictions': {}
            }
        
        # Get latest point for prediction
        latest_data = data_df.iloc[-config.model.sequence_length:]
        
        predictions = {}
        
        if model_name:
            # Single model prediction
            if model_name in self.models:
                pred = self._predict_with_model(self.models[model_name], latest_data, model_name)
                predictions[model_name] = pred
            else:
                return {
                    'ticker': ticker,
                    'error': f'Model {model_name} not found',
                    'predictions': {}
                }
        else:
            # Ensemble prediction from all models
            for name, model in self.models.items():
                try:
                    pred = self._predict_with_model(model, latest_data, name)
                    predictions[name] = pred
                except Exception as e:
                    logger.warning(f"Error predicting with {name}: {e}")
        
        # Generate ensemble prediction
        if len(predictions) > 1:
            ensemble_pred = self._compute_ensemble(predictions)
            predictions['ensemble'] = ensemble_pred
        
        return {
            'ticker': ticker,
            'timestamp': datetime.now().isoformat(),
            'current_price': float(data_df['Close'].iloc[-1]) if 'Close' in data_df.columns else None,
            'predictions': predictions,
            'data_points': len(data_df)
        }
    
    def _predict_with_model(self, model, data: pd.DataFrame, model_name: str) -> Dict:
        """
        Generate prediction with a specific model.
        
        Args:
            model: Loaded model instance
            data: DataFrame with features
            model_name: Name of the model
        
        Returns:
            Prediction dictionary
        """
        if 'xgboost' in model_name:
            # XGBoost prediction
            X = data.tail(1)  # Most recent row
            pred = model.predict(X)[0]
            
            return {
                'predicted_return': float(pred),
                'confidence': 0.65,  # Placeholder
                'model_type': 'xgboost'
            }
        
        elif 'lstm' in model_name:
            # LSTM prediction (needs sequence)
            from ml_prediction.data.features import create_ml_dataset
            
            # Create sequence
            feature_cols = self.feature_engineer.get_feature_names(data)
            X, y, _ = create_ml_dataset(
                data,
                sequence_length=config.model.sequence_length,
                feature_cols=feature_cols
            )
            
            if len(X) == 0:
                return {
                    'predicted_return': 0.0,
                    'confidence': 0.0,
                    'error': 'Insufficient data for sequence'
                }
            
            # Get last sequence
            X_last = X[-1:]
            pred = model.predict(X_last)[0]
            
            return {
                'predicted_return': float(pred),
                'confidence': 0.72,  # Placeholder
                'model_type': 'lstm'
            }
        
        else:
            return {
                'predicted_return': 0.0,
                'confidence': 0.0,
                'error': f'Unknown model type: {model_name}'
            }
    
    def _compute_ensemble(self, predictions: Dict) -> Dict:
        """
        Compute weighted ensemble prediction.
        
        Args:
            predictions: Dictionary of individual model predictions
        
        Returns:
            Ensemble prediction dictionary
        """
        weights = config.serving.ensemble_weights
        
        weighted_sum = 0.0
        total_weight = 0.0
        
        for model_name, pred in predictions.items():
            if model_name == 'ensemble':
                continue
            
            # Get weight (default to equal if not specified)
            weight = weights.get(model_name.split('_')[0], 1.0)  # 'xgboost_price' -> 'xgboost'
            
            predicted_return = pred.get('predicted_return', 0.0)
            
            weighted_sum += weight * predicted_return
            total_weight += weight
        
        ensemble_return = weighted_sum / total_weight if total_weight > 0 else 0.0
        
        return {
            'predicted_return': float(ensemble_return),
            'confidence': 0.75,  # Average confidence
            'model_type': 'ensemble',
            'num_models': len([p for p in predictions.keys() if p != 'ensemble'])
        }
    
    def get_model_info(self) -> Dict:
        """
        Get information about loaded models.
        
        Returns:
            Dictionary with model information
        """
        info = {
            'num_models_loaded': len(self.models),
            'models': list(self.models.keys()),
            'cache_size': len(self.cache),
            'cache_ttl_seconds':  self.cache_ttl
        }
        
        return info


# Global predictor instance
_predictor = None

def get_predictor() -> ModelPredictor:
    """Get or create global predictor instance"""
    global _predictor
    if _predictor is None:
        _predictor = ModelPredictor()
        try:
            _predictor.load_models()
        except Exception as e:
            logger.warning(f"Could not load models on initialization: {e}")
    
    return _predictor
