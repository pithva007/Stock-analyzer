"""
XGBoost Baseline Model
Simple but powerful baseline for stock prediction
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple, List
import logging
import pickle
from pathlib import Path

logger = logging.getLogger(__name__)

# Check if xgboost is available
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost not available. Install with: pip install xgboost")

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ml_prediction.config import config


class XGBoostBaseline:
    """
    XGBoost baseline model for stock return prediction.
    
    Supports three training phases:
    1. Price features only (technicals)
    2. Price + VADER sentiment
    3. Price + FinBERT embeddings
    """
    
    def __init__(self, feature_mode: str = "price_only",
                 **xgb_params):
        """
        Args:
            feature_mode: One of 'price_only', 'price_vader', 'price_finbert'
            **xgb_params: Additional XGBoost parameters (overrides config)
        """
        self.feature_mode = feature_mode
        
        # Merge config params with custom params
        self.params = {**config.model.xgb_params, **xgb_params}
        
        self.model = None
        self.feature_names = None
        self.scaler = None
        
        if not XGBOOST_AVAILABLE:
            logger.error("XGBoost not installed, model will not work")
    
    def fit(self, X: pd.DataFrame, y: pd.Series,
            eval_set: Optional[List[Tuple]] = None,
            early_stopping_rounds: int = 10) -> Dict:
        """
        Train the XGBoost model.
        
        Args:
            X: Feature DataFrame
            y: Target Series (returns)
            eval_set: Optional validation set [(X_val, y_val)]
            early_stopping_rounds: Early stopping patience
        
        Returns:
            Dictionary with training metrics
        """
        if not XGBOOST_AVAILABLE:
            logger.error("Cannot train: XGBoost not available")
            return {}
        
        # Filter features based on mode
        X_filtered = self._filter_features(X)
        self.feature_names = list(X_filtered.columns)
        
        logger.info(f"Training XGBoost in mode: {self.feature_mode}")
        logger.info(f"Features: {len(self.feature_names)} columns")
        logger.info(f"Training samples: {len(X_filtered)}")
        
        # Initialize model
        self.model = XGBRegressor(**self.params)
        
        # Prepare eval set if provided
        eval_set_filtered = None
        if eval_set:
            eval_set_filtered = [(self._filter_features(X_val), y_val) 
                                for X_val, y_val in eval_set]
        
        # Train
        self.model.fit(
            X_filtered, y,
            eval_set=eval_set_filtered,
            early_stopping_rounds=early_stopping_rounds if eval_set else None,
            verbose=False
        )
        
        # Calculate training metrics
        y_pred_train = self.model.predict(X_filtered)
        metrics = self._calculate_metrics(y, y_pred_train, prefix="train")
        
        # Validation metrics if provided
        if eval_set:
            X_val, y_val = eval_set[0]
            X_val_filtered = self._filter_features(X_val)
            y_pred_val = self.model.predict(X_val_filtered)
            val_metrics = self._calculate_metrics(y_val, y_pred_val, prefix="val")
            metrics.update(val_metrics)
        
        logger.info(f"Training complete. Val RMSE: {metrics.get('val_rmse', 'N/A'):.6f}")
        
        return metrics
    
    def predict(self, X: pd. DataFrame) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Feature DataFrame
        
        Returns:
            Predictions array
        """
        if self.model is None:
            logger.error("Model not trained yet")
            return np.zeros(len(X))
        
        X_filtered = self._filter_features(X)
        
        # Ensure all required features are present
        missing_features = set(self.feature_names) - set(X_filtered.columns)
        if missing_features:
            logger.warning(f"Missing features: {missing_features}, filling with zeros")
            for feat in missing_features:
                X_filtered[feat] = 0.0
        
        # Reorder columns to match training
        X_filtered = X_filtered[self.feature_names]
        
        predictions = self.model.predict(X_filtered)
        return predictions
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """
        Evaluate model performance.
        
        Args:
            X: Feature DataFrame
            y: True targets
        
        Returns:
            Dictionary of metrics
        """
        y_pred = self.predict(X)
        metrics = self._calculate_metrics(y, y_pred, prefix="eval")
        return metrics
    
    def _filter_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Filter features based on feature_mode.
        
        Args:
            X: Full feature DataFrame
        
        Returns:
            Filtered DataFrame
        """
        X = X.copy()
        
        # Always exclude these
        exclude_cols = {'Date', 'Datetime', 'target', 'next_return'}
        
        if self.feature_mode == "price_only":
            # Exclude sentiment and embedding features
            cols_to_drop = [col for col in X.columns 
                          if 'sentiment' in col.lower() or 'finbert' in col.lower() 
                          or 'news' in col.lower() or col in exclude_cols]
        
        elif self.feature_mode == "price_vader":
            # Include VADER sentiment, exclude FinBERT
            cols_to_drop = [col for col in X.columns 
                          if 'finbert' in col.lower() or col in exclude_cols]
        
        elif self.feature_mode == "price_finbert":
            # Include everything
            cols_to_drop = list(exclude_cols)
        
        else:
            logger.warning(f"Unknown feature_mode: {self.feature_mode}, using all features")
            cols_to_drop = list(exclude_cols)
        
        # Drop columns
        cols_to_drop = [col for col in cols_to_drop if col in X.columns]
        X_filtered = X.drop(columns=cols_to_drop)
        
        # Drop any remaining non-numeric columns
        X_filtered = X_filtered.select_dtypes(include=[np.number])
        
        return X_filtered
    
    @staticmethod
    def _calculate_metrics(y_true: pd.Series, y_pred: np.ndarray,
                          prefix: str = "") -> Dict:
        """
        Calculate regression metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            prefix: Prefix for metric names
        
        Returns:
            Dictionary of metrics
        """
        # Drop NaN values
        mask = ~(pd.isna(y_true) | pd.isna(y_pred))
        y_true_clean = y_true[mask]
        y_pred_clean = y_pred[mask]
        
        if len(y_true_clean) == 0:
            return {}
        
        # Regression metrics
        rmse = np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))
        mae = mean_absolute_error(y_true_clean, y_pred_clean)
        r2 = r2_score(y_true_clean, y_pred_clean)
        
        # Directional accuracy (sign prediction)
        direction_correct = (np.sign(y_true_clean) == np.sign(y_pred_clean)).sum()
        direction_accuracy = direction_correct / len(y_true_clean)
        
        metrics = {
            f"{prefix}_rmse": rmse,
            f"{prefix}_mae": mae,
            f"{prefix}_r2": r2,
            f"{prefix}_directional_accuracy": direction_accuracy,
            f"{prefix}_samples": len(y_true_clean)
        }
        
        return metrics
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance.
        
        Args:
            top_n: Number of top features to return
        
        Returns:
            DataFrame with feature importance
        """
        if self.model is None:
            logger.error("Model not trained yet")
            return pd.DataFrame()
        
        importance = self.model.feature_importances_
        
        df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        })
        
        df = df.sort_values('importance', ascending=False).head(top_n)
        
        return df
    
    def save(self, filepath: Optional[Path] = None):
        """
        Save model to disk.
        
        Args:
            filepath: Path to save (defaults to config checkpoint_dir)
        """
        if self.model is None:
            logger.error("No model to save")
            return
        
        if filepath is None:
            filepath = config.model.checkpoint_dir / f"xgboost_{self.feature_mode}.pkl"
        
        try:
            with open(filepath, 'wb') as f:
                pickle.dump({
                    'model': self.model,
                    'feature_names': self.feature_names,
                    'feature_mode': self.feature_mode,
                    'params': self.params
                }, f)
            
            logger.info(f"Model saved to {filepath}")
        
        except Exception as e:
            logger.error(f"Error saving model: {e}")
    
    def load(self, filepath: Path):
        """
        Load model from disk.
        
        Args:
            filepath: Path to load from
        """
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            
            self.model = data['model']
            self.feature_names = data['feature_names']
            self.feature_mode = data.get('feature_mode', 'price_only')
            self.params = data.get('params', {})
            
            logger.info(f"Model loaded from {filepath}")
        
        except Exception as e:
            logger.error(f"Error loading model: {e}")


def compare_feature_modes(train_data: Tuple[pd.DataFrame, pd.Series],
                         val_data: Tuple[pd.DataFrame, pd.Series],
                         test_data: Tuple[pd.DataFrame, pd.Series]) -> pd.DataFrame:
    """
    Compare XGBoost performance across different feature modes.
    
    Args:
        train_data: (X_train, y_train)
        val_data: (X_val, y_val)
        test_data: (X_test, y_test)
    
    Returns:
        DataFrame comparing performance metrics
    """
    X_train, y_train = train_data
    X_val, y_val = val_data
    X_test, y_test = test_data
    
    modes = ["price_only", "price_vader", "price_finbert"]
    results = []
    
    for mode in modes:
        logger.info(f"\n{'='*50}")
        logger.info(f"Training mode: {mode}")
        logger.info(f"{'='*50}")
        
        # Train model
        model = XGBoostBaseline(feature_mode=mode)
        
        try:
            # Train with early stopping on validation set
            metrics = model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=10
            )
            
            # Evaluate on test set
            test_metrics = model.evaluate(X_test, y_test)
            
            # Combine results
            result = {
                'feature_mode': mode,
                **test_metrics,
                'val_rmse': metrics.get('val_rmse'),
                'val_directional_accuracy': metrics.get('val_directional_accuracy')
            }
            
            results.append(result)
            
            logger.info(f"Test RMSE: {test_metrics['eval_rmse']:.6f}")
            logger.info(f"Test Directional Accuracy: {test_metrics['eval_directional_accuracy']:.4f}")
        
        except Exception as e:
            logger.error(f"Error training {mode}: {e}")
            continue
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results)
    
    return comparison_df
