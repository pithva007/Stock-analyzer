"""
Explainable AI Layer
Generate human-readable explanations for ML predictions using feature importance
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import SHAP, fallback to simple feature importance
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP not available. Using simple feature importance.")


class ExplainabilityEngine:
    """Generate explanations for ML predictions."""
    
    # Human-readable feature names
    FEATURE_NAMES = {
        'Close': 'Current Price',
        'RSI': 'RSI Indicator',
        'MACD': 'MACD Indicator',
        'MACD_Signal': 'MACD Signal Line',
        'SMA_50': '50-Day Moving Average',
        'SMA_200': '200-Day Moving Average',
        'BB_Up': 'Bollinger Band Upper',
        'BB_Low': 'Bollinger Band Lower',
        'ATR': 'Average True Range (Volatility)',
        'Stoch_K': 'Stochastic K',
        'Stoch_D': 'Stochastic D',
        'ADX': 'Trend Strength (ADX)',
        'Volume_Ratio': 'Volume vs Average',
        'Momentum': 'Price Momentum',
        'ROC': 'Rate of Change',
        'Price_Change': 'Price Change',
        'Volatility_Ratio': 'Volatility Ratio',
        'Price_vs_Resistance': 'Price vs Resistance',
        'Price_vs_Support': 'Price vs Support',
        'Williams_R': 'Williams %R',
        'Price_Position': 'Price Position in Range'
    }
    
    def __init__(self, model, feature_names: List[str]):
        """
        Args:
            model: Trained ML model (sklearn/xgboost)
            feature_names: List of feature column names
        """
        self.model = model
        self.feature_names = feature_names
    
    def get_feature_importance(self, X: pd.DataFrame) -> Dict[str, float]:
        """
        Get feature importance scores.
        
        Args:
            X: Feature DataFrame for prediction
        
        Returns:
            {feature_name: importance_score}
        """
        if SHAP_AVAILABLE and hasattr(self.model, 'predict'):
            try:
                # Use SHAP for importance
                explainer = shap.TreeExplainer(self.model)
                shap_values = explainer.shap_values(X)
                
                # Get mean absolute SHAP values
                if isinstance(shap_values, list):
                    shap_values = shap_values[0]
                
                mean_shap = np.abs(shap_values).mean(axis=0)
                importance_dict = {
                    feature: float(importance)
                    for feature, importance in zip(self.feature_names, mean_shap)
                }
            except Exception as e:
                logger.warning(f"SHAP calculation failed: {e}. Using model feature importance.")
                importance_dict = self._get_model_importance()
        else:
            # Fallback to model's feature importance
            importance_dict = self._get_model_importance()
        
        return importance_dict
    
    def _get_model_importance(self) -> Dict[str, float]:
        """Get feature importance from model directly."""
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            return {
                feature: float(importance)
                for feature, importance in zip(self.feature_names, importances)
            }
        elif isinstance(self.model, dict) and 'xgb' in self.model:
            # Ensemble model
            importances = self.model['xgb'].feature_importances_
            return {
                feature: float(importance)
                for feature, importance in zip(self.feature_names, importances)
            }
        else:
            # No feature importance available
            logger.warning("Model doesn't support feature importance")
            return {feature: 0.0 for feature in self.feature_names}
    
    def get_top_factors(self, X: pd.DataFrame, top_n: int = 5) -> List[Tuple[str, float, str]]:
        """
        Get top N influential features with explanations.
        
        Args:
            X: Feature DataFrame
            top_n: Number of top features to return
        
        Returns:
            [(feature_name, importance, explanation), ...]
        """
        importance = self.get_feature_importance(X)
        
        # Sort by importance
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
        
        # Add explanations
        explained_factors = []
        for feature, imp_value in sorted_features:
            human_name = self.FEATURE_NAMES.get(feature, feature)
            current_value = X[feature].iloc[-1] if feature in X.columns else 0
            explanation = self._generate_factor_explanation(feature, current_value)
            
            explained_factors.append((human_name, imp_value, explanation))
        
        return explained_factors
    
    def _generate_factor_explanation(self, feature: str, value: float) -> str:
        """Generate human-readable explanation for a factor."""
        explanations = {
            'RSI': f"RSI at {value:.1f} - {'Oversold' if value < 30 else 'Overbought' if value > 70 else 'Neutral'}",
            'MACD': f"MACD {'positive' if value > 0 else 'negative'} momentum",
            'SMA_50': "Price position relative to 50-day average",
            'SMA_200': "Long-term trend indicator",
            'Momentum': f"{'Strong upward' if value > 0.05 else 'Strong downward' if value < -0.05 else 'Weak'} momentum",
            'Volume_Ratio': f"Volume is {value:.1f}x average",
            'ADX': f"Trend strength: {'Strong' if value > 25 else 'Weak'}",
            'Volatility_Ratio': f"Volatility: {'High' if value > 0.03 else 'Low'}",
            'Price_Change': f"Recent price change: {value*100:.1f}%"
        }
        
        return explanations.get(feature, f"Value: {value:.2f}")
    
    def generate_explanation(self, X: pd.DataFrame, prediction: float, 
                           current_price: float, signal: str = None) -> str:
        """
        Generate complete human-readable explanation.
        
        Args:
            X: Feature DataFrame
            prediction: Predicted price
            current_price: Current stock price
            signal: Trading signal (BUY/HOLD/SELL)
        
        Returns:
            Human-readable explanation string
        """
        top_factors = self.get_top_factors(X, top_n=3)
        
        # Calculate predicted change
        change_pct = ((prediction - current_price) / current_price) * 100
        
        # Build explanation
        if signal:
            explanation = f"Signal: {signal}\n\n"
        else:
            explanation = ""
        
        explanation += f"Predicted 7-day target: ₹{prediction:.2f} ({change_pct:+.1f}%)\n\n"
        explanation += "Key factors influencing this prediction:\n\n"
        
        for idx, (factor_name, importance, factor_explanation) in enumerate(top_factors, 1):
            importance_pct = (importance / sum(imp for _, imp, _ in top_factors)) * 100
            explanation += f"{idx}. {factor_name} ({importance_pct:.0f}% influence)\n"
            explanation += f"   {factor_explanation}\n\n"
        
        return explanation
    
    def create_explanation_card(self, X: pd.DataFrame, prediction: float,
                               current_price: float, confidence: float) -> Dict:
        """
        Create structured explanation card for UI display.
        
        Args:
            X: Feature DataFrame
            prediction: Predicted price
            current_price: Current price
            confidence: Model confidence (0-100)
        
        Returns:
            {
                'summary': str,
                'top_factors': list,
                'confidence': float,
                'prediction': dict,
                'detailed_explanation': str
            }
        """
        top_factors = self.get_top_factors(X, top_n=5)
        change_pct = ((prediction - current_price) / current_price) * 100
        
        # Create summary
        direction = "upward" if change_pct > 0 else "downward"
        summary = f"The model predicts a {abs(change_pct):.1f}% {direction} movement over the next 7 days."
        
        # Format top factors for UI
        factors_list = []
        total_importance = sum(imp for _, imp, _ in top_factors)
        
        for factor_name, importance, factor_explanation in top_factors:
            influence_pct = (importance / total_importance) * 100 if total_importance > 0 else 0
            factors_list.append({
                'name': factor_name,
                'influence_percentage': round(influence_pct, 1),
                'explanation': factor_explanation,
                'importance_score': round(importance, 4)
            })
        
        return {
            'summary': summary,
            'top_factors': factors_list,
            'confidence': confidence,
            'prediction': {
                'target_price': round(prediction, 2),
                'current_price': round(current_price, 2),
                'change_percentage': round(change_pct, 2),
                'direction': 'UP' if change_pct > 0 else 'DOWN'
            },
            'detailed_explanation': self.generate_explanation(X, prediction, current_price),
            'model_type': 'Ensemble ML' if isinstance(self.model, dict) else 'ML Model'
        }
