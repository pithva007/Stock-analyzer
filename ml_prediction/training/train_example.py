"""
Example Training Script for ML Prediction Models
Shows how to train XGBoost baseline and LSTM fusion models
"""

import sys
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml_prediction.data.collector import DataCollector, get_train_val_test_split
from ml_prediction.data.features import create_ml_dataset
from ml_prediction.models.baseline import XGBoostBaseline, compare_feature_modes
from ml_prediction.models.lstm_fusion import LSTMPredictor
from ml_prediction.config import config


def train_xgboost_baseline(ticker: str = "RELIANCE.NS"):
    """
    Train XGBoost baseline models and compare feature modes.
    
    Args:
        ticker: Stock ticker to train on
    """
    logger.info(f"="*60)
    logger.info(f"Training XGBoost Baseline Models for {ticker}")
    logger.info(f"="*60)
    
    # Step 1: Collect data
    logger.info("\n[1/4] Collecting data...")
    collector = DataCollector(ticker)
    data_df = collector.collect_full_dataset(news_data=None, save=True)
    
    if data_df.empty:
        logger.error("No data collected. Exiting.")
        return
    
    logger.info(f"Collected {len(data_df)} rows with {len(data_df.columns)} columns")
    
    # Step 2: Split data
    logger.info("\n[2/4] Splitting data...")
    train_df, val_df, test_df = get_train_val_test_split(data_df)
    
    # Prepare features and targets
    X_train = train_df.drop(columns=['target'], errors='ignore')
    y_train = train_df['target'].dropna()
    
    X_val = val_df.drop(columns=['target'], errors='ignore')
    y_val = val_df['target'].dropna()
    
    X_test = test_df.drop(columns=['target'], errors='ignore')
    y_test = test_df['target'].dropna()
    
    # Align indices (remove rows with NaN targets)
    X_train = X_train.loc[y_train.index]
    X_val = X_val.loc[y_val.index]
    X_test = X_test.loc[y_test.index]
    
    logger.info(f"Train: {len(X_train)} samples")
    logger.info(f"Val: {len(X_val)} samples")
    logger.info(f"Test: {len(X_test)} samples")
    
    # Step 3: Train models with different feature modes
    logger.info("\n[3/4] Training XG Boost models...")
    
    comparison_df = compare_feature_modes(
        train_data=(X_train, y_train),
        val_data=(X_val, y_val),
        test_data=(X_test, y_test)
    )
    
    # Step 4: Display results
    logger.info("\n[4/4] Results:")
    logger.info("\n" + "="*60)
    logger.info("XGBoost Feature Mode Comparison:")
    logger.info("="*60)
    print(comparison_df.to_string(index=False))
    
    # Save best model
    if not comparison_df.empty:
        best_model_name = comparison_df.loc[comparison_df['eval_rmse'].idxmin(), 'feature_mode']
        logger.info(f"\n✅ Best model: {best_model_name}")
        logger.info(f"Saved to: {config.model.checkpoint_dir}/xgboost_{best_model_name}.pkl")


def train_lstm_fusion(ticker: str = "RELIANCE.NS"):
    """
    Train LSTM fusion model.
    
    Args:
        ticker: Stock ticker to train on
    """
    logger.info(f"="*60)
    logger.info(f"Training LSTM Fusion Model for {ticker}")
    logger.info(f"="*60)
    
    # Step 1: Collect data
    logger.info("\n[1/5] Collecting data...")
    collector = DataCollector(ticker)
    data_df = collector.collect_full_dataset(news_data=None, save=True)
    
    if data_df.empty:
        logger.error("No data collected. Exiting.")
        return
    
    # Step 2: Split data
    logger.info("\n[2/5] Splitting data...")
    train_df, val_df, test_df = get_train_val_test_split(data_df)
    
    # Step 3: Create sequences
    logger.info("\n[3/5] Creating sequences...")
    
    from ml_prediction.data.features import FeatureEngineer
    engineer = FeatureEngineer()
    
    feature_cols = engineer.get_feature_names(train_df)
    
    X_train, y_train, _ = create_ml_dataset(
        train_df,
        sequence_length=config.model.sequence_length,
        feature_cols=feature_cols
    )
    
    X_val, y_val, _ = create_ml_dataset(
        val_df,
        sequence_length=config.model.sequence_length,
        feature_cols=feature_cols
    )
    
    X_test, y_test, _ = create_ml_dataset(
        test_df,
        sequence_length=config.model.sequence_length,
        feature_cols=feature_cols
    )
    
    logger.info(f"Train sequences: {X_train.shape}")
    logger.info(f"Val sequences: {X_val.shape}")
    logger.info(f"Test sequences: {X_test.shape}")
    
    if len(X_train) == 0:
        logger.error("Not enough data for sequences. Need more historical data.")
        return
    
    #  Step 4: Train LSTM
    logger.info("\n[4/5] Training LSTM...")
    
    lstm_model = LSTMPredictor(input_dim=X_train.shape[2])
    
    history = lstm_model.fit(
        X_train, y_train,
        X_val, y_val
    )
    
    # Step 5: Evaluate
    logger.info("\n[5/5] Evaluating...")
    
    test_metrics = lstm_model.evaluate(X_test, y_test)
    
    logger.info("\n" + "="*60)
    logger.info("LSTM Test Results:")
    logger.info("="*60)
    for metric, value in test_metrics.items():
        logger.info(f"{metric}: {value:.6f}" if isinstance(value, float) else f"{metric}: {value}")
    
    # Save model
    lstm_model.save()
    logger.info(f"\n✅ Model saved to: {config.model.checkpoint_dir}/lstm_fusion.pt")


def main():
    """Main training script"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train ML prediction models")
    parser.add_argument("--ticker", type=str, default="RELIANCE.NS", help="Stock ticker")
    parser.add_argument("--model", type=str, choices=["xgboost", "lstm", "all"], default="all",
                       help="Which model(s) to train")
    
    args = parser.parse_args()
    
    if args.model in ["xgboost", "all"]:
        try:
            train_xgboost_baseline(args.ticker)
        except Exception as e:
            logger.error(f"XGBoost training failed: {e}", exc_info=True)
    
    if args.model in ["lstm", "all"]:
        try:
            train_lstm_fusion(args.ticker)
        except Exception as e:
            logger.error(f"LSTM training failed: {e}", exc_info=True)
    
    logger.info("\n✅ Training complete!")


if __name__ == "__main__":
    main()
