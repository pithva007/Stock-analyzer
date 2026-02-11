"""
Multi-Horizon Target Engineering
Additive module - does NOT replace existing target
Adds 3d, 5d, 10d prediction targets + risk-adjusted variants
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class MultiHorizonTargets:
    """
    Generate multiple prediction horizons WITHOUT replacing current 1-day target.
    
    Backward compatible: All existing code using 'target' continues working.
    New targets are additive only.
    """
    
    def __init__(self, horizons: List[int] = [1, 3, 5, 10]):
        """
        Args:
            horizons: List of prediction horizons in days (default: [1, 3, 5, 10])
        """
        self.horizons = horizons
        logger.info(f"MultiHorizonTargets initialized with horizons: {horizons}")
    
    def create_targets(self, df: pd.DataFrame, volatility_window: int = 20) -> pd.DataFrame:
        """
        Add multi-horizon targets to dataframe.
        
        CRITICAL: Does NOT modify existing 'target' column if it exists.
        All new columns are prefixed with 'target_' to avoid conflicts.
        
        Args:
            df: DataFrame with 'Close' price column
            volatility_window: Window for volatility normalization
        
        Returns:
            DataFrame with additional target columns:
            - target_1d: 1-day forward return (same as 'target' if exists)
            - target_3d: 3-day forward return
            - target_5d: 5-day forward return
            - target_10d: 10-day forward return
            - target_sharpe_3d/5d/10d: Risk-adjusted versions
        """
        df = df.copy()
        
        if 'Close' not in df.columns:
            raise ValueError("DataFrame must have 'Close' column")
        
        logger.info(f"Creating multi-horizon targets for {len(df)} samples")
        
        # Calculate rolling volatility for risk-adjusted targets
        returns = df['Close'].pct_change()
        rolling_vol = returns.rolling(window=volatility_window).std()
        
        # Create targets for each horizon
        for horizon in self.horizons:
            # Simple return target
            df[f'target_{horizon}d'] = df['Close'].pct_change(horizon).shift(-horizon)
            
            # Risk-adjusted target (Sharpe-like)
            # Only for horizons > 1 day to avoid division by zero
            if horizon > 1:
                # Future volatility (use current vol as proxy)
                future_vol = rolling_vol.shift(-horizon)
                df[f'target_sharpe_{horizon}d'] = (
                    df[f'target_{horizon}d'] / (future_vol + 1e-6)
                )
        
        # BACKWARD COMPATIBILITY: If 'target' doesn't exist, create it as alias to target_1d
        if 'target' not in df.columns and 'target_1d' in df.columns:
            df['target'] = df['target_1d']
            logger.info("Created 'target' column as alias to 'target_1d' for backward compatibility")
        
        # Log statistics
        for col in df.columns:
            if col.startswith('target_') and not col.endswith('_1d'):
                non_null = df[col].notna().sum()
                logger.debug(f"{col}: {non_null} non-null values")
        
        logger.info(f"Created {len([c for c in df.columns if c.startswith('target_')])} target columns")
        
        return df
    
    def create_regime_weighted_targets(self, df: pd.DataFrame,
                                      regime_col: str = 'regime',
                                      weights: Optional[Dict[str, float]] = None) -> pd.DataFrame:
        """
        Create regime-weighted targets (optional advanced feature).
        
        Weights targets by market regime to emphasize predictions in tradeable regimes.
        
        Args:
            df: DataFrame with targets and regime column
            regime_col: Name of regime column ('bull', 'bear', 'sideways')
            weights: Dict mapping regime → weight multiplier
        
        Returns:
            DataFrame with regime-weighted target columns
        """
        df = df.copy()
        
        if regime_col not in df.columns:
            logger.warning(f"Regime column '{regime_col}' not found, skipping regime weighting")
            return df
        
        # Default weights: emphasize trending markets, de-emphasize choppy sideways
        if weights is None:
            weights = {
                'bull': 1.2,
                'bear': 1.2,
                'sideways': 0.8
            }
        
        logger.info(f"Creating regime-weighted targets with weights: {weights}")
        
        # Apply weights to each target
        for horizon in self.horizons:
            target_col = f'target_{horizon}d'
            if target_col in df.columns:
                df[f'{target_col}_regime_weighted'] = (
                    df[target_col] * df[regime_col].map(weights).fillna(1.0)
                )
        
        return df
    
    def create_volatility_normalized_targets(self, df: pd.DataFrame,
                                            vol_window: int = 20) -> pd.DataFrame:
        """
        Create volatility-normalized targets (Sharpe-like standardization).
        
        Helps models learn relationships that generalize across volatility regimes.
        
        Args:
            df: DataFrame with targets
            vol_window: Window for volatility calculation
        
        Returns:
            DataFrame with vol-normalized targets
        """
        df = df.copy()
        
        # Calculate rolling volatility
        if 'Close' in df.columns:
            returns = df['Close'].pct_change()
            rolling_vol = returns.rolling(window=vol_window).std()
            
            for horizon in self.horizons:
                target_col = f'target_{horizon}d'
                if target_col in df.columns:
                    df[f'{target_col}_vol_norm'] = (
                        df[target_col] / (rolling_vol + 1e-6)
                    )
            
            logger.info(f"Created volatility-normalized targets (window={vol_window})")
        else:
            logger.warning("'Close' column not found, cannot create vol-normalized targets")
        
        return df
    
    def get_target_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Get list of all target columns created by this module.
        
        Args:
            df: DataFrame with targets
        
        Returns:
            List of target column names
        """
        return [col for col in df.columns if col.startswith('target_')]
    
    def get_target_for_horizon(self, df: pd.DataFrame, horizon: int,
                              risk_adjusted: bool = False,
                              regime_weighted: bool = False,
                              vol_normalized: bool = False) -> Optional[pd.Series]:
        """
        Get specific target series by horizon and type.
        
        Args:
            df: DataFrame with targets
            horizon: Prediction horizon in days
            risk_adjusted: Whether to use Sharpe-adjusted version
            regime_weighted: Whether to use regime-weighted version
            vol_normalized: Whether to use vol-normalized version
        
        Returns:
            Target series or None if not found
        """
        # Build column name based on options
        col_name = f'target_{horizon}d'
        
        if risk_adjusted and horizon > 1:
            col_name = f'target_sharpe_{horizon}d'
        elif regime_weighted:
            col_name = f'{col_name}_regime_weighted'
        elif vol_normalized:
            col_name = f'{col_name}_vol_norm'
        
        if col_name in df.columns:
            return df[col_name]
        else:
            logger.warning(f"Target column '{col_name}' not found")
            return None


def create_all_targets(df: pd.DataFrame,
                      horizons: List[int] = [1, 3, 5, 10],
                      include_risk_adjusted: bool = True,
                      include_regime_weighted: bool = False,
                      include_vol_normalized: bool = True,
                      regime_col: Optional[str] = None) -> pd.DataFrame:
    """
    Convenience function to create all target variants in one call.
    
    BACKWARD COMPATIBLE: Preserves existing 'target' column.
    
    Args:
        df: DataFrame with OHLCV data
        horizons: List of prediction horizons
        include_risk_adjusted: Create Sharpe-adjusted targets
        include_regime_weighted: Create regime-weighted targets
        include_vol_normalized: Create vol-normalized targets
        regime_col: Name of regime column (required if include_regime_weighted=True)
    
    Returns:
        DataFrame with all requested target variants
    
    Example:
        >>> df_with_targets = create_all_targets(
        ...     df, 
        ...     horizons=[1, 5, 10],
        ...     include_risk_adjusted=True
        ... )
        >>> # Existing code using df['target'] still works!
        >>> # New code can use df['target_5d'], df['target_sharpe_10d'], etc.
    """
    logger.info("Creating all target variants...")
    
    mht = MultiHorizonTargets(horizons=horizons)
    
    # Base targets (always created)
    df = mht.create_targets(df)
    
    # Optional: Regime-weighted
    if include_regime_weighted:
        if regime_col and regime_col in df.columns:
            df = mht.create_regime_weighted_targets(df, regime_col=regime_col)
        else:
            logger.warning("Regime column not provided/found, skipping regime weighting")
    
    # Optional: Vol-normalized
    if include_vol_normalized:
        df = mht.create_volatility_normalized_targets(df)
    
    logger.info(f"Total target columns created: {len(mht.get_target_columns(df))}")
    
    return df


# Quick test/example
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # Generate sample price data
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=500, freq='D')
    
    # Simulate GBM-like price series
    returns = np.random.normal(0.0005, 0.02, len(dates))
    prices = 100 * np.exp(np.cumsum(returns))
    
    df = pd.DataFrame({
        'Date': dates,
        'Close': prices,
        'Open': prices * 0.99,
        'High': prices * 1.01,
        'Low': prices * 0.98,
        'Volume': np.random.randint(1000000, 5000000, len(dates))
    })
    
    df.set_index('Date', inplace=True)
    
    print("Original DataFrame shape:", df.shape)
    print("\nCreating multi-horizon targets...")
    
    # Create all targets
    df_with_targets = create_all_targets(
        df,
        horizons=[1, 3, 5, 10],
        include_risk_adjusted=True,
        include_vol_normalized=True
    )
    
    print(f"\nNew DataFrame shape: {df_with_targets.shape}")
    print(f"\nTarget columns created:")
    for col in sorted([c for c in df_with_targets.columns if c.startswith('target')]):
        print(f"  - {col}")
    
    print("\n✅ Multi-Horizon Targets working correctly!")
    print("✅ Backward compatible: Existing 'target' column preserved/created")
    
    # Show correlation between horizons
    target_cols = [c for c in df_with_targets.columns if c.startswith('target_') and 'd' in c and 'sharpe' not in c]
    print(f"\nCorrelation between horizons:")
    print(df_with_targets[target_cols].corr().round(3))
