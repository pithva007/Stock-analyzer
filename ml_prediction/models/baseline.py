"""
XGBoost Baseline Model (XGBoost 2.x compatible)
Supports stationary feature modes, versioned atomic checkpoints, and honest metrics.
"""

from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import pickle
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)

try:
    import xgboost as xgb
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
    XGBOOST_VERSION = getattr(xgb, "__version__", "unknown")
except ImportError:
    XGBOOST_AVAILABLE = False
    XGBOOST_VERSION = None
    logger.warning("XGBoost not available. Install with: pip install xgboost")

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ml_prediction.config import config
from ml_prediction.data.features import NON_FEATURE_COLS


class XGBoostBaseline:
    """
    XGBoost 2.x regressor for forward stock return prediction.

    Feature modes:
    - 'price_only': stationary technicals, returns, volatility, lags
    - 'price_vader': stationary technicals + VADER sentiment features
    - 'price_finbert': stationary technicals + VADER + FinBERT embeddings
    """

    SCHEMA_VERSION = 2

    def __init__(self, feature_mode: str = "price_only", **xgb_params):
        self.feature_mode = feature_mode
        self.params = {**config.model.xgb_params, **xgb_params}
        self.model = None
        self.feature_names: Optional[List[str]] = None
        self.metadata: Dict = {}

        if not XGBOOST_AVAILABLE:
            logger.error("XGBoost not installed, model will not work")

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        eval_set: Optional[List[Tuple[pd.DataFrame, pd.Series]]] = None,
        early_stopping_rounds: Optional[int] = 15,
        metadata: Optional[Dict] = None,
    ) -> Dict:
        """
        Train XGBoost using the XGBoost 2.x API (`early_stopping_rounds` on constructor).
        """
        if not XGBOOST_AVAILABLE:
            raise RuntimeError("Cannot train: XGBoost is not installed")

        X_filtered = self._filter_features(X)
        y_arr = pd.Series(y, index=X.index).astype(float)
        valid_mask = (~X_filtered.isna().any(axis=1)) & y_arr.notna() & np.isfinite(y_arr)
        X_filtered = X_filtered.loc[valid_mask]
        y_clean = y_arr.loc[valid_mask]

        if len(X_filtered) < 20:
            raise ValueError(f"Insufficient valid training samples for XGBoost: {len(X_filtered)}")

        self.feature_names = list(X_filtered.columns)

        # Build XGBoost 2.x constructor params cleanly
        ctor_params = {k: v for k, v in self.params.items() if k != "early_stopping_rounds"}
        if sys.platform == "darwin":
            # Avoid macOS dual-libomp deadlock when PyTorch is used in the same process
            ctor_params.setdefault("n_jobs", 1)
        eval_set_filtered = None

        if eval_set:
            eval_set_filtered = []
            for X_val, y_val in eval_set:
                Xv = self._filter_features(X_val).reindex(columns=self.feature_names)
                yv = pd.Series(y_val, index=X_val.index).astype(float)
                vm = (~Xv.isna().any(axis=1)) & yv.notna() & np.isfinite(yv)
                if vm.sum() > 0:
                    eval_set_filtered.append((Xv.loc[vm], yv.loc[vm]))
            if eval_set_filtered and early_stopping_rounds and early_stopping_rounds > 0:
                ctor_params["early_stopping_rounds"] = int(early_stopping_rounds)
            elif not eval_set_filtered:
                eval_set_filtered = None

        logger.info(
            f"Training XGBoost ({self.feature_mode}): {len(self.feature_names)} features, "
            f"{len(X_filtered)} train samples"
        )

        self.model = XGBRegressor(**ctor_params)
        fit_kwargs = {"verbose": False}
        if eval_set_filtered:
            fit_kwargs["eval_set"] = eval_set_filtered
        self.model.fit(X_filtered, y_clean, **fit_kwargs)

        y_pred_train = self.model.predict(X_filtered)
        metrics = self._calculate_metrics(y_clean, y_pred_train, prefix="train")

        if eval_set_filtered:
            X_val_f, y_val_f = eval_set_filtered[0]
            y_pred_val = self.model.predict(X_val_f)
            metrics.update(self._calculate_metrics(y_val_f, y_pred_val, prefix="val"))

        best_iter = getattr(self.model, "best_iteration", None)
        self.metadata = {
            "schema_version": self.SCHEMA_VERSION,
            "model_version": config.model.model_version,
            "model_type": "xgboost",
            "feature_mode": self.feature_mode,
            "feature_names": list(self.feature_names),
            "prediction_horizon": config.model.prediction_horizon,
            "random_seed": ctor_params.get("random_state"),
            "xgb_version": XGBOOST_VERSION,
            "best_iteration": int(best_iter) if best_iter is not None else None,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "metrics": dict(metrics),
        }
        if metadata:
            self.metadata.update(metadata)

        val_rmse = metrics.get("val_rmse")
        val_rmse_str = f"{val_rmse:.6f}" if val_rmse is not None else "N/A"
        logger.info(f"XGBoost training complete. Val RMSE: {val_rmse_str}")

        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict forward returns from a feature DataFrame."""
        if self.model is None or not self.feature_names:
            raise RuntimeError("XGBoost model is not trained or loaded")

        X_filtered = self._filter_features(X)
        missing_features = set(self.feature_names) - set(X_filtered.columns)
        if missing_features:
            raise ValueError(f"Missing required features for XGBoost prediction: {sorted(missing_features)}")

        X_filtered = X_filtered[self.feature_names]
        if X_filtered.isna().any(axis=None):
            raise ValueError("Input features contain NaN/Inf values; cannot run XGBoost prediction")

        return np.asarray(self.model.predict(X_filtered), dtype=float).reshape(-1)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Evaluate on a held-out dataset and return honest metrics."""
        if self.model is None or not self.feature_names:
            raise RuntimeError("XGBoost model is not trained or loaded")

        X_filtered = self._filter_features(X)
        missing_features = set(self.feature_names) - set(X_filtered.columns)
        if missing_features:
            raise ValueError(f"Missing required features for evaluation: {sorted(missing_features)}")
        X_filtered = X_filtered[self.feature_names]

        y_arr = pd.Series(y, index=X.index).astype(float)
        valid_mask = (~X_filtered.isna().any(axis=1)) & y_arr.notna() & np.isfinite(y_arr)
        if valid_mask.sum() == 0:
            return {}

        y_pred = np.asarray(self.model.predict(X_filtered.loc[valid_mask]), dtype=float).reshape(-1)
        return self._calculate_metrics(y_arr.loc[valid_mask], y_pred, prefix="eval")

    def _filter_features(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        raw_non_stationary = {'MACD', 'MACD_signal', 'MACD_hist', 'ATR'}
        exclude_cols = set(NON_FEATURE_COLS) | raw_non_stationary

        if self.feature_mode == "price_only":
            cols_to_drop = [
                col for col in X.columns
                if col in exclude_cols
                or 'sentiment' in col.lower()
                or 'finbert' in col.lower()
                or 'news' in col.lower()
            ]
        elif self.feature_mode == "price_vader":
            cols_to_drop = [
                col for col in X.columns
                if col in exclude_cols or 'finbert' in col.lower()
            ]
        elif self.feature_mode == "price_finbert":
            cols_to_drop = [col for col in X.columns if col in exclude_cols]
        else:
            logger.warning(f"Unknown feature_mode: {self.feature_mode}; using price_only filtering")
            cols_to_drop = [
                col for col in X.columns
                if col in exclude_cols
                or 'sentiment' in col.lower()
                or 'finbert' in col.lower()
                or 'news' in col.lower()
            ]

        cols_to_drop = [col for col in cols_to_drop if col in X.columns]
        X_filtered = X.drop(columns=cols_to_drop).select_dtypes(include=[np.number])
        X_filtered = X_filtered.replace([np.inf, -np.inf], np.nan)
        return X_filtered

    @staticmethod
    def _calculate_metrics(y_true, y_pred: np.ndarray, prefix: str = "") -> Dict:
        y_t = np.asarray(y_true, dtype=float).reshape(-1)
        y_p = np.asarray(y_pred, dtype=float).reshape(-1)
        mask = np.isfinite(y_t) & np.isfinite(y_p)
        y_t = y_t[mask]
        y_p = y_p[mask]
        if len(y_t) == 0:
            return {}

        rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
        mae = float(mean_absolute_error(y_t, y_p))
        r2 = float(r2_score(y_t, y_p)) if len(y_t) > 1 and np.std(y_t) > 0 else 0.0
        direction_accuracy = float((np.sign(y_t) == np.sign(y_p)).mean())
        baseline_up_rate = float((y_t > 0).mean())

        return {
            f"{prefix}_rmse": round(rmse, 6) if math.isfinite(rmse) else None,
            f"{prefix}_mae": round(mae, 6) if math.isfinite(mae) else None,
            f"{prefix}_r2": round(r2, 4) if math.isfinite(r2) else None,
            f"{prefix}_directional_accuracy": round(direction_accuracy, 4),
            f"{prefix}_baseline_up_rate": round(baseline_up_rate, 4),
            f"{prefix}_samples": int(len(y_t)),
        }

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        if self.model is None or not self.feature_names:
            raise RuntimeError("Model not trained or loaded")
        df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_,
        })
        return df.sort_values('importance', ascending=False).head(top_n)

    def save(self, filepath: Optional[Path] = None) -> Path:
        """Atomically save model and versioned metadata to disk."""
        if self.model is None or not self.feature_names:
            raise RuntimeError("No trained XGBoost model to save")

        if filepath is None:
            filepath = config.model.checkpoint_dir / f"xgboost_{self.feature_mode}.pkl"
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = filepath.with_suffix(filepath.suffix + ".tmp")

        payload = {
            'schema_version': self.SCHEMA_VERSION,
            'model_version': self.metadata.get('model_version', config.model.model_version),
            'model': self.model,
            'feature_names': list(self.feature_names),
            'feature_mode': self.feature_mode,
            'params': dict(self.params),
            'metadata': dict(self.metadata),
        }
        with open(tmp_path, 'wb') as f:
            pickle.dump(payload, f)
        tmp_path.replace(filepath)
        logger.info(f"XGBoost model saved atomically to {filepath}")
        return filepath

    def load(self, filepath: Path) -> None:
        """Load and validate an XGBoost checkpoint from disk."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Checkpoint not found: {filepath}")

        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        if not isinstance(data, dict):
            raise ValueError(f"Invalid XGBoost checkpoint format: {filepath}")
        for required_key in ('model', 'feature_names'):
            if required_key not in data or data[required_key] is None:
                raise ValueError(f"XGBoost checkpoint missing required key '{required_key}': {filepath}")
        if not isinstance(data['feature_names'], list) or not data['feature_names']:
            raise ValueError(f"Invalid feature_names in XGBoost checkpoint: {filepath}")

        self.model = data['model']
        self.feature_names = list(data['feature_names'])
        self.feature_mode = data.get('feature_mode', self.feature_mode)
        self.params = data.get('params', {})
        self.metadata = data.get('metadata', {})
        if not self.metadata:
            self.metadata = {
                'schema_version': data.get('schema_version', 1),
                'model_version': data.get('model_version', 'legacy'),
                'feature_mode': self.feature_mode,
                'feature_names': list(self.feature_names),
            }
        logger.info(f"XGBoost model loaded from {filepath} (version={self.metadata.get('model_version')})")


def compare_feature_modes(
    train_data: Tuple[pd.DataFrame, pd.Series],
    val_data: Tuple[pd.DataFrame, pd.Series],
    test_data: Tuple[pd.DataFrame, pd.Series],
    modes: Optional[List[str]] = None,
    save_dir: Optional[Path] = None,
    ticker: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, XGBoostBaseline]]:
    """Train and evaluate XGBoost across requested feature modes."""
    X_train, y_train = train_data
    X_val, y_val = val_data
    X_test, y_test = test_data

    selected_modes = modes or ["price_only", "price_vader"]
    results = []
    trained_models: Dict[str, XGBoostBaseline] = {}

    for mode in selected_modes:
        model = XGBoostBaseline(feature_mode=mode)
        try:
            train_metrics = model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=15,
                metadata={"ticker": ticker} if ticker else None,
            )
            test_metrics = model.evaluate(X_test, y_test)
            model.metadata.setdefault("metrics", {}).update(test_metrics)
            if save_dir is not None:
                model.save(Path(save_dir) / f"xgboost_{mode}.pkl")
            trained_models[mode] = model

            results.append({
                'feature_mode': mode,
                **test_metrics,
                'val_rmse': train_metrics.get('val_rmse'),
                'val_directional_accuracy': train_metrics.get('val_directional_accuracy'),
            })
        except Exception as e:
            logger.error(f"Error training XGBoost mode '{mode}': {e}", exc_info=True)
            continue

    return pd.DataFrame(results), trained_models
