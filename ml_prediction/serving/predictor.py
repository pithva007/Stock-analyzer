"""
Model Serving and Prediction Service
Loads versioned checkpoints, builds real causal inference sequences, fetches real news,
reports honest checkpoint-backed out-of-sample confidence, and never fabricates predictions.
"""

from datetime import datetime, timedelta, timezone
import json
import logging
import math
from pathlib import Path
import sys
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ml_prediction.config import config
from ml_prediction.data.collector import DataCollector
from ml_prediction.data.features import FeatureEngineer, create_inference_sequence


def _normalize_ticker(ticker: str) -> str:
    sym = str(ticker or "").strip().upper()
    if not sym:
        return ""
    if sym.startswith("^") or sym.endswith(".NS") or sym.endswith(".BO"):
        return sym
    return f"{sym}.NS"


class ModelPredictor:
    """Unified serving layer for validated XGBoost and LSTM checkpoints."""

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        news_fetcher: Optional[Callable[[str], Dict]] = None,
    ):
        self.model_dir = Path(model_dir) if model_dir is not None else config.model.checkpoint_dir
        self.news_fetcher = news_fetcher
        self.models: Dict[str, object] = {}
        self.manifest: Dict = {}
        self.feature_engineer = FeatureEngineer()
        self.cache: Dict[str, tuple] = {}
        self.cache_ttl = config.serving.cache_ttl_seconds
        self.max_cache_size = config.serving.max_cache_size
        logger.info("ModelPredictor initialized")

    def load_models(self, model_dir: Optional[Path] = None) -> int:
        """Load and validate all available checkpoints from disk."""
        target_dir = Path(model_dir) if model_dir is not None else self.model_dir
        self.model_dir = target_dir
        self.models = {}
        self.manifest = {}

        if not target_dir.exists():
            logger.info(f"Checkpoint directory does not exist: {target_dir}")
            return 0

        manifest_path = target_dir / "manifest.json"
        if manifest_path.exists():
            try:
                self.manifest = json.loads(manifest_path.read_text())
            except Exception as exc:
                logger.warning(f"Could not read manifest.json: {exc}")

        for mode in ["price_only", "price_vader", "price_finbert"]:
            xgb_path = target_dir / f"xgboost_{mode}.pkl"
            if xgb_path.exists():
                try:
                    from ml_prediction.models.baseline import XGBoostBaseline
                    model = XGBoostBaseline(feature_mode=mode)
                    model.load(xgb_path)
                    self.models[f"xgboost_{mode}"] = model
                    logger.info(f"Loaded XGBoost model: xgboost_{mode}")
                except Exception as e:
                    logger.warning(f"Could not load XGBoost {mode} from {xgb_path}: {e}")

        lstm_path = target_dir / "lstm_fusion.pt"
        if lstm_path.exists():
            try:
                from ml_prediction.models.lstm_fusion import LSTMPredictor
                model = LSTMPredictor()
                model.load(lstm_path)
                self.models['lstm'] = model
                logger.info("Loaded LSTM fusion model")
            except Exception as e:
                logger.warning(f"Could not load LSTM from {lstm_path}: {e}")

        logger.info(f"Loaded {len(self.models)} validated model(s) from {target_dir}")
        return len(self.models)

    def reload_models(self, model_dir: Optional[Path] = None) -> int:
        self.cache.clear()
        return self.load_models(model_dir)

    def _fetch_real_news(self, ticker: str) -> Dict:
        """Fetch real recent news and attach VADER scores (never hardcoded dummy data)."""
        try:
            if self.news_fetcher is not None:
                news_result = self.news_fetcher(ticker)
            else:
                from analytics.sentiment_analyzer import SentimentAnalyzer, fetch_yahoo_news
                news_result = fetch_yahoo_news(ticker, days=config.data.news_lookback_days)
                if news_result.get("status") == "ok" and news_result.get("news"):
                    analyzed = SentimentAnalyzer(news_result["news"]).analyze_news_sentiment()
                    news_result = {**news_result, "news": analyzed}
            return news_result if isinstance(news_result, dict) else {"status": "unavailable", "news": []}
        except Exception as exc:
            logger.warning(f"Real news fetch failed for ML inference ({ticker}): {exc}")
            return {"status": "unavailable", "news": [], "error": str(exc)}

    def _store_cache(self, key: str, result: Dict) -> None:
        if len(self.cache) >= self.max_cache_size:
            oldest_key = min(self.cache, key=lambda k: self.cache[k][0])
            del self.cache[oldest_key]
        self.cache[key] = (datetime.now(timezone.utc), result)

    def predict_single(
        self,
        ticker: str,
        model_name: Optional[str] = None,
        use_cache: bool = True,
    ) -> Dict:
        """Generate predictions from loaded checkpoints without fabricating outputs."""
        norm_ticker = _normalize_ticker(ticker)
        if not norm_ticker:
            return {'status': 'invalid_ticker', 'ticker': ticker, 'error': 'Ticker is required', 'predictions': {}}

        if not self.models:
            return {
                'status': 'no_models_loaded',
                'ticker': norm_ticker,
                'error': 'No trained ML model checkpoints are loaded. Train checkpoints via ml_prediction/training/train_example.py.',
                'predictions': {},
            }

        if model_name and model_name not in self.models:
            return {
                'status': 'model_not_found',
                'ticker': norm_ticker,
                'error': f"Model '{model_name}' is not loaded. Available: {list(self.models.keys())}",
                'predictions': {},
            }

        cache_bucket = int(datetime.now(timezone.utc).timestamp() // max(1, self.cache_ttl))
        cache_key = f"{norm_ticker}_{model_name or 'ensemble'}_{cache_bucket}"
        if use_cache and cache_key in self.cache:
            cached_time, cached_result = self.cache[cache_key]
            if (datetime.now(timezone.utc) - cached_time).total_seconds() < self.cache_ttl:
                logger.info(f"Cache hit for {norm_ticker}")
                return cached_result

        try:
            result = self._generate_prediction(norm_ticker, model_name)
            if use_cache and result.get('status') == 'ok':
                self._store_cache(cache_key, result)
            return result
        except Exception as e:
            logger.error(f"Error generating prediction for {norm_ticker}: {e}", exc_info=True)
            return {
                'status': 'error',
                'ticker': norm_ticker,
                'error': str(e),
                'predictions': {},
            }

    def _model_confidence_from_metadata(self, model) -> tuple:
        """
        Return real held-out out-of-sample directional accuracy as confidence (0.0-1.0),
        or (None, 'unavailable') if the checkpoint does not contain test evaluation metrics.
        """
        meta = getattr(model, 'metadata', {}) or {}
        metrics = meta.get('metrics', {}) or {}
        acc = metrics.get('eval_directional_accuracy')
        if isinstance(acc, (int, float)) and math.isfinite(acc):
            return round(float(acc), 4), 'out_of_sample_directional_accuracy'
        return None, 'unavailable'

    def _generate_prediction(self, ticker: str, model_name: Optional[str]) -> Dict:
        # Lookback must cover SMA_200 + max sequence length + buffer for market holidays
        max_seq = max(
            [getattr(m, 'sequence_length', config.model.sequence_length) for m in self.models.values()]
            or [config.model.sequence_length]
        )
        lookback_days = max(550, max_seq * 9)
        end_date = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=lookback_days)).strftime('%Y-%m-%d')

        # Only fetch news when at least one selected model actually uses sentiment features
        selected_names = [model_name] if model_name else list(self.models.keys())
        needs_news = any('vader' in n or 'finbert' in n for n in selected_names)
        if not needs_news:
            for n in selected_names:
                f_names = getattr(self.models[n], 'feature_names', None) or []
                if any('sentiment' in c.lower() or 'news' in c.lower() for c in f_names):
                    needs_news = True
                    break

        news_status = 'not_required'
        news_items = None
        if needs_news:
            news_res = self._fetch_real_news(ticker)
            news_status = news_res.get('status', 'unavailable')
            news_items = news_res.get('news') if news_status == 'ok' else None

        collector = DataCollector(ticker, start_date=start_date, end_date=end_date)
        data_df = collector.collect_full_dataset(news_data=news_items, save=False, include_target=False)

        if data_df.empty:
            return {
                'status': 'no_data',
                'ticker': ticker,
                'news_status': news_status,
                'error': f'No real historical market data available for {ticker}',
                'predictions': {},
            }

        current_price = float(data_df['Close'].iloc[-1])
        predictions: Dict[str, Dict] = {}
        model_errors: Dict[str, str] = {}

        for name in selected_names:
            model = self.models[name]
            try:
                predictions[name] = self._predict_with_model(model, data_df, name, ticker, current_price)
            except Exception as exc:
                logger.warning(f"Prediction failed for model '{name}' on {ticker}: {exc}")
                model_errors[name] = str(exc)

        if not predictions:
            return {
                'status': 'prediction_failed',
                'ticker': ticker,
                'news_status': news_status,
                'error': f"All models failed to predict {ticker}: {model_errors}",
                'predictions': {},
            }

        if len(predictions) > 1:
            predictions['ensemble'] = self._compute_ensemble(predictions, current_price)

        return {
            'status': 'ok',
            'ticker': ticker,
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'current_price': round(current_price, 4),
            'news_status': news_status,
            'predictions': predictions,
            'model_errors': model_errors if model_errors else None,
            'data_points': int(len(data_df)),
        }

    def predict_from_price_df(
        self,
        ticker: str,
        price_df: pd.DataFrame,
        model_name: Optional[str] = None,
        news_data: Optional[list] = None,
        news_status: str = 'not_required',
    ) -> Dict:
        """
        Run loaded checkpoints on an already-fetched OHLCV DataFrame (avoids duplicate
        yfinance calls when invoked from main.py's /analyze pipeline).
        """
        norm_ticker = _normalize_ticker(ticker)
        if not self.models:
            return {
                'status': 'no_models_loaded',
                'ticker': norm_ticker,
                'predictions': {},
            }
        if model_name and model_name not in self.models:
            return {
                'status': 'model_not_found',
                'ticker': norm_ticker,
                'error': f"Model '{model_name}' is not loaded",
                'predictions': {},
            }
        if price_df is None or price_df.empty:
            return {
                'status': 'no_data',
                'ticker': norm_ticker,
                'error': 'Empty price DataFrame',
                'predictions': {},
            }

        df_in = price_df.reset_index().copy()
        if 'index' in df_in.columns and 'Date' not in df_in.columns:
            df_in = df_in.rename(columns={'index': 'Date'})
        if 'Datetime' in df_in.columns and 'Date' not in df_in.columns:
            df_in = df_in.rename(columns={'Datetime': 'Date'})

        required = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        if not set(required).issubset(df_in.columns):
            return {
                'status': 'invalid_data',
                'ticker': norm_ticker,
                'error': 'Missing OHLCV columns for ML module inference',
                'predictions': {},
            }

        collector = DataCollector(norm_ticker)
        enriched = collector.add_sentiment_features(df_in[required], news_data=news_data)
        data_df = self.feature_engineer.create_features(enriched)

        selected_names = [model_name] if model_name else list(self.models.keys())
        current_price = float(data_df['Close'].iloc[-1])
        predictions: Dict[str, Dict] = {}
        model_errors: Dict[str, str] = {}

        for name in selected_names:
            try:
                predictions[name] = self._predict_with_model(
                    self.models[name], data_df, name, norm_ticker, current_price
                )
            except Exception as exc:
                model_errors[name] = str(exc)

        if not predictions:
            return {
                'status': 'prediction_failed',
                'ticker': norm_ticker,
                'news_status': news_status,
                'error': f"All models failed: {model_errors}",
                'predictions': {},
            }

        if len(predictions) > 1:
            predictions['ensemble'] = self._compute_ensemble(predictions, current_price)

        return {
            'status': 'ok',
            'ticker': norm_ticker,
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'current_price': round(current_price, 4),
            'news_status': news_status,
            'predictions': predictions,
            'model_errors': model_errors if model_errors else None,
            'data_points': int(len(data_df)),
        }

    def _predict_with_model(
        self,
        model,
        data: pd.DataFrame,
        model_name: str,
        requested_ticker: str,
        current_price: float,
    ) -> Dict:
        meta = getattr(model, 'metadata', {}) or {}
        trained_ticker = meta.get('ticker')
        model_version = meta.get('model_version')
        horizon = meta.get('prediction_horizon', config.model.prediction_horizon)
        confidence, confidence_source = self._model_confidence_from_metadata(model)
        is_cross_ticker = bool(trained_ticker and _normalize_ticker(trained_ticker) != requested_ticker)

        if 'xgboost' in model_name:
            X = data.tail(1)
            pred_ret = float(model.predict(X)[0])
            model_type = 'xgboost'
        elif 'lstm' in model_name:
            seq_len = int(getattr(model, 'sequence_length', config.model.sequence_length))
            feature_cols = getattr(model, 'feature_names', None) or self.feature_engineer.get_feature_names(data)
            X_seq, _last_date = create_inference_sequence(
                data,
                sequence_length=seq_len,
                feature_cols=feature_cols,
            )
            if len(X_seq) == 0:
                raise ValueError(f"Insufficient valid feature rows for LSTM sequence length {seq_len}")
            pred_ret = float(model.predict(X_seq)[0])
            model_type = 'lstm'
        else:
            raise ValueError(f"Unknown model type: {model_name}")

        if not math.isfinite(pred_ret):
            raise ValueError(f"Model '{model_name}' produced non-finite prediction")

        return {
            'predicted_return': round(pred_ret, 6),
            'predicted_price': round(max(0.0, current_price * (1.0 + pred_ret)), 2),
            'horizon_days': int(horizon),
            'confidence': confidence,
            'confidence_source': confidence_source,
            'model_type': model_type,
            'model_version': model_version,
            'trained_ticker': trained_ticker,
            'is_cross_ticker': is_cross_ticker,
            'test_samples': (meta.get('metrics') or {}).get('eval_samples'),
        }

    def _compute_ensemble(self, predictions: Dict, current_price: float) -> Dict:
        weights_cfg = config.serving.ensemble_weights
        weighted_ret = 0.0
        total_weight = 0.0
        weighted_conf = 0.0
        conf_weight = 0.0
        models_used = []

        for model_name, pred in predictions.items():
            if model_name == 'ensemble' or 'error' in pred:
                continue
            family = model_name.split('_')[0]
            w = float(weights_cfg.get(family, 1.0))
            weighted_ret += w * pred['predicted_return']
            total_weight += w
            models_used.append(model_name)

            conf = pred.get('confidence')
            if isinstance(conf, (int, float)) and math.isfinite(conf):
                weighted_conf += w * conf
                conf_weight += w

        ensemble_return = weighted_ret / total_weight if total_weight > 0 else 0.0
        ensemble_conf = round(weighted_conf / conf_weight, 4) if conf_weight > 0 else None

        return {
            'predicted_return': round(float(ensemble_return), 6),
            'predicted_price': round(max(0.0, current_price * (1.0 + ensemble_return)), 2),
            'confidence': ensemble_conf,
            'confidence_source': 'weighted_out_of_sample_directional_accuracy' if ensemble_conf is not None else 'unavailable',
            'model_type': 'ensemble',
            'num_models': len(models_used),
            'models_used': models_used,
        }

    def get_model_info(self) -> Dict:
        """Return inventory, versions, trained ticker, and real out-of-sample metrics."""
        details = {}
        for name, model in self.models.items():
            meta = getattr(model, 'metadata', {}) or {}
            details[name] = {
                'model_type': meta.get('model_type', name.split('_')[0]),
                'model_version': meta.get('model_version'),
                'schema_version': meta.get('schema_version'),
                'ticker': meta.get('ticker'),
                'trained_at': meta.get('trained_at'),
                'feature_count': len(getattr(model, 'feature_names', None) or []) or getattr(model, 'input_dim', None),
                'sequence_length': getattr(model, 'sequence_length', None),
                'prediction_horizon': meta.get('prediction_horizon'),
                'test_metrics': meta.get('metrics', {}),
                'news_status': meta.get('news_status'),
            }

        return {
            'num_models_loaded': len(self.models),
            'models': list(self.models.keys()),
            'model_details': details,
            'checkpoint_dir': str(self.model_dir),
            'cache_size': len(self.cache),
            'cache_ttl_seconds': self.cache_ttl,
            'ensemble_weights': dict(config.serving.ensemble_weights),
        }


_predictor: Optional[ModelPredictor] = None


def get_predictor() -> ModelPredictor:
    """Get or create global predictor instance."""
    global _predictor
    if _predictor is None:
        _predictor = ModelPredictor()
        try:
            _predictor.load_models()
        except Exception as e:
            logger.warning(f"Could not load models on initialization: {e}")
    return _predictor
