"""
Reproducible Training Script for ML Prediction Models (XGBoost 2.x & PyTorch 2.x LSTM)
Uses purged chronological train/val/test splits, saves versioned checkpoints atomically,
and writes checkpoints/manifest.json with honest out-of-sample evaluation metrics.
"""

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
from typing import Dict, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# Ensure repository root is importable when script is executed directly
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)

from ml_prediction.config import config
from ml_prediction.data.collector import DataCollector, get_purged_train_val_test_split
from ml_prediction.data.features import FeatureEngineer, create_ml_dataset
from ml_prediction.models.baseline import XGBoostBaseline
from ml_prediction.models.lstm_fusion import LSTMPredictor


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def _fetch_real_news_for_training(ticker: str) -> Dict:
    try:
        from analytics.sentiment_analyzer import SentimentAnalyzer, fetch_yahoo_news
        news_res = fetch_yahoo_news(ticker, days=365)
        if news_res.get("status") == "ok" and news_res.get("news"):
            analyzed = SentimentAnalyzer(news_res["news"]).analyze_news_sentiment()
            return {**news_res, "news": analyzed}
        return news_res
    except Exception as exc:
        logger.warning(f"Could not fetch news for training ({ticker}): {exc}")
        return {"status": "unavailable", "news": [], "error": str(exc)}


def _update_manifest(save_dir: Path, entry_name: str, entry_data: Dict) -> None:
    manifest_path = save_dir / "manifest.json"
    manifest = {"updated_at": None, "models": {}}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            pass
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest.setdefault("models", {})[entry_name] = entry_data
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(manifest_path)


def collect_dataset(
    ticker: str,
    start_date: Optional[str],
    end_date: Optional[str],
    with_news: bool,
    save_parquet: bool,
):
    news_status = "not_requested"
    news_items = None
    if with_news:
        news_res = _fetch_real_news_for_training(ticker)
        news_status = news_res.get("status", "unavailable")
        news_items = news_res.get("news") if news_status == "ok" else None

    collector = DataCollector(ticker, start_date=start_date, end_date=end_date)
    data_df = collector.collect_full_dataset(news_data=news_items, save=save_parquet, include_target=True)
    if data_df.empty:
        return data_df, news_status, 0.0

    coverage_pct = round(float((data_df["news_count"] > 0).mean() * 100.0), 2) if "news_count" in data_df.columns else 0.0
    return data_df, news_status, coverage_pct


def train_xgboost_models(
    ticker: str,
    data_df,
    save_dir: Path,
    modes: List[str],
    news_status: str,
    news_coverage_pct: float,
    seed: int,
) -> Dict[str, Dict]:
    purge_gap = config.model.prediction_horizon
    train_df, val_df, test_df = get_purged_train_val_test_split(data_df, purge_gap=purge_gap)

    def _xy(frame):
        y = frame['target'].dropna()
        X = frame.drop(columns=['target'], errors='ignore').loc[y.index]
        return X, y

    X_train, y_train = _xy(train_df)
    X_val, y_val = _xy(val_df)
    X_test, y_test = _xy(test_df)

    saved_results = {}
    for mode in modes:
        if mode == "price_vader" and news_coverage_pct == 0.0:
            logger.warning(
                f"Skipping XGBoost mode 'price_vader' for {ticker}: 0% real news coverage "
                f"(news_status={news_status}). Not training a fake sentiment model."
            )
            continue

        model = XGBoostBaseline(feature_mode=mode, random_state=seed)
        train_metrics = model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=15,
            metadata={
                "ticker": ticker,
                "news_status": news_status,
                "news_coverage_pct": news_coverage_pct,
                "purge_gap_days": purge_gap,
                "train_start": str(train_df["Date"].iloc[0]) if not train_df.empty else None,
                "test_end": str(test_df["Date"].iloc[-1]) if not test_df.empty else None,
            },
        )
        test_metrics = model.evaluate(X_test, y_test)
        model.metadata["metrics"].update(test_metrics)

        ckpt_path = save_dir / f"xgboost_{mode}.pkl"
        model.save(ckpt_path)

        entry = {
            "checkpoint": ckpt_path.name,
            "ticker": ticker,
            "model_version": model.metadata.get("model_version"),
            "feature_mode": mode,
            "feature_count": len(model.feature_names),
            "news_status": news_status,
            "news_coverage_pct": news_coverage_pct,
            "metrics": {**train_metrics, **test_metrics},
        }
        _update_manifest(save_dir, f"xgboost_{mode}", entry)
        saved_results[f"xgboost_{mode}"] = entry
        logger.info(
            f"Saved xgboost_{mode} -> {ckpt_path} | "
            f"test_rmse={test_metrics.get('eval_rmse')} | "
            f"test_dir_acc={test_metrics.get('eval_directional_accuracy')}"
        )

    return saved_results


def train_lstm_model(
    ticker: str,
    data_df,
    save_dir: Path,
    news_status: str,
    news_coverage_pct: float,
    seed: int,
    max_epochs: Optional[int] = None,
) -> Optional[Dict]:
    purge_gap = config.model.prediction_horizon
    train_df, val_df, test_df = get_purged_train_val_test_split(data_df, purge_gap=purge_gap)

    include_sentiment = news_coverage_pct > 0.0
    engineer = FeatureEngineer()
    feature_cols = engineer.get_feature_names(train_df, include_sentiment=include_sentiment)
    seq_len = config.model.sequence_length

    X_train, y_train, _ = create_ml_dataset(train_df, sequence_length=seq_len, feature_cols=feature_cols)
    X_val, y_val, _ = create_ml_dataset(val_df, sequence_length=seq_len, feature_cols=feature_cols)
    X_test, y_test, _ = create_ml_dataset(test_df, sequence_length=seq_len, feature_cols=feature_cols)

    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        logger.error(
            f"Insufficient sequences for LSTM (seq_len={seq_len}): "
            f"train={len(X_train)}, val={len(X_val)}, test={len(X_test)}"
        )
        return None

    extra_params = {}
    if max_epochs is not None:
        extra_params["max_epochs"] = int(max_epochs)

    lstm = LSTMPredictor(
        input_dim=X_train.shape[2],
        sequence_length=seq_len,
        feature_names=feature_cols,
        random_seed=seed,
        **extra_params,
    )
    lstm.fit(
        X_train,
        y_train,
        X_val,
        y_val,
        metadata={
            "ticker": ticker,
            "include_sentiment": include_sentiment,
            "news_status": news_status,
            "news_coverage_pct": news_coverage_pct,
            "purge_gap_days": purge_gap,
            "train_sequences": int(len(X_train)),
            "val_sequences": int(len(X_val)),
            "test_sequences": int(len(X_test)),
        },
    )
    test_metrics = lstm.evaluate(X_test, y_test)
    lstm.metadata["metrics"].update(test_metrics)

    ckpt_path = save_dir / "lstm_fusion.pt"
    lstm.save(ckpt_path)

    entry = {
        "checkpoint": ckpt_path.name,
        "ticker": ticker,
        "model_version": lstm.metadata.get("model_version"),
        "feature_count": len(feature_cols),
        "sequence_length": seq_len,
        "include_sentiment": include_sentiment,
        "news_status": news_status,
        "news_coverage_pct": news_coverage_pct,
        "epochs_trained": lstm.metadata.get("epochs_trained"),
        "best_epoch": lstm.metadata.get("best_epoch"),
        "metrics": test_metrics,
    }
    _update_manifest(save_dir, "lstm", entry)
    logger.info(
        f"Saved lstm -> {ckpt_path} | "
        f"test_rmse={test_metrics.get('eval_rmse')} | "
        f"test_dir_acc={test_metrics.get('eval_directional_accuracy')}"
    )
    return entry


def main():
    parser = argparse.ArgumentParser(description="Train ML prediction models reproducibly")
    parser.add_argument("--ticker", type=str, default="RELIANCE.NS", help="Stock ticker symbol")
    parser.add_argument("--model", type=str, choices=["xgboost", "lstm", "all"], default="all")
    parser.add_argument("--mode", type=str, choices=["price_only", "price_vader", "all"], default="price_only")
    parser.add_argument("--start-date", type=str, default=None, help="YYYY-MM-DD")
    parser.add_argument("--end-date", type=str, default=None, help="YYYY-MM-DD")
    parser.add_argument("--epochs", type=int, default=None, help="Override LSTM max_epochs")
    parser.add_argument("--seed", type=int, default=config.model.random_seed, help="Random seed")
    parser.add_argument("--save-dir", type=str, default=str(config.model.checkpoint_dir))
    parser.add_argument("--no-save-parquet", action="store_true")
    args = parser.parse_args()

    _set_seed(args.seed)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    ticker = args.ticker.strip().upper()
    if not ticker.startswith("^") and not ticker.endswith(".NS") and not ticker.endswith(".BO"):
        ticker += ".NS"

    # On macOS, xgboost and torch ship separate libomp.dylib runtimes; running each
    # model family in its own subprocess when --model all prevents OpenMP deadlocks/SIGSEGV.
    if args.model == "all" and sys.platform == "darwin":
        base_cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--ticker", ticker,
            "--mode", args.mode,
            "--seed", str(args.seed),
            "--save-dir", str(save_dir),
        ]
        if args.start_date:
            base_cmd += ["--start-date", args.start_date]
        if args.end_date:
            base_cmd += ["--end-date", args.end_date]
        if args.epochs is not None:
            base_cmd += ["--epochs", str(args.epochs)]
        if args.no_save_parquet:
            base_cmd += ["--no-save-parquet"]

        for sub_model in ("xgboost", "lstm"):
            env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            proc = subprocess.run(base_cmd + ["--model", sub_model], env=env)
            if proc.returncode != 0:
                logger.error(f"Subprocess training failed for --model {sub_model} (exit {proc.returncode})")
                sys.exit(proc.returncode)

        manifest_path = save_dir / "manifest.json"
        if manifest_path.exists():
            print(manifest_path.read_text())
        return

    modes = ["price_only", "price_vader"] if args.mode == "all" else [args.mode]
    with_news = "price_vader" in modes

    data_df, news_status, news_coverage_pct = collect_dataset(
        ticker=ticker,
        start_date=args.start_date,
        end_date=args.end_date,
        with_news=with_news,
        save_parquet=not args.no_save_parquet,
    )
    if data_df.empty:
        logger.error(f"No real price data collected for {ticker}. Aborting training.")
        sys.exit(1)

    summary = {}
    if args.model in ("xgboost", "all"):
        summary.update(
            train_xgboost_models(
                ticker=ticker,
                data_df=data_df,
                save_dir=save_dir,
                modes=modes,
                news_status=news_status,
                news_coverage_pct=news_coverage_pct,
                seed=args.seed,
            )
        )

    if args.model in ("lstm", "all"):
        lstm_entry = train_lstm_model(
            ticker=ticker,
            data_df=data_df,
            save_dir=save_dir,
            news_status=news_status,
            news_coverage_pct=news_coverage_pct,
            seed=args.seed,
            max_epochs=args.epochs,
        )
        if lstm_entry:
            summary["lstm"] = lstm_entry

    print(json.dumps(summary, indent=2))
    if not summary:
        sys.exit(1)


if __name__ == "__main__":
    main()
