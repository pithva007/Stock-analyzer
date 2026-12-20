"""
Batch 4 test suite: ml_prediction module (XGBoost 2.x, PyTorch 2.x LSTM,
train-only feature/target scaling, zero bfill/future leakage, inference sequence slicing,
single-sample tensor output, atomic checkpoint save/load with weights_only=True,
CLI training script, real news fetching, no placeholder confidences, graceful missing
checkpoints, model versioning, and FastAPI /api/ml/* + /analyze integration).
"""
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest
import xgboost  # Import before torch on macOS to prevent dual-libomp SIGSEGV
import torch
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

_TMP_DIR = tempfile.TemporaryDirectory(prefix="stock_analyzer_b4_")
_TMP_DB_PATH = os.path.join(_TMP_DIR.name, "test_b4.db")
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB_PATH}"

import database
import main
from auth import rate_limiter, security
from ml_prediction.config import config
from ml_prediction.data.collector import DataCollector, get_purged_train_val_test_split
from ml_prediction.data.features import FeatureEngineer, create_inference_sequence, create_ml_dataset
from ml_prediction.models.baseline import XGBoostBaseline
from ml_prediction.models.lstm_fusion import LSTMPredictor
from ml_prediction.nlp.finbert import FinBERTEmbedder
from ml_prediction.serving.predictor import ModelPredictor
from ml_prediction.training import train_example


def _make_price_df(n=450, start_price=1000.0, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    rets = rng.normal(0.0005, 0.014, n)
    closes = start_price * np.cumprod(1.0 + rets)
    opens = closes * (1.0 + rng.normal(0.0, 0.002, n))
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.001, 0.01, n))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.001, 0.01, n))
    volumes = rng.integers(500_000, 5_000_000, size=n).astype(float)
    return pd.DataFrame(
        {"Date": dates, "Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": volumes}
    )


def _make_full_feature_df(n=450, include_target=True):
    collector = DataCollector("RELIANCE.NS")
    price_df = _make_price_df(n=n)
    enriched = collector.add_sentiment_features(price_df, news_data=None)
    eng = FeatureEngineer()
    df = eng.create_features(enriched)
    if include_target:
        df = eng.create_target(df, horizon=1)
    return df


@pytest.fixture(autouse=True)
def reset_auth_db():
    test_engine = create_engine(
        f"sqlite:///{_TMP_DB_PATH}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    database.engine = test_engine
    database.SessionLocal = TestingSessionLocal
    security.SessionLocal = TestingSessionLocal
    import models as core_models  # noqa: F401
    database.Base.metadata.drop_all(bind=test_engine)
    database.Base.metadata.create_all(bind=test_engine)
    if hasattr(rate_limiter.limiter, "_storage"):
        try:
            rate_limiter.limiter._storage.reset()
        except Exception:
            pass
    yield
    test_engine.dispose()


def _auth_headers(client: TestClient):
    res = client.post(
        "/auth/register",
        json={"name": "ML Tester", "email": "ml@example.com", "password": "Password123"},
    )
    assert res.status_code == 201
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


# -----------------------------------------------------------------------------
# 1. Feature Engineering Leakage & Inference Sequence Slicing
# -----------------------------------------------------------------------------
def test_feature_engineering_has_no_bfill_or_future_leakage():
    df_a = _make_price_df(n=260)
    df_b = df_a.copy()
    # Wildly mutate the final 20 future days
    df_b.loc[df_b.index[-20:], ["Open", "High", "Low", "Close"]] *= 10.0

    eng = FeatureEngineer()
    feat_a = eng.create_features(df_a)
    feat_b = eng.create_features(df_b)

    cols = eng.get_feature_names(feat_a)
    # Earlier rows (before index -20) must be bit-identical
    early_a = feat_a.iloc[:-20][cols]
    early_b = feat_b.iloc[:-20][cols]
    pd.testing.assert_frame_equal(early_a, early_b)


def test_create_ml_dataset_and_inference_sequence():
    df = _make_full_feature_df(n=300, include_target=True)
    # Confirm final row has target=NaN
    assert pd.isna(df["target"].iloc[-1])

    eng = FeatureEngineer()
    cols = eng.get_feature_names(df, include_sentiment=False)

    X_train, y_train, dates = create_ml_dataset(df, sequence_length=30, feature_cols=cols)
    assert X_train.ndim == 3 and X_train.shape[1] == 30 and X_train.shape[2] == len(cols)
    assert len(dates) == len(y_train) == len(X_train)
    # Last training sample target date must NOT be the final row (whose target is NaN)
    assert pd.Timestamp(dates[-1]) < pd.Timestamp(df["Date"].iloc[-1])

    # Inference sequence MUST keep the latest trading day (even when target is NaN)
    X_inf, last_date = create_inference_sequence(df, sequence_length=30, feature_cols=cols)
    assert X_inf.shape == (1, 30, len(cols))
    assert pd.Timestamp(last_date) == pd.Timestamp(df["Date"].iloc[-1])

    # Passing exactly 30 valid rows (no target needed) must succeed
    valid_only = df.dropna(subset=cols).tail(30)
    X_exact, _ = create_inference_sequence(valid_only, sequence_length=30, feature_cols=cols)
    assert X_exact.shape == (1, 30, len(cols))


def test_purged_split_and_timezone_news_alignment():
    df = _make_price_df(n=200)
    train_df, val_df, test_df = get_purged_train_val_test_split(df, purge_gap=5)
    # Ensure exact 5-row purge gaps between splits
    assert val_df.index[0] - train_df.index[-1] == 6
    assert test_df.index[0] - val_df.index[-1] == 6

    # Timezone-aware UTC news dates must align cleanly with price dates without crashing
    collector = DataCollector("RELIANCE.NS")
    news = [
        {
            "title": "Strong profit",
            "date": df["Date"].iloc[10].tz_localize("UTC").isoformat(),
            "sentiment_score": 0.6,
            "sentiment_label": "Positive",
        },
        # Future article beyond dataset end must not pollute earlier rows
        {
            "title": "Future news",
            "date": (df["Date"].iloc[-1] + pd.Timedelta(days=10)).tz_localize("UTC").isoformat(),
            "sentiment_score": -0.9,
            "sentiment_label": "Negative",
        },
    ]
    out = collector.add_sentiment_features(df, news_data=news)
    assert out["news_count"].iloc[10] == 1
    assert out["sentiment_score"].iloc[10] == pytest.approx(0.6)
    assert out["news_count"].iloc[9] == 0
    assert out["sentiment_score"].iloc[-1] == 0.0


def test_finbert_pca_small_sample_guard():
    emb = FinBERTEmbedder.__new__(FinBERTEmbedder)
    emb.target_dim = 32
    emb.pca = None
    reduced = emb._reduce_dimensions(np.random.default_rng(0).normal(size=(5, 768)))
    assert reduced.shape == (5, 32)


# -----------------------------------------------------------------------------
# 2. XGBoost 2.x Compatibility & Atomic Checkpointing
# -----------------------------------------------------------------------------
def test_xgboost_2x_fit_eval_save_load_and_corruption(tmp_path):
    df = _make_full_feature_df(n=400, include_target=True)
    train_df, val_df, test_df = get_purged_train_val_test_split(df, purge_gap=1)

    def _xy(f):
        y = f["target"].dropna()
        return f.drop(columns=["target"]).loc[y.index], y

    X_tr, y_tr = _xy(train_df)
    X_va, y_va = _xy(val_df)
    X_te, y_te = _xy(test_df)

    # Works WITH eval_set (XGBoost 2.x constructor early_stopping_rounds)
    model = XGBoostBaseline(feature_mode="price_only", n_estimators=50, random_state=42)
    metrics = model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], early_stopping_rounds=10, metadata={"ticker": "TEST.NS"})
    assert "val_rmse" in metrics and math.isfinite(metrics["val_rmse"])

    # Works WITHOUT eval_set
    model_no_eval = XGBoostBaseline(feature_mode="price_only", n_estimators=20, random_state=42)
    m2 = model_no_eval.fit(X_tr, y_tr, eval_set=None)
    assert "train_rmse" in m2 and "val_rmse" not in m2

    eval_m = model.evaluate(X_te, y_te)
    model.metadata["metrics"].update(eval_m)

    ckpt = tmp_path / "xgb_test.pkl"
    model.save(ckpt)
    assert ckpt.exists()

    reloaded = XGBoostBaseline()
    reloaded.load(ckpt)
    assert reloaded.metadata["ticker"] == "TEST.NS"
    assert reloaded.metadata["schema_version"] == 2
    assert reloaded.metadata["metrics"]["eval_directional_accuracy"] == eval_m["eval_directional_accuracy"]

    # Predictions match identically after reload
    row = X_te.tail(3)
    np.testing.assert_allclose(model.predict(row), reloaded.predict(row))

    # Corrupted checkpoint raises ValueError
    bad_ckpt = tmp_path / "bad.pkl"
    import pickle
    bad_ckpt.write_bytes(pickle.dumps({"broken": True}))
    with pytest.raises(ValueError):
        XGBoostBaseline().load(bad_ckpt)


# -----------------------------------------------------------------------------
# 3. PyTorch 2.x LSTM Scaling, Deepcopy, Single-Sample & weights_only=True Load
# -----------------------------------------------------------------------------
def test_lstm_2x_scaling_single_sample_and_safe_checkpoint(tmp_path):
    rng = np.random.default_rng(11)
    n_tr, n_va, n_te, seq, feat = 48, 16, 12, 10, 6
    # Deliberately huge feature scale difference (1e6 vs 1e-2) to test StandardScaler
    scales = np.array([1e6, 1e4, 1e2, 1.0, 0.1, 0.01], dtype=np.float32)
    X_tr = rng.normal(0.0, 1.0, (n_tr, seq, feat)).astype(np.float32) * scales
    y_tr = rng.normal(0.0, 0.015, n_tr).astype(np.float32)
    X_va = rng.normal(0.0, 1.0, (n_va, seq, feat)).astype(np.float32) * scales
    y_va = rng.normal(0.0, 0.015, n_va).astype(np.float32)
    X_te = rng.normal(0.0, 1.0, (n_te, seq, feat)).astype(np.float32) * scales
    y_te = rng.normal(0.0, 0.015, n_te).astype(np.float32)

    lstm = LSTMPredictor(
        input_dim=feat,
        sequence_length=seq,
        feature_names=[f"f{i}" for i in range(feat)],
        hidden_size=16,
        num_layers=1,
        batch_size=16,
        max_epochs=4,
        patience=3,
        random_seed=42,
    )
    history = lstm.fit(X_tr, y_tr, X_va, y_va, metadata={"ticker": "TEST.NS"})
    assert len(history["train_loss"]) >= 1
    assert len(history["val_loss"]) >= 1
    assert lstm.feature_scaler is not None and lstm.target_scaler is not None

    # Verify scaler was fitted ONLY on train data (not val/test)
    expected_mean = X_tr.reshape(-1, feat).mean(axis=0)
    np.testing.assert_allclose(lstm.feature_scaler.mean_, expected_mean, rtol=1e-4)

    # Single-sample predict MUST return 1D shape (1,), NOT 0-d scalar
    p_one = lstm.predict(X_te[:1])
    assert p_one.shape == (1,)
    assert math.isfinite(float(p_one[0]))

    # Feature count mismatch raises ValueError
    with pytest.raises(ValueError):
        lstm.predict(np.zeros((1, seq, feat + 1), dtype=np.float32))

    eval_m = lstm.evaluate(X_te, y_te)
    lstm.metadata["metrics"].update(eval_m)

    ckpt = tmp_path / "lstm_test.pt"
    lstm.save(ckpt)
    # Confirm checkpoint is loadable with strict weights_only=True
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert "model_state_dict" in raw

    reloaded = LSTMPredictor()
    reloaded.load(ckpt)
    np.testing.assert_allclose(lstm.predict(X_te), reloaded.predict(X_te), rtol=1e-5, atol=1e-6)
    assert reloaded.metadata["ticker"] == "TEST.NS"


# -----------------------------------------------------------------------------
# 4. CLI Script, Serving Predictor, No Placeholders & Missing Checkpoints
# -----------------------------------------------------------------------------
def test_train_example_cli_help_runs_without_import_error():
    proc = subprocess.run(
        [sys.executable, "ml_prediction/training/train_example.py", "--help"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--ticker" in proc.stdout


def test_train_example_pipeline_saves_checkpoints_and_manifest(tmp_path):
    df = _make_full_feature_df(n=460, include_target=True)
    xgb_res = train_example.train_xgboost_models(
        ticker="TEST.NS",
        data_df=df,
        save_dir=tmp_path,
        modes=["price_only", "price_vader"],
        news_status="unavailable",
        news_coverage_pct=0.0,
        seed=42,
    )
    # price_only saved; price_vader skipped because news coverage is 0%
    assert "xgboost_price_only" in xgb_res
    assert "xgboost_price_vader" not in xgb_res
    assert (tmp_path / "xgboost_price_only.pkl").exists()

    lstm_res = train_example.train_lstm_model(
        ticker="TEST.NS",
        data_df=df,
        save_dir=tmp_path,
        news_status="unavailable",
        news_coverage_pct=0.0,
        seed=42,
        max_epochs=2,
    )
    assert lstm_res is not None
    assert (tmp_path / "lstm_fusion.pt").exists()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert "xgboost_price_only" in manifest["models"]
    assert "lstm" in manifest["models"]

    # Serve predictions from temp checkpoints via ModelPredictor (no fabricated confidences!)
    predictor = ModelPredictor(model_dir=tmp_path)
    assert predictor.load_models() == 2

    pred = predictor.predict_from_price_df("TEST.NS", _make_price_df(n=350))
    assert pred["status"] == "ok"
    assert set(["xgboost_price_only", "lstm", "ensemble"]).issubset(pred["predictions"].keys())
    xgb_p = pred["predictions"]["xgboost_price_only"]
    lstm_p = pred["predictions"]["lstm"]
    ens_p = pred["predictions"]["ensemble"]
    # Confidence MUST equal actual held-out eval_directional_accuracy (never hardcoded 0.65/0.72/0.75)
    assert xgb_p["confidence"] == xgb_res["xgboost_price_only"]["metrics"]["eval_directional_accuracy"]
    assert xgb_p["confidence_source"] == "out_of_sample_directional_accuracy"
    assert lstm_p["confidence"] == lstm_res["metrics"]["eval_directional_accuracy"]
    assert ens_p["confidence_source"] == "weighted_out_of_sample_directional_accuracy"
    assert xgb_p["is_cross_ticker"] is False

    # Cross-ticker flag is raised when predicting a different stock
    cross = predictor.predict_from_price_df("OTHER.NS", _make_price_df(n=350))
    assert cross["predictions"]["xgboost_price_only"]["is_cross_ticker"] is True


def test_predictor_handles_missing_checkpoints_honestly(tmp_path):
    empty_pred = ModelPredictor(model_dir=tmp_path)
    assert empty_pred.load_models() == 0
    res = empty_pred.predict_single("RELIANCE.NS")
    assert res["status"] == "no_models_loaded"
    assert res["predictions"] == {}
    assert "error" in res


def test_api_ml_endpoints_auth_missing_and_loaded(tmp_path):
    client = TestClient(main.app)
    headers = _auth_headers(client)

    # Protected endpoint rejects unauthenticated call
    assert client.post("/api/ml/predict?ticker=RELIANCE").status_code == 401

    # Missing checkpoints -> 503 & health reports no_models_loaded
    empty_predictor = ModelPredictor(model_dir=tmp_path)
    with patch("main.get_predictor", return_value=empty_predictor):
        h = client.get("/api/ml/health")
        assert h.status_code == 200
        assert h.json()["status"] == "no_models_loaded"
        assert h.json()["models_loaded"] == 0

        p = client.post("/api/ml/predict?ticker=RELIANCE", headers=headers)
        assert p.status_code == 503

    # Unknown model name -> 404
    fake_loaded = ModelPredictor(model_dir=tmp_path)
    fake_loaded.models = {"xgboost_price_only": MagicMock()}
    with patch("main.get_predictor", return_value=fake_loaded):
        p404 = client.post("/api/ml/predict?ticker=RELIANCE&model=nonexistent", headers=headers)
        assert p404.status_code == 404


def test_real_checkpoints_exist_and_load_safely():
    """Verify the actual checkpoints trained in Batch 4 exist, load cleanly, and serve predictions."""
    ckpt_dir = config.model.checkpoint_dir
    assert (ckpt_dir / "xgboost_price_only.pkl").exists(), "XGBoost checkpoint missing"
    assert (ckpt_dir / "lstm_fusion.pt").exists(), "LSTM checkpoint missing"
    assert (ckpt_dir / "manifest.json").exists(), "manifest.json missing"

    predictor = ModelPredictor(model_dir=ckpt_dir)
    count = predictor.load_models()
    assert count >= 2
    info = predictor.get_model_info()
    assert "xgboost_price_only" in info["models"]
    assert "lstm" in info["models"]
    assert info["model_details"]["xgboost_price_only"]["model_version"] == "2.0.0"
    assert info["model_details"]["lstm"]["model_version"] == "2.0.0"
