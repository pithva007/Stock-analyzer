"""
Batch 3 test suite: Financial fundamentals accuracy (Dividend Yield, ROCE, Face Value),
corrected OBV, removal of synthetic/random-walk fallback, purged chronological split,
early-stopping leakage prevention, unclamped accuracy, return-based targets,
consistent ensemble weights, input validation, and backward-compatible API response.
"""
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

_TMP_DIR = tempfile.TemporaryDirectory(prefix="stock_analyzer_b3_")
_TMP_DB_PATH = os.path.join(_TMP_DIR.name, "test_b3.db")
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB_PATH}"

import main


def _make_realistic_ohlcv(n=600, start_price=1000.0, drift=0.0005, vol=0.015, seed=123):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start="2023-01-02", periods=n, freq="B")
    rets = rng.normal(drift, vol, n)
    closes = start_price * np.cumprod(1.0 + rets)
    opens = closes * (1.0 + rng.normal(0.0, 0.003, n))
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.001, 0.012, n))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.001, 0.012, n))
    volumes = rng.integers(500_000, 5_000_000, size=n).astype(float)
    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": volumes},
        index=dates,
    )


def _reliance_fixture_info():
    return {
        "currency": "INR",
        "financialCurrency": "INR",
        "currentPrice": 1246.0,
        "previousClose": 1244.0,
        "marketCap": 16861543500000,
        "fiftyTwoWeekHigh": 1611.8,
        "fiftyTwoWeekLow": 1152.2,
        "trailingPE": 20.5,
        "bookValue": 697.92,
        "dividendRate": 6.0,
        "dividendYield": 0.48,  # percentage points in yfinance 1.x
        "returnOnAssets": 0.03898,
        "returnOnEquity": 0.08759,
        "heldPercentInsiders": 0.502,
        "heldPercentInstitutions": 0.281,
    }


def _reliance_financials():
    return pd.DataFrame(
        {"2026-03-31": [1472180000000.0, 1213770000000.0]},
        index=["EBIT", "Operating Income"],
    )


def _reliance_balance_sheet():
    return pd.DataFrame(
        {
            "2026-03-31": [
                21781400000000.0,
                5412540000000.0,
                135320000000.0,
                13532472634.0,
            ]
        },
        index=["Total Assets", "Current Liabilities", "Capital Stock", "Share Issued"],
    )


def _assert_no_nan_or_inf(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            _assert_no_nan_or_inf(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_no_nan_or_inf(v)
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float found: {obj}"


# -----------------------------------------------------------------------------
# 1. Fundamental Calculations (Dividend Yield, ROCE, Face Value)
# -----------------------------------------------------------------------------
def test_dividend_yield_uses_correct_scale():
    info = _reliance_fixture_info()
    dy = main.compute_dividend_yield_pct(info, current_price=1246.0)
    assert dy is not None
    assert math.isclose(dy, (6.0 / 1246.0) * 100.0, rel_tol=1e-4)
    assert main.fmt_pct_points(dy) == "0.48%"

    # Fallback when dividendRate absent: yfinance 1.x dividendYield is already percentage points
    dy_fallback = main.compute_dividend_yield_pct({"dividendYield": 1.92}, current_price=2540.0)
    assert math.isclose(dy_fallback, 1.92, rel_tol=1e-4)
    assert main.fmt_pct_points(dy_fallback) == "1.92%"

    # Missing or negative values return None -> N/A
    assert main.compute_dividend_yield_pct({}, current_price=100.0) is None
    assert main.compute_dividend_yield_pct({"dividendYield": -0.5}, current_price=100.0) is None
    assert main.fmt_pct_points(None) == "N/A"


def test_roce_uses_ebit_over_capital_employed_not_roa():
    info = _reliance_fixture_info()
    roce = main.compute_roce_pct(info, _reliance_financials(), _reliance_balance_sheet())
    assert roce is not None
    expected = 1472180000000.0 / (21781400000000.0 - 5412540000000.0) * 100.0
    assert math.isclose(roce, expected, rel_tol=1e-4)
    assert main.fmt_pct_points(roce) == "8.99%"  # NOT 3.90% ROA

    # TCS fixture
    tcs_fin = pd.DataFrame({"2026-03-31": [667140000000.0]}, index=["EBIT"])
    tcs_bs = pd.DataFrame(
        {"2026-03-31": [1823720000000.0, 609140000000.0]},
        index=["Total Assets", "Current Liabilities"],
    )
    assert main.fmt_pct_points(main.compute_roce_pct({}, tcs_fin, tcs_bs)) == "54.93%"

    # Currency-invariant ROCE works even when INFY reports financials in USD
    infy_fin = pd.DataFrame({"2026-03-31": [4553000000.0]}, index=["EBIT"])
    infy_bs = pd.DataFrame(
        {"2026-03-31": [16446000000.0, 5516000000.0]},
        index=["Total Assets", "Current Liabilities"],
    )
    assert main.fmt_pct_points(main.compute_roce_pct({"financialCurrency": "USD"}, infy_fin, infy_bs)) == "41.66%"

    # Must NEVER substitute returnOnAssets when statements are missing
    assert main.compute_roce_pct({"returnOnAssets": 0.12}, pd.DataFrame(), pd.DataFrame()) is None

    # Non-positive capital employed returns None
    bad_bs = pd.DataFrame({"2026-03-31": [100.0, 200.0]}, index=["Total Assets", "Current Liabilities"])
    assert main.compute_roce_pct({}, _reliance_financials(), bad_bs) is None


def test_face_value_currency_check_and_formatting():
    # RELIANCE.NS (INR == INR): ~9.9997 -> ₹10
    fv_rel = main.compute_face_value(_reliance_fixture_info(), _reliance_balance_sheet())
    assert main.format_face_value(fv_rel, "INR") == "₹10"

    # TCS.NS (INR == INR): ~1.0005 -> ₹1
    tcs_info = {"currency": "INR", "financialCurrency": "INR"}
    tcs_bs = pd.DataFrame(
        {"2026-03-31": [3620000000.0, 3618087518.0]},
        index=["Capital Stock", "Share Issued"],
    )
    assert main.format_face_value(main.compute_face_value(tcs_info, tcs_bs), "INR") == "₹1"

    # INFY.NS (INR trading vs USD financials): MUST return None / N/A, never ₹0.08!
    infy_info = {"currency": "INR", "financialCurrency": "USD"}
    infy_bs = pd.DataFrame(
        {"2026-03-31": [319000000.0, 4055591723.0]},
        index=["Capital Stock", "Share Issued"],
    )
    assert main.compute_face_value(infy_info, infy_bs) is None
    assert main.format_face_value(None, "INR") == "N/A"


# -----------------------------------------------------------------------------
# 2. Corrected OBV & Price Validation
# -----------------------------------------------------------------------------
def test_obv_adds_up_subtracts_down_unchanged_flat():
    close = pd.Series([100.0, 105.0, 102.0, 102.0, 108.0])
    volume = pd.Series([100.0, 200.0, 150.0, 300.0, 50.0])
    obv = main.compute_obv(close, volume).tolist()
    assert obv == [0.0, 200.0, 50.0, 50.0, 100.0]


def test_validate_price_history_cleans_invalid_rows():
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    df = pd.DataFrame(
        {
            "Open": [100, -5, 102, np.nan, 104],
            "High": [102, 105, 104, 103, 106],
            "Low": [99, 98, 100, 100, 103],
            "Close": [101, 100, 0.0, 102, 105],
            "Volume": [1000, 1000, 1000, -50, 2000],
        },
        index=dates[::-1],  # unsorted on purpose
    )
    cleaned = main.validate_price_history(df)
    assert len(cleaned) == 2
    assert cleaned.index.is_monotonic_increasing
    assert (cleaned["Close"] > 0).all()
    assert (cleaned["Volume"] >= 0).all()

    # Missing required columns returns empty DataFrame
    assert main.validate_price_history(pd.DataFrame({"Close": [100, 101]})).empty


# -----------------------------------------------------------------------------
# 3. No Synthetic / Random-Walk Fallback
# -----------------------------------------------------------------------------
def test_no_synthetic_fallback_present():
    src = Path("main.py").read_text()
    assert not hasattr(main, "fetch_from_google_finance")
    assert "fetch_from_google_finance" not in src
    assert "np.random" not in src


def test_fetch_stock_data_status_on_outage_and_empty():
    broken = MagicMock()
    broken.history.side_effect = RuntimeError("Yahoo unreachable")
    with patch("main.yf.Ticker", return_value=broken), patch("main.time.sleep"):
        stock, hist, status, msg = main.fetch_stock_data_with_status("RELIANCE.NS", max_retries=2)
        assert stock is None and hist is None
        assert status == "unavailable"
        assert "unavailable" in msg.lower()

    empty_t = MagicMock()
    empty_t.history.return_value = pd.DataFrame()
    with patch("main.yf.Ticker", return_value=empty_t):
        stock, hist, status, _ = main.fetch_stock_data_with_status("NEWIPO.NS", max_retries=1)
        assert stock is None and hist is None
        assert status == "insufficient_data"


# -----------------------------------------------------------------------------
# 4. Purged Split, Zero Leakage, Unclamped Accuracy & Consistent Weights
# -----------------------------------------------------------------------------
def test_purged_chronological_split_has_no_overlap():
    splits = main.purged_chronological_split(n_samples=600, purge_gap=30)
    assert splits["val"].start - splits["train"].stop == 30
    assert splits["test"].start - splits["val"].stop == 30
    assert splits["train"].stop < splits["val"].start < splits["val"].stop < splits["test"].start < splits["test"].stop

    # Too few rows raises ValueError cleanly
    with pytest.raises(ValueError):
        main.purged_chronological_split(n_samples=120, purge_gap=30)


def test_model_training_uses_val_for_early_stopping_unclamped_accuracy_and_consistent_weights():
    hist = _make_realistic_ohlcv(n=700, seed=99)
    df = main.build_feature_frame(hist)
    latest_features = df[main.MODEL_FEATURES].iloc[[-1]]
    valid = df.dropna(subset=main.MODEL_FEATURES + ["Target_30D_Ret"])
    splits = main.purged_chronological_split(len(valid), purge_gap=30)
    expected_val_index = valid.iloc[splits["val"]].index
    expected_test_index = valid.iloc[splits["test"]].index

    captured = {}

    class SpyXGB:
        def __init__(self, **_kw):
            pass

        def fit(self, X, y, eval_set=None, verbose=False):
            captured["train_idx"] = X.index
            captured["eval_idx"] = eval_set[0][0].index
            return self

        def predict(self, X):
            # Intentionally return opposite sign of actual test target to verify NO [50, 95] clamping!
            return np.full(len(X), -0.10)

    class SpyRF:
        def __init__(self, **_kw):
            pass

        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.full(len(X), -0.05)

    # Make all actual test targets strictly positive so negative predictions give 0% directional accuracy
    df_pos = df.copy()
    df_pos.loc[expected_test_index, "Target_30D_Ret"] = 0.05

    with patch.object(main, "XGBOOST_AVAILABLE", True), \
         patch.object(main, "XGBRegressor", SpyXGB), \
         patch.object(main, "RandomForestRegressor", SpyRF):
        res = main.train_and_evaluate_return_model(
            df=df_pos,
            feature_cols=main.MODEL_FEATURES,
            horizon_days=30,
            target_col="Target_30D_Ret",
            current_features=latest_features,
        )

    # Early stopping received VALIDATION split, NOT test split
    assert captured["eval_idx"].equals(expected_val_index)
    assert len(captured["eval_idx"].intersection(expected_test_index)) == 0
    assert len(captured["train_idx"].intersection(expected_val_index)) == 0

    # Zero clamping: 0% directional accuracy is reported honestly as 0.0% with LOW confidence
    assert res["directional_accuracy"] == 0.0
    assert res["metrics"]["directional_accuracy_pct"] == 0.0
    assert res["confidence_label"] == "LOW"

    # Consistent ensemble weights (0.6 * -0.10 + 0.4 * -0.05 = -0.08)
    assert math.isclose(res["predicted_return"], 0.6 * (-0.10) + 0.4 * (-0.05), rel_tol=1e-6)
    assert res["weights"] == {"xgboost": main.ENSEMBLE_XGB_WEIGHT, "random_forest": main.ENSEMBLE_RF_WEIGHT}
    assert res["metrics"]["purge_gap_days"] == 30


def test_run_analysis_logic_end_to_end_with_realistic_fixture():
    main.analysis_cache.clear()
    hist = _make_realistic_ohlcv(n=650, start_price=900.0, drift=0.0006, vol=0.014, seed=7)
    scale = 1246.0 / float(hist["Close"].iloc[-1])
    for col in ("Open", "High", "Low", "Close"):
        hist[col] = hist[col] * scale

    mock_stock = MagicMock()
    mock_stock.info = _reliance_fixture_info()
    mock_stock.financials = _reliance_financials()
    mock_stock.balance_sheet = _reliance_balance_sheet()
    mock_stock.quarterly_financials = pd.DataFrame(
        {"2026-09-30": [2500000000000.0, 420000000000.0, 2000000000000.0, 280000000000.0, 210000000000.0, 15.5]},
        index=["Total Revenue", "Operating Income", "Total Expenses", "Pretax Income", "Net Income", "Basic EPS"],
    )
    mock_stock.get_news.side_effect = RuntimeError("Yahoo news down")

    with patch("main.fetch_stock_data_with_status", return_value=(mock_stock, hist, "ok", None)):
        result = main.run_analysis_logic("RELIANCE.NS", 1100.0)

    assert result["data_status"] == "ok"
    assert result["overview"]["Div Yield"] == "0.48%"
    assert result["overview"]["ROCE"] == "8.99%"
    assert result["overview"]["ROA"] == "3.90%"
    assert result["overview"]["Face Value"] == "₹10"
    assert result["predictions"]["Target_Type"] == "forward_return"
    assert result["predictions"]["Ensemble_Weights"] == {"xgboost": 0.6, "random_forest": 0.4}
    assert result["predictions"]["Validation_Metrics"]["7D"]["purge_gap_days"] == 7
    assert result["predictions"]["Validation_Metrics"]["30D"]["purge_gap_days"] == 30
    assert result["sentiment_summary"]["status"] == "unavailable"
    assert result["sentiment_summary"]["score"] is None
    assert "OBV" in result["technical_indicators"]
    _assert_no_nan_or_inf(result)
    json.dumps(result, allow_nan=False)


def test_run_analysis_handles_none_info_fields_and_invalid_inputs():
    main.analysis_cache.clear()
    assert main.run_analysis_logic("RELIANCE.NS", -10.0)["status"] == "invalid_data"
    assert main.run_analysis_logic("RELIANCE.NS", float("nan"))["status"] == "invalid_data"

    # Short history -> explicit insufficient_data
    short_stock = MagicMock()
    with patch("main.fetch_stock_data_with_status", return_value=(short_stock, _make_realistic_ohlcv(n=120), "ok", None)):
        r_short = main.run_analysis_logic("SHORT.NS", 0.0)
        assert r_short["status"] == "insufficient_data"

    # Explicit None values in stock.info must NOT crash with TypeError
    main.analysis_cache.clear()
    mock_stock = MagicMock()
    mock_stock.info = {
        "currency": "INR",
        "financialCurrency": "INR",
        "trailingPE": None,
        "bookValue": None,
        "fiftyTwoWeekHigh": None,
        "fiftyTwoWeekLow": None,
        "dividendRate": None,
        "dividendYield": None,
        "returnOnAssets": None,
        "returnOnEquity": None,
        "heldPercentInsiders": None,
        "heldPercentInstitutions": None,
        "previousClose": None,
    }
    mock_stock.financials = pd.DataFrame()
    mock_stock.balance_sheet = pd.DataFrame()
    mock_stock.quarterly_financials = pd.DataFrame()
    mock_stock.get_news.return_value = []

    with patch("main.fetch_stock_data_with_status", return_value=(mock_stock, _make_realistic_ohlcv(n=550), "ok", None)):
        r_none = main.run_analysis_logic("NONETEST.NS", 0.0)
        assert r_none["data_status"] == "ok"
        assert r_none["overview"]["Stock P/E"] == "N/A"
        assert r_none["overview"]["Book Value"] == "N/A"
        assert r_none["overview"]["Div Yield"] == "N/A"
        assert r_none["overview"]["ROCE"] == "N/A"
        assert r_none["overview"]["Face Value"] == "N/A"
        assert r_none["shareholding"]["Public"] == "N/A"


def test_analyze_endpoint_http_status_mapping():
    client = TestClient(main.app)

    with patch("main.run_analysis_logic", return_value={"status": "unavailable", "error": "Yahoo down"}):
        r503 = client.post("/analyze", json={"ticker": "RELIANCE.NS", "buy_price": 0})
        assert r503.status_code == 503

    with patch("main.run_analysis_logic", return_value={"status": "insufficient_data", "error": "Too few rows"}):
        r400 = client.post("/analyze", json={"ticker": "NEWIPO.NS", "buy_price": 0})
        assert r400.status_code == 400
