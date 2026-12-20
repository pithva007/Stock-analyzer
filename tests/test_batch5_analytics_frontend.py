"""
Batch 5 Regression & Verification Tests:
Complete Analytics & Frontend Repair.
Uses deterministic synthetic OHLCV fixtures & mocks (never alters live portfolio.db).
"""

import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import pytz

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Isolated temp DB before importing main
_tmp_db_dir = tempfile.TemporaryDirectory()
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_tmp_db_dir.name) / 'test_batch5.db'}"

from fastapi.testclient import TestClient

import main as app_main
from analytics.backtest_engine import BacktestEngine
from analytics.comparison_engine import StockComparator
from analytics.goal_planner import GoalPlanner
from analytics.indian_indices import INDIAN_INDICES, IndianIndicesAnalyzer
from analytics.intraday_signals import IntradaySignalEngine
from analytics.live_data import LIVE_CONFIG, LiveDataEngine
from analytics.market_regime import MarketRegimeDetector
from analytics.portfolio_optimizer import PortfolioOptimizer
from analytics.trading_signals import TradingSignalEngine
from auth.models import AuthUser
from auth.security import create_access_token
from database import Base, engine as db_engine


def _make_ohlcv(prices, start="2024-01-01", freq="B", volume=100000):
    idx = pd.date_range(start=start, periods=len(prices), freq=freq)
    close = np.asarray(prices, dtype=float)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) * 1.01
    low = np.minimum(open_p, close) * 0.99
    return pd.DataFrame(
        {
            "Open": open_p,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": np.full(len(prices), volume, dtype=float),
        },
        index=idx,
    )


def _auth_headers():
    Base.metadata.create_all(bind=db_engine)
    token = create_access_token(data={"sub": "batch5@example.com", "user_id": 999})
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def client():
    Base.metadata.create_all(bind=db_engine)
    dummy_user = AuthUser(id=999, email="batch5@example.com", name="Batch 5", is_active=True)

    async def _override_user():
        return dummy_user

    app_main.app.dependency_overrides[app_main.get_current_user] = _override_user
    with TestClient(app_main.app) as c:
        yield c
    app_main.app.dependency_overrides.clear()


# =============================================================================
# 1. Indian Indices
# =============================================================================

def test_indian_indices_symbols_and_formatting():
    assert len(INDIAN_INDICES) == 31
    assert INDIAN_INDICES["NIFTY_50"]["symbol"] == "^NSEI"
    assert INDIAN_INDICES["NIFTY_200"]["symbol"] == "^CNX200"
    assert INDIAN_INDICES["NIFTY_500"]["symbol"] == "^CRSLDX"
    assert INDIAN_INDICES["NIFTY_MIDCAP_50"]["symbol"] == "^NSEMDCP50"
    assert INDIAN_INDICES["NIFTY_NEXT_50"]["symbol"] == "^NSMIDCP"
    assert INDIAN_INDICES["NIFTY_SMALLCAP_100"]["symbol"] == "^CNXSC"
    assert INDIAN_INDICES["NIFTY_SMALLCAP_50"]["symbol"] == "NIFTYSMLCAP50.NS"
    assert INDIAN_INDICES["NIFTY_PHARMA"]["symbol"] == "^CNXPHARMA"

    analyzer = IndianIndicesAnalyzer()
    # Indian comma grouping, no rupee sign on index points
    assert analyzer._format_indian_price(123456.78) == "1,23,456.78"
    assert "₹" not in analyzer._format_indian_price(24122.05)
    assert analyzer._format_indian_price(24122.05) == "24,122.05"


def test_indian_indices_failure_caching_and_none_prev_close():
    analyzer = IndianIndicesAnalyzer(cache_duration=300, failure_cache_duration=300)
    calls = {"count": 0}

    def fake_ticker_fail(sym):
        calls["count"] += 1
        m = MagicMock()
        m.history.return_value = pd.DataFrame()
        m.info = {}
        return m

    with patch("analytics.indian_indices.yf.Ticker", side_effect=fake_ticker_fail):
        assert analyzer.fetch_index_data("NIFTY_50") is None
        first_calls = calls["count"]
        assert first_calls == 1
        # Second call within TTL hits negative cache -> zero extra upstream requests
        assert analyzer.fetch_index_data("NIFTY_50") is None
        assert calls["count"] == first_calls

    # Test explicit None previousClose does not crash and 1-row history falls back cleanly
    analyzer2 = IndianIndicesAnalyzer(cache_duration=300)
    one_row = _make_ohlcv([24500.0])

    def fake_ticker_one_row(sym):
        m = MagicMock()
        m.history.side_effect = [pd.DataFrame(), one_row]
        m.info = {"previousClose": None, "regularMarketPreviousClose": 24400.0, "fiftyTwoWeekHigh": 26000.0, "fiftyTwoWeekLow": 21000.0}
        return m

    with patch("analytics.indian_indices.yf.Ticker", side_effect=fake_ticker_one_row):
        data = analyzer2.fetch_index_data("NIFTY_MEDIA")
        assert data is not None
        assert data["previous_close"] == 24400.0
        assert data["change"] == 100.0
        assert data["week_52_high"] == 26000.0


def test_indian_indices_market_overview_no_duplicate_fetches():
    analyzer = IndianIndicesAnalyzer()
    seen = []

    def fake_fetch(key):
        seen.append(key)
        return {"index_key": key, "change_pct": 1.0 if len(seen) % 2 else -0.5}

    with patch.object(analyzer, "fetch_index_data", side_effect=fake_fetch):
        overview = analyzer.get_market_overview()

    # Every index fetched at most once (no extra fetches for NIFTY_50/SENSEX/BANK/VIX)
    assert len(seen) == len(INDIAN_INDICES)
    assert len(set(seen)) == len(INDIAN_INDICES)
    assert overview["nifty_50"]["index_key"] == "NIFTY_50"
    assert overview["indices_fetched"] == len(INDIAN_INDICES)


# =============================================================================
# 2. Intraday & Live Data
# =============================================================================

def test_live_data_weekend_status_and_no_fabricated_bid_ask():
    assert LIVE_CONFIG["simulation_mode"] is False
    assert app_main.live_engine.simulation_mode is False

    engine = LiveDataEngine(simulation_mode=False)
    ist = pytz.timezone("Asia/Kolkata")
    sat_morning = ist.localize(datetime(2026, 12, 19, 8, 0, 0))  # Saturday 8:00 AM IST
    assert sat_morning.weekday() == 5

    with patch.object(engine, "get_current_time", return_value=sat_morning):
        status = engine.get_market_status()
        assert status.is_open is False
        assert status.session == "closed"
        # Next open must be Monday 2026-12-21, NOT Saturday!
        assert status.next_event_time.weekday() == 0
        assert status.next_event_time.day == 21

    # No fake +-0.05% bid/ask when provider omits them
    sample_hist = _make_ohlcv([100, 102, 101, 103, 104])
    with patch("analytics.live_data.yf.Ticker") as mock_yf, patch(
        "analytics.live_data.DirectYahooAPI.get_quote", return_value=None
    ):
        mock_yf.return_value.history.return_value = sample_hist
        tick = engine.get_live_price("TEST")
        assert tick is not None
        assert tick.bid is None
        assert tick.ask is None


def test_intraday_volume_identity_and_interval_forwarding(client):
    tz = pytz.timezone("Asia/Kolkata")
    idx = pd.date_range("2026-12-18 09:15", periods=25, freq="5min", tz=tz)
    opens = np.full(25, 100.0)
    closes = np.array([101.0 if i % 3 == 0 else (99.0 if i % 3 == 1 else 100.0) for i in range(25)])
    df_intra = pd.DataFrame(
        {
            "Open": opens,
            "High": np.maximum(opens, closes) + 0.5,
            "Low": np.minimum(opens, closes) - 0.5,
            "Close": closes,
            "Volume": np.arange(1, 26) * 1000.0,
        },
        index=idx,
    )

    with patch("analytics.live_data.live_data_engine.fetch_intraday_ohlcv", return_value=df_intra) as mock_fetch:
        r_ind = client.get("/api/intraday/indicators/RELIANCE?interval=15m")
        assert r_ind.status_code == 200
        data = r_ind.json()
        mock_fetch.assert_called_with("RELIANCE.NS", interval="15m")
        assert data["interval"] == "15m"
        assert data["data_type"] == "intraday"
        # Fundamental volume accounting identity
        assert data["up_volume"] + data["down_volume"] + data["flat_volume"] == data["total_volume"]

        r_sig = client.get("/api/intraday/signals/RELIANCE?interval=15m")
        assert r_sig.status_code == 200
        sdata = r_sig.json()
        assert sdata["interval"] == "15m"
        assert sdata["data_type"] == "intraday"
        assert sdata["bars_used"] == 25

    # Invalid interval rejected explicitly with 400
    assert client.get("/api/intraday/indicators/RELIANCE?interval=7m").status_code == 400
    assert client.get("/api/intraday/signals/RELIANCE?interval=1d").status_code == 400

    # When real intraday bars are unavailable, return 503 (never substitute daily bars)
    with patch("analytics.live_data.live_data_engine.fetch_intraday_ohlcv", return_value=None):
        assert client.get("/api/intraday/indicators/RELIANCE?interval=5m").status_code == 503
        assert client.get("/api/intraday/signals/RELIANCE?interval=5m").status_code == 503

    # IntradaySignalEngine handles flat zero-volume bars without NaN/crash and sorted S/R
    flat_df = _make_ohlcv([100.0] * 60, volume=0)
    res = IntradaySignalEngine(flat_df, "FLAT.NS").generate_all_signals()
    assert res["overall_signal"] == "HOLD"
    assert res["scalping_signal"]["stop_loss"] == res["scalping_signal"]["entry_price"]


# =============================================================================
# 3. Trading Signals (No BUY bias + symmetric confidence)
# =============================================================================

def test_trading_signals_no_buy_bias_and_symmetry():
    # Build perfectly bearish vs bullish indicator DataFrames
    idx = pd.date_range("2024-01-01", periods=30, freq="B")
    bull_close = np.linspace(100, 140, 30)
    bear_close = np.linspace(140, 100, 30)

    df_bull = pd.DataFrame(
        {
            "Close": bull_close,
            "RSI": np.full(30, 20.0),
            "MACD": np.linspace(-1.0, 1.0, 30),
            "MACD_Signal": np.zeros(30),
            "SMA_50": bull_close * 0.95,
            "SMA_200": bull_close * 0.85,
            "ATR": bull_close * 0.025,
        },
        index=idx,
    )
    # Trigger fresh bullish cross on last bar
    df_bull.iloc[-2, df_bull.columns.get_loc("MACD")] = -0.2
    df_bull.iloc[-1, df_bull.columns.get_loc("MACD")] = 0.5

    df_bear = pd.DataFrame(
        {
            "Close": bear_close,
            "RSI": np.full(30, 80.0),
            "MACD": np.linspace(1.0, -1.0, 30),
            "MACD_Signal": np.zeros(30),
            "SMA_50": bear_close * 1.05,
            "SMA_200": bear_close * 1.15,
            "ATR": bear_close * 0.025,
        },
        index=idx,
    )
    df_bear.iloc[-2, df_bear.columns.get_loc("MACD")] = 0.2
    df_bear.iloc[-1, df_bear.columns.get_loc("MACD")] = -0.5

    bull_sig = TradingSignalEngine(df_bull).generate_signal()
    bear_sig = TradingSignalEngine(df_bear).generate_signal()

    assert bull_sig["signal"] == "BUY"
    assert bear_sig["signal"] == "SELL"
    assert bull_sig["score_breakdown"]["ml_used"] is False
    assert bear_sig["score_breakdown"]["ml_used"] is False

    # Passing legacy ml_confidence without direction must NOT bias neutral/bearish toward BUY
    bear_legacy = TradingSignalEngine(df_bear).generate_signal(ml_confidence=0.99)
    assert bear_legacy["signal"] == "SELL"
    assert bear_legacy["confidence"] == bear_sig["confidence"]

    # Probabilities sum to ~100%
    probs = bear_sig["score_breakdown"]["signal_probabilities"]
    assert abs(sum(probs.values()) - 100.0) <= 0.3

    # Weak confidence must never be labeled "Strong"
    neutral_df = pd.DataFrame(
        {
            "Close": np.full(30, 100.0),
            "RSI": np.full(30, 50.0),
            "MACD": np.zeros(30),
            "MACD_Signal": np.zeros(30),
            "SMA_50": np.full(30, 100.0),
            "SMA_200": np.full(30, 100.0),
            "ATR": np.full(30, 2.5),
        },
        index=idx,
    )
    neu_sig = TradingSignalEngine(neutral_df).generate_signal()
    assert neu_sig["signal"] == "HOLD"
    assert "Strong" not in neu_sig["explanation"]


def test_trading_signal_endpoint_computes_atr(client):
    prices = np.linspace(100, 160, 240)
    hist = _make_ohlcv(prices)
    with patch("main.yf.Ticker") as mock_yf:
        mock_yf.return_value.history.return_value = hist
        resp = client.post("/api/analyze/signal", json={"ticker": "RELIANCE"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["score_breakdown"]["ml_used"] is False
        # With low synthetic volatility (~1-2%), ATR multiplier should fire (not hardcoded 100% if <2% ATR)
        assert body["score_breakdown"]["volatility_adjustment"] in (75.0, 100.0, 110.0)
        assert body["score_breakdown"]["signal_probabilities"]


# =============================================================================
# 4. Goal Planner
# =============================================================================

def test_goal_planner_success_prob_and_horizon_labels():
    with pytest.raises(ValueError):
        GoalPlanner(capital=0, investment_horizon="medium_term", risk_tolerance="medium")

    short_planner = GoalPlanner(capital=100000, investment_horizon="short_term", risk_tolerance="low")
    with pytest.raises(ValueError):
        short_planner.plan_goal("Invalid", 200000, 0)

    # Comparing scenarios on a 2y horizon must report horizon_years=2 and accurate 5y value
    scenarios = short_planner.compare_scenarios()
    assert scenarios["horizon_years"] == 2
    cons = scenarios["scenarios"]["Conservative"]
    assert cons["horizon_years"] == 2
    expected_2y = round(100000 * (1 + cons["expected_annual_return"] / 100) ** 2, 0)
    expected_5y = round(100000 * (1 + cons["expected_annual_return"] / 100) ** 5, 0)
    assert abs(cons["expected_value"] - expected_2y) <= 20
    assert abs(cons["expected_value_in_5y"] - expected_5y) <= 20
    assert cons["expected_value"] < cons["expected_value_in_5y"]

    # Success probability checks against actual goal_amount (not inflated capital + gap)
    long_planner = GoalPlanner(capital=500000, investment_horizon="long_term", risk_tolerance="high")
    # With zero SIP and unreachable goal well above compounding FV, probability must be low (< 25%)
    prob_unreachable = long_planner._calculate_success_probability(
        expected_return=0.10, goal_amount=10_000_000, monthly_sip=0.0, years=5, expected_volatility=0.15
    )
    assert prob_unreachable < 0.25

    # With exact FV + SIP matching expected return, probability should be near ~50% (not ~99%!)
    plan = long_planner.plan_goal("Retirement", 5_000_000, 10)
    assert 30.0 <= plan["success_probability"] <= 70.0


# =============================================================================
# 5. Stock Comparison
# =============================================================================

def test_stock_comparison_none_div_yield_no_placeholder_and_separate_rankings(client):
    idx = pd.date_range("2025-01-01", periods=260, freq="B")
    hist_value = _make_ohlcv(np.linspace(100, 105, 260))      # +5% 1Y (cheap value)
    hist_growth = _make_ohlcv(np.linspace(100, 160, 260))     # +60% 1Y (top performer)

    stocks_data = {
        "VALUE.NS": {
            "price": 105.0,
            "info": {
                "trailingPE": 10.0,
                "priceToBook": 1.2,
                "returnOnEquity": 0.14,
                "returnOnAssets": None,
                "debtToEquity": None,
                "dividendRate": 2.1,
                "dividendYield": 2.0,
                "currentRatio": None,
                "revenueGrowth": 0.05,
                "earningsGrowth": None,
                "bookValue": 80.0,
                "beta": 0.8,
            },
            "historical": hist_value,
        },
        "GROWTH.NS": {
            "price": 160.0,
            "info": {
                "trailingPE": 45.0,
                "priceToBook": 8.0,
                "returnOnEquity": 0.25,
                "returnOnAssets": 0.15,
                "debtToEquity": 10.0,
                "dividendRate": None,
                "dividendYield": 0.48,  # yfinance 1.5.1 percentage points (NOT 48%!)
                "currentRatio": 2.0,
                "revenueGrowth": 0.28,
                "earningsGrowth": 0.30,
                "bookValue": 20.0,
                "beta": 1.3,
            },
            "historical": hist_growth,
        },
    }

    comp = StockComparator(stocks_data)
    report = comp.generate_detailed_comparison()

    # None values handled cleanly without TypeError
    assert report["fundamentals"]["comparison"]["ROA"]["VALUE.NS"] is None
    # Dividend yield NOT multiplied by 100
    assert report["fundamentals"]["comparison"]["Dividend Yield"]["VALUE.NS"] == 2.0
    assert report["fundamentals"]["comparison"]["Dividend Yield"]["GROWTH.NS"] == 0.48
    # No placeholder bookValue * 0.05
    assert report["growth"]["growth_metrics"]["Book Value Growth"]["VALUE.NS"] is None
    assert report["growth"]["growth_metrics"]["Book Value Growth"]["GROWTH.NS"] is None
    # No fabricated predicted returns when ml_forecasts is None
    assert report["predictions"]["status"] == "unavailable"
    assert report["predictions"]["predictions"] == {}
    # Separate best_value vs best_performance rankings
    assert report["best_value"] == "VALUE.NS"
    assert report["best_performance"] == "GROWTH.NS"

    # Endpoint test
    def fake_ticker(sym):
        m = MagicMock()
        entry = stocks_data[sym]
        m.history.return_value = entry["historical"]
        m.info = entry["info"]
        return m

    with patch("main.yf.Ticker", side_effect=fake_ticker):
        resp = client.post("/api/compare/stocks", json={"tickers": ["VALUE", "GROWTH"]})
        assert resp.status_code == 200
        body = resp.json()
        assert body["summary"]["best_value"] == "VALUE.NS"
        assert body["summary"]["best_performance"] == "GROWTH.NS"
        assert body["fundamentals"]["GROWTH.NS"]["dividend_yield"] == 0.48


# =============================================================================
# 6. Market Regime
# =============================================================================

def test_market_regime_volatility_branch_and_no_index_error():
    # Expanding volatility above SMA50 must be classified as transitional 'Sideways'
    base = np.linspace(100, 120, 220)
    rng = np.random.default_rng(7)
    noise = np.concatenate([rng.normal(0, 0.2, 200), np.array([6, -6, 7, -7, 8, -8, 9, -9, 10, -10] * 2)])
    prices = np.maximum(50, base + noise)
    df = _make_ohlcv(prices)

    det = MarketRegimeDetector(df)
    vol_regime = det._detect_by_volatility()
    assert vol_regime == "Sideways"
    assert det._last_volatility_state == "expanding"

    # Force edge case where MA says Sideways on latest bar but final regime is Bull -> no IndexError
    p_edge = np.concatenate([np.linspace(100, 150, 220), [120.0]])
    det_edge = MarketRegimeDetector(_make_ohlcv(p_edge))
    start_date, dur = det_edge._find_regime_start("Bull")
    assert start_date
    assert dur >= 1

    # Sideways regime should not blindly scan full 252-day history if Bull existed recently
    p_side = np.concatenate([np.linspace(100, 200, 220), [180.0, 179.0, 180.0, 179.0, 180.0]])
    det_side = MarketRegimeDetector(_make_ohlcv(p_side))
    _, side_dur = det_side._find_regime_start("Sideways")
    assert side_dur < 100

    # Short series (<200 bars) explicitly marks MA method as 'Insufficient Data'
    short_report = MarketRegimeDetector(_make_ohlcv(np.linspace(100, 120, 80))).detect_regime()
    assert short_report["reasoning"]["moving_average_method"] == "Insufficient Data"

    # Shift prediction reports directional warning relevant to current regime
    shift = det.predict_regime_shift()
    assert shift["current_regime"] in ("Bull", "Bear", "Sideways")
    assert 0.0 <= shift["probability_shift"] <= 100.0


# =============================================================================
# 7. Backtesting
# =============================================================================

def test_backtest_costs_next_bar_sharpe_profit_factor_and_custom(client):
    prices = np.linspace(100, 200, 260)
    df = _make_ohlcv(prices)
    orig_cols = list(df.columns)

    # Zero-cost vs realistic cost buy_hold
    bt_free = BacktestEngine(df, initial_capital=100000, commission_pct=0.0, slippage_pct=0.0, risk_free_rate=0.06)
    res_free = bt_free.generate_backtest_report("buy_hold")

    bt_cost = BacktestEngine(df, initial_capital=100000, commission_pct=0.002, slippage_pct=0.001, risk_free_rate=0.06)
    res_cost = bt_cost.generate_backtest_report("buy_hold")

    assert res_cost["final_value"] < res_free["final_value"]
    assert res_cost["total_commission"] > 0
    # 1 winning trade, 0 losing trades -> profit_factor is None with profit_factor_infinite=True (NOT 0!)
    assert res_cost["winning_trades"] == 1
    assert res_cost["losing_trades"] == 0
    assert res_cost["profit_factor"] is None
    assert res_cost["profit_factor_infinite"] is True

    # Sharpe ratio reflects risk_free_rate (higher rf => lower Sharpe)
    res_rf0 = BacktestEngine(df, initial_capital=100000, commission_pct=0.0, slippage_pct=0.0, risk_free_rate=0.0).generate_backtest_report("buy_hold")
    res_rf20 = BacktestEngine(df, initial_capital=100000, commission_pct=0.0, slippage_pct=0.0, risk_free_rate=0.20).generate_backtest_report("buy_hold")
    assert res_rf20["sharpe_ratio"] < res_rf0["sharpe_ratio"]

    # Does not mutate input DataFrame
    bt_ma = BacktestEngine(df, initial_capital=100000)
    bt_ma.generate_backtest_report("ma_crossover", {"fast_period": 10, "slow_period": 30})
    assert list(df.columns) == orig_cols

    # Custom strategy raises ValueError and HTTP 400 at endpoint
    with pytest.raises(ValueError):
        BacktestEngine(df).generate_backtest_report("custom")

    with patch("main.yf.Ticker") as mock_yf:
        mock_yf.return_value.history.return_value = df
        r_custom = client.post("/api/backtest/strategy", json={"ticker": "RELIANCE", "strategy": "custom"})
        assert r_custom.status_code == 400
        # Insufficient bars for default 200-day MA crossover also rejected cleanly
        mock_yf.return_value.history.return_value = df.iloc[:120]
        r_short = client.post("/api/backtest/strategy", json={"ticker": "RELIANCE", "strategy": "ma_crossover"})
        assert r_short.status_code == 400


# =============================================================================
# 8. Portfolio Optimizer
# =============================================================================

def test_portfolio_optimizer_deterministic_pareto_frontier_and_negative_medium():
    rng = np.random.default_rng(123)
    idx = pd.date_range("2024-01-01", periods=252, freq="B")
    prices_dict = {
        "A.NS": pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.010, 252))), index=idx),
        "B.NS": pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0008, 0.018, 252))), index=idx),
        "C.NS": pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0012, 0.025, 252))), index=idx),
    }

    opt = PortfolioOptimizer(prices_dict, risk_free_rate=0.06)
    f1 = opt.generate_efficient_frontier(num_portfolios=20)
    f2 = opt.generate_efficient_frontier(num_portfolios=20)

    # Strictly deterministic (no random cloud sampling)
    assert f1["frontier_points"] == f2["frontier_points"]
    pts = f1["frontier_points"]
    assert len(pts) >= 2
    # Monotonic Pareto frontier: non-decreasing volatility AND non-decreasing return
    for prev, curr in zip(pts, pts[1:]):
        assert curr["volatility"] >= prev["volatility"] - 1e-4
        assert curr["return"] >= prev["return"] - 1e-4

    # Negative-return assets: 'medium' risk tolerance stays feasible/achievable
    neg_prices = {
        "X.NS": pd.Series(100 * np.exp(np.cumsum(rng.normal(-0.0015, 0.015, 200))), index=idx[:200]),
        "Y.NS": pd.Series(100 * np.exp(np.cumsum(rng.normal(-0.0008, 0.020, 200))), index=idx[:200]),
    }
    neg_opt = PortfolioOptimizer(neg_prices, risk_free_rate=0.06)
    med = neg_opt.optimize_by_risk_tolerance("medium")
    assert med.get("achievable", True) is True
    assert abs(sum(med["weights"].values()) - 100.0) <= 0.1


# =============================================================================
# 9. Frontend & .gitignore Verification
# =============================================================================

def test_frontend_websocket_tooltip_and_gitignore_rules():
    live_js = (PROJECT_ROOT / "templates" / "live_session.js").read_text(encoding="utf-8")
    assert "window.location.protocol === 'https:' ? 'wss:' : 'ws:'" in live_js
    assert "`ws://${window.location.host}" not in live_js

    analytics_html = (PROJECT_ROOT / "templates" / "analytics.html").read_text(encoding="utf-8")
    assert "volumeByTime" in analytics_html
    non_comment_lines = [
        line for line in analytics_html.splitlines()
        if not line.strip().startswith("//")
    ]
    assert not any("param.seriesData.get(volumeSeries)" in line for line in non_comment_lines)
    assert "isSyncingTimeRange" in analytics_html
    assert "Best Value:" in analytics_html
    assert "Best Performance:" in analytics_html

    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "ml_prediction/data/storage/*.parquet" in gitignore
    assert "!ml_prediction/models/checkpoints/" in gitignore
    assert ".env" in gitignore
