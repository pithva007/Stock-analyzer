"""
Batch 2 test suite: RiskAnalyzer NaN/math fixes, Sentiment API & Yahoo Finance v2 news schema,
Chatbot RISK_ASSESSMENT fix, connected analytics engines, and graceful upstream failure handling.
"""
from datetime import datetime, timedelta, timezone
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
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

_TMP_DIR = tempfile.TemporaryDirectory(prefix="stock_analyzer_b2_")
_TMP_DB_PATH = os.path.join(_TMP_DIR.name, "test_b2.db")
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB_PATH}"

import database
import main
from analytics.goal_planner import GoalPlanner
from analytics.market_regime import MarketRegimeDetector
from analytics.portfolio_optimizer import PortfolioOptimizer
from analytics.risk_volatility import RiskAnalyzer
from analytics.sentiment_analyzer import SentimentAnalyzer, fetch_yahoo_news, parse_yahoo_news_items
from auth import rate_limiter, security
from chatbot.intent_classifier import IntentClassifier
from chatbot.orchestrator import ChatOrchestrator


def _make_ohlcv(closes, start="2025-01-01"):
    dates = pd.date_range(start=start, periods=len(closes), freq="B")
    closes_arr = np.array(closes, dtype=float)
    return pd.DataFrame(
        {
            "Open": closes_arr * 0.998,
            "High": closes_arr * 1.005,
            "Low": closes_arr * 0.995,
            "Close": closes_arr,
            "Volume": np.full(len(closes_arr), 1_000_000),
        },
        index=dates,
    )


def _assert_no_nan_or_inf(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            _assert_no_nan_or_inf(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_no_nan_or_inf(v)
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Found non-finite float: {obj}"


def _sample_v2_news():
    recent_iso = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat().replace("+00:00", "Z")
    stale_iso = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat().replace("+00:00", "Z")
    return [
        {
            "id": "1",
            "content": {
                "title": "Reliance reports strong profit growth and record revenue",
                "summary": "Quarterly profit surged on retail and telecom gains.",
                "pubDate": recent_iso,
                "canonicalUrl": {"url": "https://example.com/news/1"},
                "provider": {"displayName": "Reuters"},
            },
        },
        # Duplicate of item 1
        {
            "id": "1-dup",
            "content": {
                "title": "Reliance reports strong profit growth and record revenue",
                "pubDate": recent_iso,
                "canonicalUrl": {"url": "https://example.com/news/1"},
                "provider": {"displayName": "Reuters"},
            },
        },
        # Sponsored ad - must be skipped
        {
            "id": "ad-1",
            "ad": [{"slot": "top"}],
            "content": {
                "title": "Sponsored ad headline",
                "pubDate": recent_iso,
            },
        },
        # Stale article (>30 days) - must be filtered out
        {
            "id": "old-1",
            "content": {
                "title": "Old article from 45 days ago",
                "pubDate": stale_iso,
                "clickThroughUrl": {"url": "https://example.com/news/old"},
                "provider": {"displayName": "OldWire"},
            },
        },
        # Missing date - must NOT get fabricated today's timestamp
        {
            "id": "nodate",
            "content": {
                "title": "Undated article should be excluded",
                "canonicalUrl": {"url": "https://example.com/news/nodate"},
            },
        },
        # Legacy flat schema item (recent)
        {
            "title": "Market analysts cautious on margin decline",
            "link": "https://example.com/news/legacy",
            "publisher": "Mint",
            "providerPublishTime": int((datetime.now(timezone.utc) - timedelta(days=5)).timestamp()),
        },
    ]


@pytest.fixture(autouse=True)
def reset_state():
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

    main.chatbot_orchestrator = None
    if hasattr(rate_limiter.limiter, "_storage"):
        try:
            rate_limiter.limiter._storage.reset()
        except Exception:
            pass
    yield
    test_engine.dispose()


@pytest.fixture()
def client():
    with TestClient(main.app) as c:
        yield c


def _auth_token(client: TestClient, email="b2@example.com"):
    res = client.post(
        "/auth/register",
        json={"name": "Batch Two", "email": email, "password": "Password123"},
    )
    assert res.status_code == 201
    return res.json()["access_token"]


# -----------------------------------------------------------------------------
# 1. RiskAnalyzer & /api/analyze/risk/{symbol}
# -----------------------------------------------------------------------------
def test_risk_analyzer_var_cvar_no_nan():
    np.random.seed(7)
    prices = 100 * np.cumprod(1 + np.random.normal(0.0008, 0.015, 250))
    df = _make_ohlcv(prices)
    report = RiskAnalyzer(df).generate_risk_report()

    _assert_no_nan_or_inf(report)
    var_info = report["var_analysis"]
    assert var_info["var_95"] is not None
    assert var_info["cvar_95"] is not None
    assert var_info["cvar_95"] <= var_info["var_95"]

    # Strict JSON dump succeeds (allow_nan=False)
    json.dumps(report, allow_nan=False)

    # Custom confidence level sets var/cvar without mislabeling var_95
    var99 = RiskAnalyzer(df).calculate_var_cvar(confidence_level=0.99)
    assert var99["var"] is not None
    assert var99["var_95"] is None
    assert var99["cvar_95"] is None


def test_risk_analyzer_drawdown_recovery_and_rating_math():
    # 100 -> 50 (-50% drawdown) -> 75 (NOT recovered to 100 yet!)
    df_unrecovered = _make_ohlcv([100, 100, 50, 60, 75])
    dd1 = RiskAnalyzer(df_unrecovered).calculate_max_drawdown()
    assert dd1["max_drawdown"] == -50.0
    assert dd1["recovered"] is False
    assert dd1["recovery_days"] is None

    # 100 -> 50 -> 100 (IS recovered!)
    df_recovered = _make_ohlcv([100, 100, 50, 75, 100])
    dd2 = RiskAnalyzer(df_recovered).calculate_max_drawdown()
    assert dd2["max_drawdown"] == -50.0
    assert dd2["recovered"] is True
    assert dd2["recovery_days"] is not None and dd2["recovery_days"] > 0

    # Steady low-vol uptrend must NOT be misclassified as High Risk
    steady = [100 * (1.0005 ** i) for i in range(120)]
    report_safe = RiskAnalyzer(_make_ohlcv(steady)).generate_risk_report()
    assert report_safe["volatility"]["risk_classification"] == "Low"
    assert report_safe["drawdown"]["drawdown_severity"] == "Mild"
    assert report_safe["overall_risk_rating"]["rating"] in ("Low Risk", "Very Low Risk")
    assert 0 <= report_safe["stability"]["stability_score"] <= 100


def test_risk_analyzer_handles_short_and_constant_series():
    short_report = RiskAnalyzer(_make_ohlcv([100.0])).generate_risk_report()
    _assert_no_nan_or_inf(short_report)
    assert short_report["volatility"]["risk_classification"] == "Insufficient Data"
    assert short_report["overall_risk_rating"]["rating"] == "Insufficient Data"

    flat_report = RiskAnalyzer(_make_ohlcv([100.0] * 60)).generate_risk_report()
    _assert_no_nan_or_inf(flat_report)
    assert flat_report["sharpe_ratio"]["sharpe_ratio"] is None


def test_risk_endpoint_success_outage_and_short_history(client: TestClient):
    np.random.seed(1)
    df = _make_ohlcv(100 * np.cumprod(1 + np.random.normal(0.0005, 0.012, 120)))

    mock_ticker = MagicMock()
    mock_ticker.history.return_value = df
    with patch("main.yf.Ticker", return_value=mock_ticker) as mocked:
        res = client.get("/api/analyze/risk/RELIANCE")
        assert res.status_code == 200, res.text
        mocked.assert_called_with("RELIANCE.NS")
        body = res.json()
        assert body["symbol"] == "RELIANCE.NS"
        _assert_no_nan_or_inf(body)
        assert body["var_analysis"]["var_95"] is not None

    # Upstream outage returns 503 (not 500)
    broken_ticker = MagicMock()
    broken_ticker.history.side_effect = RuntimeError("Yahoo down")
    with patch("main.yf.Ticker", return_value=broken_ticker):
        res_out = client.get("/api/analyze/risk/RELIANCE.NS")
        assert res_out.status_code == 503

    # Short history returns 400
    short_ticker = MagicMock()
    short_ticker.history.return_value = _make_ohlcv([100.0] * 10)
    with patch("main.yf.Ticker", return_value=short_ticker):
        res_short = client.get("/api/analyze/risk/RELIANCE.NS")
        assert res_short.status_code == 400


# -----------------------------------------------------------------------------
# 2. Yahoo Finance v2 News & Sentiment API
# -----------------------------------------------------------------------------
def test_parse_yahoo_news_v2_and_legacy():
    parsed = parse_yahoo_news_items(_sample_v2_news(), days=30)
    # Only 2 items survive: 1 v2 recent (deduped, ad/stale/undated removed) + 1 legacy recent
    assert len(parsed) == 2
    assert parsed[0]["publisher"] == "Reuters"
    assert parsed[0]["link"] == "https://example.com/news/1"
    assert parsed[1]["publisher"] == "Mint"
    assert parsed[1]["link"] == "https://example.com/news/legacy"


def test_sentiment_word_boundaries_and_empty_honesty():
    # "again" contains "gain"; "commission" contains "miss" — must NOT match
    sa = SentimentAnalyzer([{"title": "Reviewing commission fees again"}])
    assert sa._extract_keywords("Reviewing commission fees again") == []
    assert sa._keyword_sentiment("Reviewing commission fees again") == (0.0, 0.0)

    empty_report = SentimentAnalyzer([]).generate_sentiment_report()
    assert empty_report["aggregate_sentiment"]["overall_score"] is None
    assert empty_report["aggregate_sentiment"]["overall_label"] == "No Data"
    assert empty_report["price_impact_prediction"]["expected_impact"] == "Unavailable"
    assert empty_report["price_impact_prediction"]["confidence"] == 0


def test_fetch_yahoo_news_statuses():
    assert fetch_yahoo_news("X.NS", raw_fetcher=lambda _s: [])["status"] == "no_data"
    stale_only = [
        {
            "content": {
                "title": "Old item",
                "pubDate": (datetime.now(timezone.utc) - timedelta(days=90)).isoformat().replace("+00:00", "Z"),
            }
        }
    ]
    assert fetch_yahoo_news("X.NS", raw_fetcher=lambda _s: stale_only)["status"] == "no_recent_news"

    def _boom(_s):
        raise RuntimeError("YAHOO DOWN")

    err = fetch_yahoo_news("X.NS", raw_fetcher=_boom)
    assert err["status"] == "unavailable"
    assert err["news"] == []


def test_sentiment_endpoint_v2_empty_and_outage(client: TestClient):
    with patch("main.fetch_yahoo_news", return_value={
        "status": "ok",
        "news": parse_yahoo_news_items(_sample_v2_news(), days=30),
        "total_fetched": 6,
        "error": None,
    }):
        res = client.get("/api/sentiment/RELIANCE")
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["status"] == "ok"
        assert body["symbol"] == "RELIANCE.NS"
        assert body["news_count"] == 2
        assert body["latest_news"][0]["publisher"] == "Reuters"
        _assert_no_nan_or_inf(body)

    with patch("main.fetch_yahoo_news", return_value={
        "status": "no_data", "news": [], "total_fetched": 0, "error": None
    }):
        res_empty = client.get("/api/sentiment/RELIANCE.NS")
        assert res_empty.status_code == 200
        b = res_empty.json()
        assert b["status"] == "no_data"
        assert b["aggregate_sentiment"]["overall_score"] is None
        assert b["price_impact_prediction"]["confidence"] == 0

    with patch("main.fetch_yahoo_news", return_value={
        "status": "unavailable", "news": [], "total_fetched": 0, "error": "Yahoo down"
    }):
        res_down = client.get("/api/sentiment/RELIANCE.NS")
        assert res_down.status_code == 503


def test_regime_endpoint_outage_returns_503(client: TestClient):
    broken = MagicMock()
    broken.history.side_effect = RuntimeError("Yahoo down")
    with patch("main.yf.Ticker", return_value=broken):
        res = client.get("/api/regime/current")
        assert res.status_code == 503


# -----------------------------------------------------------------------------
# 3. IntentClassifier & Chatbot Connected Engines
# -----------------------------------------------------------------------------
def test_intent_classifier_fixes():
    ic = IntentClassifier()

    risk_q = ic.classify("How risky is my portfolio?")
    assert risk_q.intent_type == "RISK_ASSESSMENT"
    assert "ticker" not in risk_q.entities

    stock_risk = ic.classify("What is the risk of RELIANCE?")
    assert stock_risk.intent_type == "RISK_ASSESSMENT"
    assert stock_risk.entities.get("ticker") == "RELIANCE.NS"

    # No false substring matches
    assert ic._extract_ticker("TATAMOTORS looks strong") == "TATAMOTORS.NS"
    assert ic._extract_ticker("Tell me about it") is None
    assert ic._extract_ticker("Switch my allocation") is None

    # Amount extraction without ₹ symbol
    inv = ic.classify("Where should I invest 50000?")
    assert inv.intent_type == "INVESTMENT_PLANNING"
    assert inv.entities.get("amount") == 50000.0

    # Market overview must not inherit last_ticker from context
    mkt = ic.classify("What's the market outlook?", context={"last_ticker": "TCS.NS"})
    assert mkt.intent_type == "MARKET_OVERVIEW"
    assert "ticker" not in mkt.entities


def test_chatbot_risk_assessment_and_connected_engines():
    np.random.seed(42)
    sample_hist = {
        "TCS.NS": _make_ohlcv(3500 * np.cumprod(1 + np.random.normal(0.0007, 0.014, 150))),
        "INFY.NS": _make_ohlcv(1500 * np.cumprod(1 + np.random.normal(0.0004, 0.016, 150))),
        "^NSEI": _make_ohlcv(22000 * np.cumprod(1 + np.random.normal(0.0006, 0.009, 220))),
        "^BSESN": _make_ohlcv(73000 * np.cumprod(1 + np.random.normal(0.0006, 0.009, 220))),
        "^NSEBANK": _make_ohlcv(48000 * np.cumprod(1 + np.random.normal(0.0005, 0.011, 220))),
    }

    def fake_pred(ticker, _buy_price):
        return {
            "predictions": {
                "Target_7D": "₹3600.00", "Return_7D": "+2.5%",
                "Target_30D": "₹3700.00", "Return_30D": "+5.0%",
                "Action": "BUY", "Long_Term": "BULLISH",
                "Model_Accuracy_7D": "60.0%", "Confidence_7D": "MEDIUM",
            },
            "technical_indicators": {"RSI": "45.0", "MACD": "2.1", "Stochastic_K": "50.0", "ADX": "22.0", "Volume_Ratio": "1.1x"},
            "overview": {"Current Price": "₹3500.00"},
            "sentiment_summary": {"status": "unavailable", "label": "News Service Unavailable", "score": None, "total_news": 0},
            "verdict": "HOLD ✋", "confidence": 55, "verdict_class": "wait",
            "pros": ["Price > 50-Day SMA"], "cons": ["Low volume"],
        }

    orch = ChatOrchestrator(
        prediction_fn=fake_pred,
        risk_analyzer=RiskAnalyzer,
        market_regime=MarketRegimeDetector,
        sentiment_analyzer=SentimentAnalyzer,
        portfolio_optimizer=PortfolioOptimizer,
        goal_planner=GoalPlanner,
        history_fetcher=lambda sym: sample_hist.get(sym, pd.DataFrame()),
        news_fetcher=lambda _sym: {
            "status": "ok",
            "news": parse_yahoo_news_items(_sample_v2_news(), days=30),
            "total_fetched": 6,
            "error": None,
        },
    )

    # 1. Portfolio RISK_ASSESSMENT (previously crashed with KeyError: slice(None, 3, None))
    portfolio = {
        "holdings": [
            {"ticker": "TCS.NS", "quantity": 10, "avg_price": 3400},
            {"ticker": "INFY.NS", "quantity": 15, "avg_price": 1450},
        ]
    }
    res_risk = orch.process_query("How risky is my portfolio?", session_id="s_risk", user_portfolio=portfolio, owner_user_id=1)
    assert res_risk["action"] == "RISK_REVIEW"
    assert isinstance(res_risk["risks"], list)
    assert "Risk Assessment" in res_risk["response"]
    assert "Estimated Portfolio Volatility" in res_risk["response"]
    assert "My verdict: RISK_REVIEW" not in res_risk["response"]

    # 2. Single stock RISK_ASSESSMENT
    res_stock_risk = orch.process_query("What is the risk of TCS?", session_id="s_risk2", owner_user_id=1)
    assert res_stock_risk["action"] == "RISK_REVIEW"
    assert "Annual Volatility" in res_stock_risk["response"]
    assert "95% Daily VaR / CVaR" in res_stock_risk["response"]

    # 3. MARKET_OVERVIEW uses ^NSEI / benchmarks (not NIFTY50.NS)
    res_mkt = orch.process_query("What's the market outlook?", session_id="s_mkt", owner_user_id=1)
    assert res_mkt["action"] == "MARKET_INFO"
    assert "NIFTY 50" in res_mkt["response"]
    assert "SENSEX" in res_mkt["response"]

    # 4. INVESTMENT_PLANNING uses real GoalPlanner (not hardcoded 50/30/20)
    res_inv = orch.process_query("Where should I invest ₹100,000?", session_id="s_inv", owner_user_id=1)
    assert res_inv["action"] == "INVESTMENT_PLAN"
    assert "Equity: **60%**" in res_inv["response"]
    assert "Debt: **35%**" in res_inv["response"]
    assert "Cash: **5%**" in res_inv["response"]

    # 5. STOCK_ANALYSIS handles unavailable sentiment (score=None) without TypeError & enriches from news_fetcher
    res_stk = orch.process_query("Analyze TCS", session_id="s_stk", owner_user_id=1)
    assert res_stk["action"] in ("BUY", "HOLD", "STRONG_BUY")
    assert "Annual Volatility" in res_stk["response"]

    # 6. Defensive _format_risks handles legacy dict input safely
    formatted = orch._format_risks({"diversification": 2, "note": "low"})
    assert len(formatted) == 2

    # 7. Graceful unavailable market overview (no fabricated 'Mixed')
    orch_down = ChatOrchestrator(
        prediction_fn=fake_pred,
        risk_analyzer=RiskAnalyzer,
        market_regime=MarketRegimeDetector,
        sentiment_analyzer=SentimentAnalyzer,
        portfolio_optimizer=PortfolioOptimizer,
        goal_planner=GoalPlanner,
        history_fetcher=lambda _sym: pd.DataFrame(),
    )
    res_down = orch_down.process_query("What's the market outlook?", session_id="s_down", owner_user_id=1)
    assert res_down["action"] == "MARKET_INFO"
    assert "unavailable" in res_down["response"].lower()


def test_chat_endpoint_risk_assessment_integration(client: TestClient):
    token = _auth_token(client)
    with patch("main._fetch_real_history_1y", return_value=pd.DataFrame()):
        res = client.post(
            "/api/chat/advisor",
            json={
                "message": "How risky is my portfolio?",
                "session_id": "s_api_risk",
                "user_portfolio": {"holdings": [{"symbol": "TCS.NS", "qty": 5, "avg": 3500}]},
            },
            headers={"Authorization": f"Bearer {token}"},
        )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["action"] == "RISK_REVIEW"
    assert "Risk Assessment" in body["response"]
    assert isinstance(body["risks"], list)


def test_analytics_html_sentiment_safety(client: TestClient):
    html = client.get("/analytics").text
    assert "encodeURIComponent(symbol)" in html
    assert "esc(news.title)" in html
    assert "'N/A'" in html
