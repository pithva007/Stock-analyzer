"""
Batch 1 test suite: Core Application, DB Init, Multi-User Auth, Security,
Chat Session Isolation, Saved Portfolio Isolation, Upload Validation, and Frontend Wiring.

Uses an isolated temporary SQLite database so tests never touch portfolio.db.
"""
from datetime import timedelta
import io
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

# Configure a temporary database before importing app modules
_TMP_DIR = tempfile.TemporaryDirectory(prefix="stock_analyzer_b1_")
_TMP_DB_PATH = os.path.join(_TMP_DIR.name, "test_portfolio.db")
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB_PATH}"

import config
import database
import main
from auth import models as auth_models
from auth import rate_limiter, security
from auth.models import AuthUser


@pytest.fixture(autouse=True)
def reset_db_and_limiter():
    """Ensure every test starts with a clean temp database and reset rate limiter."""
    test_engine = create_engine(
        f"sqlite:///{_TMP_DB_PATH}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    # Point app database module & auth dependency at the isolated test DB
    database.engine = test_engine
    database.SessionLocal = TestingSessionLocal
    security.SessionLocal = TestingSessionLocal

    import models as core_models  # noqa: F401
    database.Base.metadata.drop_all(bind=test_engine)
    database.Base.metadata.create_all(bind=test_engine)

    # Reset in-memory chat sessions and slowapi counters
    main.chatbot_orchestrator = None
    if hasattr(rate_limiter.limiter, "_storage"):
        try:
            rate_limiter.limiter._storage.reset()
        except Exception:
            pass

    yield test_engine, TestingSessionLocal

    test_engine.dispose()


@pytest.fixture()
def client():
    with TestClient(main.app) as c:
        yield c


def _register(client: TestClient, name="Alice Investor", email="alice@example.com", password="Password123"):
    return client.post(
        "/auth/register",
        json={"name": name, "email": email, "password": password},
    )


def _auth_header(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_init_db_creates_required_tables(reset_db_and_limiter):
    test_engine, _ = reset_db_and_limiter
    inspector = inspect(test_engine)
    tables = set(inspector.get_table_names())
    assert "auth_users" in tables
    assert "user_portfolios" in tables
    assert "users" in tables
    assert "portfolio" in tables
    cols = {c["name"] for c in inspector.get_columns("auth_users")}
    assert {"id", "name", "email", "hashed_password", "is_active", "token_version"}.issubset(cols)


def test_production_security_validation():
    s = config.Settings()
    s.ENVIRONMENT = "production"
    s.SECRET_KEY = config.INSECURE_DEFAULT_SECRET_KEY
    s.ALLOWED_ORIGINS = ["https://example.com"]
    with pytest.raises(RuntimeError):
        s.validate_security()

    s.SECRET_KEY = "short"
    with pytest.raises(RuntimeError):
        s.validate_security()

    s.SECRET_KEY = "a" * 48
    s.ALLOWED_ORIGINS = ["*"]
    with pytest.raises(RuntimeError):
        s.validate_security()

    s.ALLOWED_ORIGINS = ["https://example.com"]
    s.validate_security()


def test_register_login_and_me_flow(client: TestClient):
    res = _register(client, name="  Alice Tester  ", email="Alice@Example.COM", password="Password123")
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["token_type"] == "bearer"
    assert body["user"]["email"] == "alice@example.com"
    assert body["user"]["name"] == "Alice Tester"
    token = body["access_token"]

    # Case-insensitive duplicate email rejected
    dup = _register(client, name="Alice Two", email="alice@example.com", password="Password123")
    assert dup.status_code == 400

    # Weak password rejected
    weak = _register(client, name="Weak User", email="weak@example.com", password="weakpassword")
    assert weak.status_code == 422

    # Whitespace-only name rejected
    blank = _register(client, name="   ", email="blank@example.com", password="Password123")
    assert blank.status_code == 422

    # Password over 72 UTF-8 bytes rejected
    long_pw = _register(client, name="Long Pw", email="long@example.com", password="Aa1" + "é" * 40)
    assert long_pw.status_code == 422

    # /auth/me works with Bearer token
    me = client.get("/auth/me", headers=_auth_header(token))
    assert me.status_code == 200
    assert me.json()["email"] == "alice@example.com"
    assert "hashed_password" not in me.json()

    # JSON login works (case-insensitive)
    login_ok = client.post("/auth/login", json={"email": "ALICE@example.com", "password": "Password123"})
    assert login_ok.status_code == 200
    assert login_ok.json()["access_token"]

    # Wrong password and unknown user return identical 401 message
    bad_pw = client.post("/auth/login", json={"email": "alice@example.com", "password": "WrongPassword1"})
    unknown = client.post("/auth/login", json={"email": "nobody@example.com", "password": "WrongPassword1"})
    assert bad_pw.status_code == 401 and unknown.status_code == 401
    assert bad_pw.json()["detail"] == unknown.json()["detail"]

    # OAuth2 form-encoded login (/auth/token) for Swagger Authorize
    form_ok = client.post(
        "/auth/token",
        data={"username": "alice@example.com", "password": "Password123"},
    )
    assert form_ok.status_code == 200
    assert form_ok.json()["token_type"] == "bearer"


def test_inactive_user_rejected_on_login_and_me(client: TestClient, reset_db_and_limiter):
    _, TestingSessionLocal = reset_db_and_limiter
    reg = _register(client)
    token = reg.json()["access_token"]

    db = TestingSessionLocal()
    try:
        user = db.query(AuthUser).filter(AuthUser.email == "alice@example.com").first()
        user.is_active = False
        db.commit()
    finally:
        db.close()

    assert client.post("/auth/login", json={"email": "alice@example.com", "password": "Password123"}).status_code == 401
    assert client.post("/auth/token", data={"username": "alice@example.com", "password": "Password123"}).status_code == 401
    assert client.get("/auth/me", headers=_auth_header(token)).status_code == 401


def test_invalid_and_expired_tokens_rejected(client: TestClient):
    _register(client)
    assert client.get("/auth/me").status_code == 401
    assert client.get("/auth/me", headers=_auth_header("not.a.real.jwt")).status_code == 401

    expired = security.create_access_token(
        {"sub": "alice@example.com", "uid": 1, "tv": 1},
        expires_delta=timedelta(seconds=-5),
    )
    assert client.get("/auth/me", headers=_auth_header(expired)).status_code == 401


def test_profile_update_reissues_token_and_keeps_uid_valid(client: TestClient):
    reg = _register(client)
    token = reg.json()["access_token"]

    # Name-only update works and old token stays valid
    res_name = client.put("/auth/me", json={"name": "Alice Updated"}, headers=_auth_header(token))
    assert res_name.status_code == 200
    assert res_name.json()["name"] == "Alice Updated"
    assert client.get("/auth/me", headers=_auth_header(token)).json()["name"] == "Alice Updated"

    # Email change returns a refreshed token AND old token still resolves via immutable uid
    res_email = client.put("/auth/me", json={"email": "NewAlice@Example.com"}, headers=_auth_header(token))
    assert res_email.status_code == 200
    assert res_email.json()["email"] == "newalice@example.com"
    new_token = res_email.json()["access_token"]
    assert new_token
    assert client.get("/auth/me", headers=_auth_header(token)).json()["email"] == "newalice@example.com"
    assert client.get("/auth/me", headers=_auth_header(new_token)).json()["email"] == "newalice@example.com"


def test_change_password_and_logout_revoke_old_tokens(client: TestClient):
    reg = _register(client)
    old_token = reg.json()["access_token"]

    # Same password rejected
    same = client.post(
        "/auth/change-password",
        json={"old_password": "Password123", "new_password": "Password123"},
        headers=_auth_header(old_token),
    )
    assert same.status_code == 400

    # Wrong current password rejected
    wrong = client.post(
        "/auth/change-password",
        json={"old_password": "WrongPassword1", "new_password": "NewPassword456"},
        headers=_auth_header(old_token),
    )
    assert wrong.status_code == 400

    # Valid change returns fresh token and revokes old token
    changed = client.post(
        "/auth/change-password",
        json={"old_password": "Password123", "new_password": "NewPassword456"},
        headers=_auth_header(old_token),
    )
    assert changed.status_code == 200
    fresh_token = changed.json()["access_token"]
    assert client.get("/auth/me", headers=_auth_header(old_token)).status_code == 401
    assert client.get("/auth/me", headers=_auth_header(fresh_token)).status_code == 200

    # Logout revokes fresh_token server-side
    out = client.post("/auth/logout", headers=_auth_header(fresh_token))
    assert out.status_code == 200
    assert client.get("/auth/me", headers=_auth_header(fresh_token)).status_code == 401


def test_protected_endpoints_require_auth(client: TestClient):
    calls = [
        ("POST", "/api/chat/advisor", {"json": {"message": "Hi", "session_id": "s1"}}),
        ("GET", "/api/chat/history/s1", {}),
        ("DELETE", "/api/chat/session/s1", {}),
        ("POST", "/api/optimize/portfolio", {"json": {"tickers": ["TCS.NS", "INFY.NS"], "capital": 100000}}),
        ("POST", "/api/compare/stocks", {"json": {"tickers": ["TCS.NS", "INFY.NS"]}}),
        ("POST", "/api/backtest/strategy", {"json": {"ticker": "TCS.NS", "strategy": "ma_crossover"}}),
        ("POST", "/api/ml/predict?ticker=TCS.NS", {}),
        ("GET", "/api/portfolio", {}),
        ("PUT", "/api/portfolio", {"json": {"holdings": []}}),
    ]
    for method, path, kwargs in calls:
        res = client.request(method, path, **kwargs)
        assert res.status_code == 401, f"{method} {path} returned {res.status_code}"


def test_multi_user_portfolio_isolation(client: TestClient):
    tok_a = _register(client, name="Alice", email="alice@example.com").json()["access_token"]
    tok_b = _register(client, name="Bob", email="bob@example.com").json()["access_token"]

    save_a = client.put(
        "/api/portfolio",
        json={
            "holdings": [
                {"symbol": "TCS.NS", "qty": 5, "avg": 3500},
                {"symbol": "tcs.ns", "qty": 5, "avg": 3700},
                {"symbol": "INFY.NS", "qty": 10, "avg": 1500},
            ]
        },
        headers=_auth_header(tok_a),
    )
    assert save_a.status_code == 200
    assert save_a.json()["saved_count"] == 2

    got_a = client.get("/api/portfolio", headers=_auth_header(tok_a)).json()["holdings"]
    got_b = client.get("/api/portfolio", headers=_auth_header(tok_b)).json()["holdings"]
    assert len(got_a) == 2
    tcs = next(h for h in got_a if h["symbol"] == "TCS.NS")
    assert tcs["qty"] == 10
    assert tcs["avg"] == 3600
    assert got_b == []


def test_multi_user_chat_session_isolation(client: TestClient):
    tok_a = _register(client, name="Alice", email="alice@example.com").json()["access_token"]
    tok_b = _register(client, name="Bob", email="bob@example.com").json()["access_token"]

    # Send a non-network market/help query that initializes session s_shared for Alice
    res_a = client.post(
        "/api/chat/advisor",
        json={"message": "hello", "session_id": "s_shared"},
        headers=_auth_header(tok_a),
    )
    assert res_a.status_code == 200

    # Alice can read her session history; Bob gets 403 on advisor, history, and delete
    assert client.get("/api/chat/history/s_shared", headers=_auth_header(tok_a)).status_code == 200
    assert client.post(
        "/api/chat/advisor",
        json={"message": "hello", "session_id": "s_shared"},
        headers=_auth_header(tok_b),
    ).status_code == 403
    assert client.get("/api/chat/history/s_shared", headers=_auth_header(tok_b)).status_code == 403
    assert client.delete("/api/chat/session/s_shared", headers=_auth_header(tok_b)).status_code == 403

    # Alice can delete her own session
    assert client.delete("/api/chat/session/s_shared", headers=_auth_header(tok_a)).status_code == 200


def test_upload_validation(client: TestClient):
    # Disallowed extension rejected
    bad_ext = client.post(
        "/upload",
        files={"file": ("malware.exe", io.BytesIO(b"MZ"), "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    # Oversized file (>5MB) rejected
    big_csv = b"Symbol,Qty,Avg Price\n" + b"TCS,1,3500\n" * 600_000
    assert len(big_csv) > 5 * 1024 * 1024
    too_big = client.post(
        "/upload",
        files={"file": ("big.csv", io.BytesIO(big_csv), "text/csv")},
    )
    assert too_big.status_code == 400

    # Valid CSV passes validation and parses cleanly
    valid_csv = b"Symbol,Qty,Avg Price\nTCS,5,3500\nINFY,10,1500\n"
    ok = client.post(
        "/upload",
        files={"file": ("holdings.csv", io.BytesIO(valid_csv), "text/csv")},
    )
    assert ok.status_code == 200
    assert ok.json()["parsed_count"] == 2


def test_auth_rate_limiting_triggers_429(client: TestClient):
    statuses = []
    for _ in range(12):
        r = client.post("/auth/login", json={"email": "nobody@example.com", "password": "Password123"})
        statuses.append(r.status_code)
    assert 429 in statuses, f"Expected 429 in {statuses}"


def test_frontend_auth_wiring(client: TestClient):
    for route in ["/", "/analytics", "/templates/auth.js", "/templates/chatbot.js"]:
        r = client.get(route)
        assert r.status_code == 200, f"{route} returned {r.status_code}"

    index_html = client.get("/").text
    analytics_html = client.get("/analytics").text
    chatbot_js = client.get("/templates/chatbot.js").text

    assert "/templates/auth.js" in index_html
    assert 'id="authNavSlot"' in index_html
    assert "window.getPortfolioData" in index_html

    assert "/templates/auth.js" in analytics_html
    assert 'id="authNavSlot"' in analytics_html
    assert analytics_html.count("window.auth.authFetch") >= 3

    assert "window.auth.authFetch" in chatbot_js
    assert "window.getPortfolioData" in chatbot_js
    assert "escapeHtml(message)" in chatbot_js

    # Ensure auth_users schema file exists and has no placeholder secret fallback
    assert "your-secret-key-please-change-in-production" not in Path("auth/security.py").read_text()
