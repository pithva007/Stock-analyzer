# Stock Analyzer AI

AI-powered stock analysis, portfolio management, and Indian market tracking platform built with FastAPI, SQLAlchemy, yfinance, and modular analytics/ML engines.

## Quick Start

```bash
cd /Users/khushpithva/Documents/Projects/Stock-analyzer

# Install dependencies
pip install -r requirements.txt

# Configure environment variables (change SECRET_KEY for production)
cp .env.example .env

# Initialize database (including auth tables)
python3 init_auth_db.py

# Start the server
uvicorn main:app --reload --host 0.0.0.0 --port 8000
# or: python3 main.py
```

Or run `./quickstart.sh` to create a virtual environment, install dependencies, copy `.env.example`, and start the server interactively.

**Access Points**
- Main Dashboard: http://localhost:8000
- Analytics Hub: http://localhost:8000/analytics
- Swagger UI: http://localhost:8000/api/docs
- ReDoc: http://localhost:8000/api/redoc
- Health Check: http://localhost:8000/health
- Financial Disclaimer: http://localhost:8000/disclaimer

---

## Core Features

1. **Smart Trading Signals** (`POST /api/analyze/signal`) — BUY/HOLD/SELL recommendations with confidence scoring (RSI, MACD, moving averages).
2. **Risk & Volatility Analysis** (`GET /api/analyze/risk/{symbol}`) — Volatility, maximum drawdown, Sharpe ratio, stability scoring.
3. **Portfolio Optimization (MPT)** (`POST /api/optimize/portfolio`) — Max Sharpe ratio, minimum volatility, and efficient frontier allocations.
4. **Investment Goal Planner** (`POST /api/plan/goal`) — Horizon- and risk-based asset allocation.
5. **Stock Comparison** (`POST /api/compare/stocks`) — Side-by-side comparison across fundamentals, growth, and risk metrics.
6. **News & Sentiment Analysis** (`GET /api/sentiment/{symbol}`) — VADER sentiment scoring and news aggregation.
7. **Market Regime Detection** (`GET /api/regime/current`) — Bull/Bear/Sideways classification.
8. **Explainable AI** (`explainability/explainer.py`) — SHAP feature importance when installed, with fallback to simple feature importance.
9. **Strategy Backtesting** (`POST /api/backtest/strategy`) — Historical strategy evaluation and equity metrics.
10. **Live Market Data & WebSocket** (`GET /api/market/status`, `GET /api/live/price/{ticker}`, `WS /ws/live/{ticker}`, intraday indicator/signal endpoints).
11. **Investment Advisor Chatbot** (`POST /api/chat/advisor`) — Intent classification, analytics routing, decision synthesis, and template-based NLG. See [CHATBOT_ARCHITECTURE.md](CHATBOT_ARCHITECTURE.md).
12. **ML Prediction Module** (`POST /api/ml/predict`, `GET /api/ml/models/info`, `GET /api/ml/health`) — Isolated multimodal module (XGBoost, LSTM fusion, optional FinBERT). See [ml_prediction/README.md](ml_prediction/README.md).
13. **Indian Market Indices API** (`/api/v1/india/indices/*`) — 31 configured NSE/BSE indices with 5-minute caching, stale fallback, IST timestamps, and Indian ₹ formatting.

---

## Authentication, Security & Rate Limiting

- **JWT Auth** (`auth/`): Bcrypt password hashing, OAuth2 Bearer tokens (`ACCESS_TOKEN_EXPIRE_MINUTES`, default 60).
- **Auth Endpoints**:
  - `POST /auth/register` — Register a new user
  - `POST /auth/login` — Authenticate and receive a JWT token
  - `GET /auth/me` — Get current user profile (protected)
  - `PUT /auth/me` — Update current user profile (protected)
  - `POST /auth/change-password` — Change password (protected)
- **Protected & Rate-Limited Endpoints** (defaults via `config.py`):
  - `POST /api/chat/advisor` — JWT required, `CHATBOT_RATE_LIMIT` (`10/minute`)
  - `POST /api/optimize/portfolio` — JWT required, `GENERAL_RATE_LIMIT` (`60/minute`)
  - `POST /api/compare/stocks` — JWT required, `GENERAL_RATE_LIMIT` (`60/minute`)
  - `POST /api/backtest/strategy` — JWT required, `ML_RATE_LIMIT` (`10/minute`)
  - `POST /api/ml/predict` — JWT required, `ML_RATE_LIMIT` (`10/minute`)
  - `/`, `/disclaimer`, `/analytics` — public, `GENERAL_RATE_LIMIT` (`60/minute`)
- **Input Validation** (`auth/validators.py`):
  - Ticker pattern: `^(?=.*[A-Z])[A-Z0-9][A-Z0-9&-]{0,19}(\.[A-Z]{1,2})?$` (supports US tickers like `AAPL` and Indian NSE/BSE tickers like `RELIANCE.NS`, `M&M.NS`, `BAJAJ-AUTO.NS`, `3MINDIA.NS`).
  - Date range checks, file upload max size (5 MB), password strength validation.
- **Disclaimer Header**: All HTTP responses include `X-Financial-Disclaimer`.

### Quick Auth Example

```bash
# Register
curl -X POST "http://localhost:8000/auth/register" \
  -H "Content-Type: application/json" \
  -d '{"name": "Test User", "email": "test@example.com", "password": "SecurePass123"}'

# Login and capture token
TOKEN=$(curl -s -X POST "http://localhost:8000/auth/login" \
  -H "Content-Type: application/json" \
  -d '{"email": "test@example.com", "password": "SecurePass123"}' \
  | jq -r '.access_token')

# Call a protected endpoint
curl -X GET "http://localhost:8000/auth/me" \
  -H "Authorization: Bearer $TOKEN"
```

### Key Environment Variables (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./portfolio.db` | SQLAlchemy DB URL (SQLite or PostgreSQL) |
| `SECRET_KEY` | dev placeholder | JWT signing key (must change in production) |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `60` | JWT expiration window |
| `REDIS_URL` | `redis://localhost:6379` | Reserved for planned Redis caching |
| `API_HOST` / `API_PORT` | `0.0.0.0` / `8000` | Server bind address and port |
| `ALLOWED_ORIGINS` | `http://localhost:3000,http://localhost:8000` | CORS allowed origins |
| `GENERAL_RATE_LIMIT` | `60/minute` | General rate limit |
| `ML_RATE_LIMIT` | `10/minute` | ML/backtest rate limit |
| `CHATBOT_RATE_LIMIT` | `10/minute` | Chatbot rate limit |

---

## Indian Market Indices API

Mounted at `/api/v1/india/indices` (`routers/indices_router.py`, backed by `analytics/indian_indices.py`).

| Endpoint | Description |
|---|---|
| `GET /api/v1/india/indices/all` | Fetch all indices (optional `?category=broad_market\|sectoral\|volatility\|market_cap`) |
| `GET /api/v1/india/indices/{index_key}` | Single index details (e.g. `NIFTY_50`, `SENSEX`, `NIFTY_BANK`) |
| `GET /api/v1/india/indices/sector/all` | Sectoral indices grouped by sector |
| `GET /api/v1/india/indices/compare?symbols=` | Compare indices (e.g. `NIFTY_50,SENSEX,NIFTY_BANK`) |
| `GET /api/v1/india/indices/heatmap` | Sector performance heatmap data |
| `GET /api/v1/india/indices/overview` | Key indices and market breadth summary |
| `GET /api/v1/india/indices/list` | List all configured index keys |

> **Data coverage note**: 31 indices are configured, though several NSE sectoral/midcap/smallcap tickers are unavailable or intermittent on the public yfinance API. Reliable benchmarks include `NIFTY 50` (`^NSEI`), `SENSEX` (`^BSESN`), `NIFTY 100` (`^CNX100`), `NIFTY BANK` (`^NSEBANK`), `NIFTY IT` (`^CNXIT`), and `INDIA VIX` (`^INDIAVIX`). Cached responses fall back to stale cache (`data_stale: true`) on fetch failure.

---

## Testing

```bash
# Auth security & validator unit checks (no server required)
python3 test_step1.py

# Indian indices analytics module check
python3 test_indian_indices.py

# Indian indices HTTP endpoint checks (server must be running)
python3 test_api_endpoints.py
./test_api_examples.sh

# Analytics modules demo (update hardcoded sys.path if needed)
python3 demo_test.py
```

---

## Project Structure

```
Stock-analyzer/
├── main.py                    # FastAPI app, routes, WebSocket, middleware
├── config.py                  # Environment-based settings
├── database.py                # SQLAlchemy engine & session setup
├── models.py / schemas.py     # Core ORM models & Pydantic schemas
├── init_auth_db.py            # Initialize database + auth tables
├── auth/                      # JWT auth, rate limiter, validators
├── routers/                   # indices_router.py (/api/v1/india/indices/*)
├── analytics/                 # Signals, risk, MPT, regime, sentiment, indices, live data
├── chatbot/                   # Orchestrator, intent, router, synthesizer, decision engine, NLG
├── explainability/            # SHAP / feature-importance explainer
├── ml_prediction/             # Isolated multimodal ML module (see ml_prediction/README.md)
├── templates/                 # index.html, analytics.html, chatbot.js, live_session.js
├── Data/                      # Sample portfolio Excel/PDF/CSV files
├── CHATBOT_ARCHITECTURE.md    # Chatbot architecture & scoring details
└── README.md                  # This file
```

---

## Documentation

- [CHATBOT_ARCHITECTURE.md](CHATBOT_ARCHITECTURE.md) — Live Market Guidance Chatbot design and decision synthesis
- [ml_prediction/README.md](ml_prediction/README.md) — Multimodal ML prediction module setup, models, and serving

---

## Roadmap (Not Yet Implemented)

- **Infrastructure**: PostgreSQL migration, Redis caching, Celery async background tasks, Docker deployment
- **Frontend & Testing**: Login/register UI pages, comprehensive automated test suite (including `ml_prediction/tests/`)
- **Indian Market**: NIFTY 50 constituent stocks/screener/gainers-losers, multi-index WebSocket streaming, F&O options chain (PCR/Max Pain/OI), FII/DII data & Indian market news

---

## Disclaimer

For educational and research purposes only. Nothing on this platform constitutes financial, investment, tax, or legal advice.
