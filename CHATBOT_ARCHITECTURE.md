# Live Market Guidance Chatbot - Architecture Documentation

## 📋 Executive Summary

The Live Market Guidance Chatbot is an intelligent conversational assistant integrated into the AI-Powered Personal Investment Advisor platform. It provides real-time, personalized, and explainable investment guidance by orchestrating multiple analytics engines.

---

## 🏗️ System Architecture Design

```mermaid
graph TB
    subgraph "Frontend Layer"
        A[Chat Widget<br/>chatbot.js] --> B[REST API Calls]
    end
    
    subgraph "API Gateway"
        B --> C[FastAPI Router<br/>main.py]
    end
    
    subgraph "Chat Orchestrator Layer"
        C --> D[ChatOrchestrator]
        D --> E[IntentClassifier]
        D --> F[QueryRouter]
        D --> G[ResponseSynthesizer]
        D --> H[NLGGenerator]
    end
    
    subgraph "Analytics Engines"
        F --> I[ML Prediction Engine]
        F --> J[Risk Analyzer]
        F --> K[Market Regime Detector]
        F --> L[Sentiment Analyzer]
        F --> M[Portfolio Optimizer]
        F --> N[Trading Signals Engine]
    end
    
    subgraph "Data Layer"
        I --> O[(yfinance API)]
        J --> O
        K --> O
        L --> P[(News API)]
        M --> O
    end
    
    subgraph "Explainability Layer"
        G --> Q[ExplainabilityEngine]
        Q --> R[SHAP/Feature Importance]
    end
    
    H --> S[Response with<br/>Explanation + Disclaimer]
    S --> A
```

---

## 🔄 Data Flow Diagram

```mermaid
sequenceDiagram
    participant User
    participant ChatWidget as Chat Widget
    participant API as FastAPI
    participant Orchestrator as ChatOrchestrator
    participant Intent as IntentClassifier
    participant Router as QueryRouter
    participant Analytics as Analytics Engines
    participant Synthesizer as ResponseSynthesizer
    participant NLG as NLGGenerator
    
    User->>ChatWidget: "Should I buy TCS today?"
    ChatWidget->>API: POST /api/chat/advisor
    API->>Orchestrator: process_query()
    
    Orchestrator->>Intent: classify(query, context)
    Intent-->>Orchestrator: Intent(BUY_RECOMMENDATION, ticker=TCS)
    
    Orchestrator->>Router: route(intent, entities, portfolio)
    
    par Analytics Aggregation
        Router->>Analytics: get_prediction(TCS)
        Router->>Analytics: get_risk_metrics(TCS)
        Router->>Analytics: get_market_regime()
        Router->>Analytics: get_sentiment(TCS)
    end
    
    Analytics-->>Router: Aggregated Analytics Data
    Router-->>Orchestrator: analytics_data
    
    Orchestrator->>Synthesizer: synthesize(analytics, intent)
    Synthesizer-->>Orchestrator: decision + confidence + factors
    
    Orchestrator->>NLG: generate(decision, intent, entities)
    NLG-->>Orchestrator: Natural Language Response
    
    Orchestrator-->>API: Response JSON
    API-->>ChatWidget: Display Response
    ChatWidget-->>User: AI Recommendation + Explanation
```

---

## 🧠 Decision Synthesis Algorithm

The Response Synthesizer uses a **multi-factor weighted scoring** approach:

### Scoring Formula

```
Final Score = Σ (Factor Weight × Factor Score × Confidence)
```

### Factor Weights

| Factor | Weight | Source |
|--------|--------|--------|
| ML Prediction Signal | 30% | Price prediction model |
| Technical Indicators | 25% | RSI, MACD, Bollinger |
| Risk Assessment | 20% | Volatility, drawdown |
| Market Regime | 15% | Bull/Bear/Sideways |
| Sentiment Analysis | 10% | News sentiment |

### Decision Thresholds

```python
if final_score >= 70:
    action = "STRONG_BUY"
    confidence = "HIGH"
elif final_score >= 55:
    action = "BUY"
    confidence = "MEDIUM"
elif final_score <= 30:
    action = "STRONG_SELL"
    confidence = "HIGH"
elif final_score <= 45:
    action = "SELL"
    confidence = "MEDIUM"
else:
    action = "HOLD"
    confidence = "MEDIUM"
```

---

## 🧩 Component Implementation

### 1. Intent Classifier (`intent_classifier.py`)

**Purpose:** Detect user intent and extract entities from natural language queries.

**Supported Intents:**
- `BUY_RECOMMENDATION` - "Should I buy TCS?"
- `SELL_RECOMMENDATION` - "Should I sell INFY?"
- `PORTFOLIO_ANALYSIS` - "Analyze my portfolio"
- `RISK_ASSESSMENT` - "How risky is my portfolio?"
- `MARKET_OVERVIEW` - "What's the market doing?"
- `INVESTMENT_PLANNING` - "Where to invest ₹50,000?"
- `EXPLANATION_REQUEST` - "Why did you recommend this?"

**Entity Extraction:**
- Stock ticker symbols (normalized to Yahoo Finance format)
- Investment amounts (₹ with lakh/crore handling)
- Timeframes

### 2. Query Router (`query_router.py`)

**Purpose:** Route queries to appropriate analytics engines and aggregate results.

**Routing Logic:**
```mermaid
flowchart LR
    A[Intent] --> B{Router}
    B -->|BUY/SELL| C[Stock Analytics]
    B -->|PORTFOLIO| D[Portfolio Analytics]
    B -->|RISK| E[Risk Analytics]
    B -->|MARKET| F[Market Analytics]
    B -->|INVEST| G[Investment Plan]
```

### 3. Response Synthesizer (`response_synthesizer.py`)

**Purpose:** Convert multi-source analytics into unified actionable decisions.

**Key Methods:**
- `_synthesize_stock_decision()` - BUY/SELL with confidence
- `_synthesize_portfolio_analysis()` - Portfolio health
- `_synthesize_risk_assessment()` - Risk warnings
- `_synthesize_market_overview()` - Market conditions

### 4. NLG Generator (`nlg_generator.py`)

**Purpose:** Transform structured decisions into natural language responses.

**Template System:**
- Templates for each action type (STRONG_BUY, BUY, HOLD, SELL, STRONG_SELL)
- Dynamic variable injection (ticker, price, factors)
- Risk disclaimer appending
- Follow-up prompt generation

---

## 📡 API Specification

### POST `/api/chat/advisor`

> **Auth & Rate Limit**: Requires a valid JWT Bearer token (`Authorization: Bearer <token>`, obtained from `POST /auth/login`) and is limited by `CHATBOT_RATE_LIMIT` (default `10/minute`).

**Request:**
```json
{
    "message": "Should I buy TCS today?",
    "session_id": "user_123456",
    "user_portfolio": {
        "holdings": [
            {"ticker": "RELIANCE.NS", "quantity": 10, "avg_price": 2500}
        ],
        "cash_balance": 50000
    }
}
```

**Response:**
```json
{
    "response": "✅ **Strong Buy Recommendation for TCS.NS**\n\n...",
    "action": "STRONG_BUY",
    "confidence": 78,
    "insights": ["Golden Cross pattern", "RSI in recovery zone"],
    "risks": ["Market regime is transitioning"],
    "ticker": "TCS.NS",
    "follow_up_prompts": ["What's the risk for TCS?", "Compare with INFY"]
}
```

---

## 📊 Evaluation Methodology

### Accuracy Metrics

| Metric | Measurement | Target |
|--------|-------------|--------|
| Intent Classification | F1 Score | > 85% |
| Recommendation Accuracy | Precision vs actual returns | > 60% |
| Response Relevance | User satisfaction rating | > 4.0/5.0 |

### Backtesting

- Compare chatbot recommendations vs buy-and-hold
- Track signal accuracy over 30-day windows
- Monte Carlo simulation for confidence intervals

### User Studies

- Task completion rate
- Time to decision
- Explanation comprehension

---

## ⚠️ Limitations & Future Scope

### Current Limitations

1. **Pattern-based Intent Classification** - No ML model, limited to predefined patterns
2. **No Real-time Streaming** - Responses are synchronous, not streamed
3. **Single Market Focus** - Optimized for Indian stocks (NSE/BSE)
4. **Limited Context Window** - Session history limited to 10 turns
5. **No LLM Integration** - Uses template-based NLG, not GPT/LLM

### Future Enhancements

1. **LLM Integration** - Use GPT-4 or Claude for more natural responses
2. **Voice Interface** - Speech-to-text for voice queries
3. **Proactive Alerts** - Push notifications for portfolio events
4. **Multi-language Support** - Hindi, Tamil, etc.
5. **Advanced Personalization** - User preference learning
6. **Regulatory Compliance** - SEBI disclaimer automation

---

## 📚 References

1. Markowitz, H. (1952). Portfolio Selection. *The Journal of Finance*
2. Fama, E., French, K. (1993). Common Risk Factors. *Journal of Financial Economics*
3. VADER Sentiment Analysis - Hutto & Gilbert (2014)
4. SHAP Values - Lundberg & Lee (2017)
5. Modern Portfolio Theory - Sharpe, Lintner (1964)

---

## Appendix: File Structure

```
Stock-analyzer/
├── main.py                     # FastAPI app + chat endpoints
├── auth/                       # JWT auth & rate limiting
├── chatbot/
│   ├── __init__.py
│   ├── orchestrator.py         # Main coordinator
│   ├── intent_classifier.py    # Intent detection
│   ├── query_router.py         # Analytics routing
│   ├── decision_engine.py      # Decision intelligence engine
│   ├── response_synthesizer.py # Decision synthesis
│   └── nlg_generator.py        # NL response generation
├── analytics/
│   ├── trading_signals.py      # BUY/HOLD/SELL signals
│   ├── risk_volatility.py      # Risk metrics
│   ├── portfolio_optimizer.py  # MPT optimization
│   ├── sentiment_analyzer.py   # News sentiment
│   ├── market_regime.py        # Bull/Bear detection
│   └── backtest_engine.py      # Strategy backtesting
├── explainability/
│   └── explainer.py            # SHAP-based explanations
└── templates/
    ├── index.html              # Main dashboard
    └── chatbot.js              # Chat widget frontend
```
