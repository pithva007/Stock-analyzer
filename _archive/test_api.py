"""
API Endpoint Test Script
Tests all 9 new analytics API endpoints
"""

import requests
import json

BASE_URL = "http://localhost:8000"

print("="*70)
print("🧪 TESTING ALL NEW API ENDPOINTS")
print("="*70)

# Test 1: Trading Signal
print("\n1️⃣ Testing POST /api/analyze/signal")
try:
    response = requests.post(f"{BASE_URL}/api/analyze/signal", json={
        "ticker": "RELIANCE",
        "buy_price": 0
    })
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Signal: {data.get('signal')}")
        print(f"   Confidence: {data.get('confidence')}")
    else:
        print(f"   ❌ Status: {response.status_code}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 2: Risk Analysis
print("\n2️⃣ Testing GET /api/analyze/risk/RELIANCE.NS")
try:
    response = requests.get(f"{BASE_URL}/api/analyze/risk/RELIANCE.NS")
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Risk Class: {data.get('risk_rating')}")
        print(f"   Volatility: {data.get('volatility', {}).get('annual_volatility')}")
    else:
        print(f"   ❌ Status: {response.status_code}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 3: Portfolio Optimization
print("\n3️⃣ Testing POST /api/optimize/portfolio")
try:
    response = requests.post(f"{BASE_URL}/api/optimize/portfolio", json={
        "tickers": ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"],
        "capital": 100000,
        "risk_tolerance": "medium"
    })
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Max Sharpe Weights: {list(data.get('max_sharpe', {}).get('weights', {}).items())[:2]}")
    else:
        print(f"   ❌ Status: {response.status_code}")
        print(f"   Error: {response.text}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 4: Stock Comparison
print("\n4️⃣ Testing POST /api/compare/stocks")
try:
    response = requests.post(f"{BASE_URL}/api/compare/stocks", json={
        "tickers": ["RELIANCE.NS", "TCS.NS"]
    })
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Recommended Stock: {data.get('recommended_stock')}")
        print(f"   Tickers Compared: {data.get('tickers')}")
    else:
        print(f"   ❌ Status: {response.status_code}")
        print(f"   Error: {response.text}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 5: Goal Planning
print("\n5️⃣ Testing POST /api/plan/goal")
try:
    response = requests.post(f"{BASE_URL}/api/plan/goal", json={
        "capital": 500000,
        "horizon": "long_term",
        "risk_tolerance": "medium",
        "age": 30
    })
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Allocation: {data.get('allocation')}")
    else:
        print(f"   ❌ Status: {response.status_code}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 6: Sentiment Analysis
print("\n6️⃣ Testing GET /api/sentiment/RELIANCE.NS")
try:
    response = requests.get(f"{BASE_URL}/api/sentiment/RELIANCE.NS")
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Overall Sentiment: {data.get('aggregate_sentiment', {}).get('overall_label')}")
        print(f"   Sentiment Score: {data.get('aggregate_sentiment', {}).get('overall_score')}")
    else:
        print(f"   ❌ Status: {response.status_code}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 7: Market Regime
print("\n7️⃣ Testing GET /api/regime/current")
try:
    response = requests.get(f"{BASE_URL}/api/regime/current?index=^NSEI")
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Current Regime: {data.get('current_regime')}")
        print(f"   Trend: {data.get('trend_direction')}")
    else:
        print(f"   ❌ Status: {response.status_code}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 8: Backtesting
print("\n8️⃣ Testing POST /api/backtest/strategy")
try:
    response = requests.post(f"{BASE_URL}/api/backtest/strategy", json={
        "ticker": "RELIANCE.NS",
        "strategy": "buy_hold",
        "params": {}
    })
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Total Return: {data.get('total_return')}%")
        print(f"   CAGR: {data.get('cagr')}%")
        print(f"   Performance: {data.get('performance_rating')}")
    else:
        print(f"   ❌ Status: {response.status_code}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 9: Health Check
print("\n9️⃣ Testing GET /health")
try:
    response = requests.get(f"{BASE_URL}/health")
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Server: {data.get('status')}")
    else:
        print(f"   ❌ Status: {response.status_code}")
except Exception as e:
    print(f"   ❌ Error: {e}")

print("\n" + "="*70)
print("✅ API ENDPOINT TESTING COMPLETE!")
print("="*70)
print("\n📌 All endpoints are available at: http://localhost:8000")
print("📖 View API docs at: http://localhost:8000/docs")
print("="*70)
