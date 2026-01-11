"""
Live Session API Test Script
Tests the new live market data endpoints
"""

import requests
import json
import time

BASE_URL = "http://localhost:8000"

print("=" * 70)
print("🧪 TESTING LIVE SESSION API ENDPOINTS")
print("=" * 70)

# Test 1: Market Status
print("\n1️⃣ Testing GET /api/market/status")
try:
    response = requests.get(f"{BASE_URL}/api/market/status")
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Market Open: {data.get('is_open')}")
        print(f"   Session: {data.get('session')}")
        print(f"   Next Event: {data.get('next_event')} in {data.get('time_to_event')}")
    else:
        print(f"   ❌ Status: {response.status_code}")
        print(f"   Error: {response.text}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 2: Live Price
print("\n2️⃣ Testing GET /api/live/price/RELIANCE")
try:
    response = requests.get(f"{BASE_URL}/api/live/price/RELIANCE")
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Ticker: {data.get('ticker')}")
        print(f"   Price: ₹{data.get('price'):.2f}")
        print(f"   Change: {data.get('change'):+.2f} ({data.get('change_pct'):+.2f}%)")
        print(f"   High: ₹{data.get('high'):.2f} | Low: ₹{data.get('low'):.2f}")
    else:
        print(f"   ❌ Status: {response.status_code}")
        print(f"   Error: {response.text}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 3: Live Price (second call to check simulation variance)
print("\n3️⃣ Testing Live Price Simulation (second call)")
try:
    time.sleep(1)  # Wait a second
    response = requests.get(f"{BASE_URL}/api/live/price/RELIANCE")
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Price: ₹{data.get('price'):.2f}")
        print(f"   (Price may vary slightly due to simulation)")
    else:
        print(f"   ❌ Status: {response.status_code}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 4: Intraday Indicators
print("\n4️⃣ Testing GET /api/intraday/indicators/RELIANCE")
try:
    response = requests.get(f"{BASE_URL}/api/intraday/indicators/RELIANCE")
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   VWAP: ₹{data.get('vwap')}")
        print(f"   Intraday RSI: {data.get('intraday_rsi')}")
        print(f"   Volume Ratio (Up/Down): {data.get('volume_ratio')}")
        print(f"   Price vs VWAP: {data.get('price_vs_vwap')}")
    else:
        print(f"   ⚠️ Status: {response.status_code} (May fail outside market hours)")
        print(f"   Response: {response.text[:200]}")
except Exception as e:
    print(f"   ⚠️ Error: {e} (Expected outside market hours)")

# Test 5: Intraday Signals
print("\n5️⃣ Testing GET /api/intraday/signals/RELIANCE")
try:
    response = requests.get(f"{BASE_URL}/api/intraday/signals/RELIANCE?interval=5m")
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Overall Signal: {data.get('overall_signal')}")
        print(f"   Confidence: {data.get('overall_confidence')}%")
        if data.get('scalping_signal'):
            print(f"   Scalping: {data['scalping_signal'].get('signal')} ({data['scalping_signal'].get('confidence')}% confidence)")
        if data.get('swing_signal'):
            print(f"   Swing: {data['swing_signal'].get('signal')} ({data['swing_signal'].get('confidence')}% confidence)")
    else:
        print(f"   ⚠️ Status: {response.status_code} (May fail outside market hours)")
        print(f"   Response: {response.text[:200]}")
except Exception as e:
    print(f"   ⚠️ Error: {e} (Expected outside market hours)")

# Test 6: Live Session Summary
print("\n6️⃣ Testing GET /api/live/session/summary")
try:
    response = requests.get(f"{BASE_URL}/api/live/session/summary")
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Simulation Mode: {data.get('simulation_mode')}")
        print(f"   Active Streams: {data.get('total_connections')}")
        print(f"   Refresh Interval: {data.get('refresh_interval_seconds')}s")
        print(f"   Market Status: {data.get('market_status', {}).get('session')}")
    else:
        print(f"   ❌ Status: {response.status_code}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 7: WebSocket connectivity (just check endpoint exists)
print("\n7️⃣ Testing WebSocket endpoint availability")
print(f"   ℹ️  WebSocket URL: ws://localhost:8000/ws/live/RELIANCE")
print(f"   ℹ️  Use the frontend or a WebSocket client to test real-time streaming")

print("\n" + "=" * 70)
print("✅ LIVE SESSION API TESTING COMPLETE!")
print("=" * 70)
print("\n📌 New endpoints available:")
print("   • GET  /api/market/status              - Market open/closed status")
print("   • GET  /api/live/price/{ticker}        - Real-time price")
print("   • GET  /api/intraday/indicators/{ticker} - VWAP, RSI, volume")
print("   • GET  /api/intraday/signals/{ticker}  - Trading signals")
print("   • GET  /api/live/session/summary       - Session overview")
print("   • WS   /ws/live/{ticker}               - WebSocket streaming")
print("\n📖 View API docs at: http://localhost:8000/docs")
print("=" * 70)
