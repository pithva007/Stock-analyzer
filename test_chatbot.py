"""
Chatbot API Test Script
Tests the chatbot endpoints with various query types
"""

import requests
import json
import time

BASE_URL = "http://localhost:8000"
SESSION_ID = f"test_session_{int(time.time())}"

print("=" * 70)
print("🤖 TESTING CHATBOT API ENDPOINTS")
print("=" * 70)

# Test 1: Stock Buy Recommendation
print("\n1️⃣ Testing: 'Should I buy TCS today?'")
try:
    response = requests.post(f"{BASE_URL}/api/chat/advisor", json={
        "message": "Should I buy TCS today?",
        "session_id": SESSION_ID,
        "user_portfolio": None
    }, timeout=120)  # 2 min timeout for ML predictions
    
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Action: {data.get('action')}")
        print(f"   Confidence: {data.get('confidence')} ({data.get('confidence_score')}%)")
        print(f"   Intent: {data.get('intent')}")
        print(f"   Response Preview: {data.get('response', '')[:150]}...")
    else:
        print(f"   ❌ Status: {response.status_code}")
        print(f"   Error: {response.text[:200]}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 2: Market Overview
print("\n2️⃣ Testing: 'What's the market outlook?'")
try:
    response = requests.post(f"{BASE_URL}/api/chat/advisor", json={
        "message": "What's the market outlook?",
        "session_id": SESSION_ID,
        "user_portfolio": None
    }, timeout=30)
    
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Action: {data.get('action')}")
        print(f"   Intent: {data.get('intent')}")
    else:
        print(f"   ❌ Status: {response.status_code}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 3: Investment Planning
print("\n3️⃣ Testing: 'Where should I invest ₹50,000?'")
try:
    response = requests.post(f"{BASE_URL}/api/chat/advisor", json={
        "message": "Where should I invest ₹50,000?",
        "session_id": SESSION_ID,
        "user_portfolio": None
    }, timeout=30)
    
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Action: {data.get('action')}")
        print(f"   Intent: {data.get('intent')}")
    else:
        print(f"   ❌ Status: {response.status_code}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 4: Portfolio Risk
print("\n4️⃣ Testing: 'How risky is my portfolio?'")
try:
    response = requests.post(f"{BASE_URL}/api/chat/advisor", json={
        "message": "How risky is my portfolio?",
        "session_id": SESSION_ID,
        "user_portfolio": {
            "holdings": [
                {"ticker": "RELIANCE.NS", "quantity": 10, "avg_price": 2500},
                {"ticker": "TCS.NS", "quantity": 5, "avg_price": 3500}
            ],
            "cash_balance": 50000
        }
    }, timeout=30)
    
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Action: {data.get('action')}")
        print(f"   Intent: {data.get('intent')}")
    else:
        print(f"   ❌ Status: {response.status_code}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 5: Suggested Prompts
print("\n5️⃣ Testing: GET /api/chat/prompts")
try:
    response = requests.get(f"{BASE_URL}/api/chat/prompts", timeout=10)
    
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   Prompts: {data.get('prompts')}")
    else:
        print(f"   ❌ Status: {response.status_code}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 6: Conversation History
print("\n6️⃣ Testing: GET /api/chat/history/{session_id}")
try:
    response = requests.get(f"{BASE_URL}/api/chat/history/{SESSION_ID}", timeout=10)
    
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Status: {response.status_code}")
        print(f"   History Count: {len(data.get('history', []))} turns")
    else:
        print(f"   ❌ Status: {response.status_code}")
except Exception as e:
    print(f"   ❌ Error: {e}")

print("\n" + "=" * 70)
print("✅ CHATBOT API TESTING COMPLETE!")
print("=" * 70)
print(f"\n📌 Session ID: {SESSION_ID}")
print("📖 API Docs: http://localhost:8000/docs")
print("=" * 70)
