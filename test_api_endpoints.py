"""
Quick API Endpoint Test for Indian Indices
Tests actual HTTP endpoints
"""

import requests
import json

BASE_URL = "http://localhost:8000/api/v1"

def test_endpoints():
    print("=" * 80)
    print("TESTING INDIAN INDICES API ENDPOINTS")
    print("=" * 80)
    print("\n⚠️  Make sure server is running: uvicorn main:app --reload\n")
    
    tests = [
        {
            "name": "Get All Indices",
            "endpoint": f"{BASE_URL}/india/indices/all",
            "method": "GET"
        },
        {
            "name": "Get NIFTY 50 Details",
            "endpoint": f"{BASE_URL}/india/indices/NIFTY_50",
            "method": "GET"
        },
        {
            "name": "Compare Indices",
            "endpoint": f"{BASE_URL}/india/indices/compare?symbols=NIFTY_50,SENSEX,NIFTY_BANK",
            "method": "GET"
        },
        {
            "name": "Sector Heatmap",
            "endpoint": f"{BASE_URL}/india/indices/heatmap",
            "method": "GET"
        },
        {
            "name": "Market Overview",
            "endpoint": f"{BASE_URL}/india/indices/overview",
            "method": "GET"
        },
        {
            "name": "Sectoral Indices",
            "endpoint": f"{BASE_URL}/india/indices/sector/all",
            "method": "GET"
        },
        {
            "name": "List All Indices",
            "endpoint": f"{BASE_URL}/india/indices/list",
            "method": "GET"
        }
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        print(f"\n[TEST] {test['name']}")
        print(f"  URL: {test['endpoint']}")
        
        try:
            response = requests.get(test['endpoint'], timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                print(f"  ✅ Status: {response.status_code}")
                print(f"  ✅ Response: {json.dumps(data, indent=2)[:200]}...")
                passed += 1
            else:
                print(f"  ❌ Status: {response.status_code}")
                print(f"  ❌ Error: {response.text[:200]}")
                failed += 1
                
        except requests.exceptions.ConnectionError:
            print(f"  ⚠️  Server not running. Start with: uvicorn main:app --reload")
            failed += 1
        except Exception as e:
            print(f"  ❌ Exception: {str(e)}")
            failed += 1
    
    print("\n" + "=" * 80)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("=" * 80)
    
    return passed, failed


if __name__ == "__main__":
    test_endpoints()
