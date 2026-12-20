#!/usr/bin/env python3
"""
Quick test script for Step 1 authentication implementation
Tests basic auth functionality without needing to start the server
"""
import sys
from auth.security import get_password_hash, verify_password, create_access_token, decode_access_token
from auth.validators import TickerValidator, DateRangeValidator
from datetime import date, timedelta
from pydantic import ValidationError

def test_password_hashing():
    """Test password hashing and verification"""
    print("\n🔐 Testing Password Hashing...")
    password = "SecurePass123"
    hashed = get_password_hash(password)
    
    assert verify_password(password, hashed), "❌ Password verification failed"
    assert not verify_password("WrongPass", hashed), "❌ Wrong password should not verify"
    print("✅ Password hashing works correctly")

def test_jwt_tokens():
    """Test JWT token creation and decoding"""
    print("\n🎫 Testing JWT Tokens...")
    data = {"sub": "test@example.com", "user_id": 1}
    token = create_access_token(data)
    
    assert token, "❌ Token creation failed"
    
    decoded = decode_access_token(token)
    assert decoded is not None, "❌ Token decoding failed"
    assert decoded["sub"] == "test@example.com", "❌ Token data mismatch"
    print(f"✅ JWT token created and decoded successfully")
    print(f"   Token preview: {token[:50]}...")

def test_ticker_validation():
    """Test ticker format validation"""
    print("\n📊 Testing Ticker Validation...")
    failures = []

    # Valid tickers (US and Indian NSE/BSE including &, -, digits, up to 20 chars)
    valid_tickers = ["AAPL", "MSFT", "RELIANCE.NS", "TCS.BO", "GOOGL", "M&M.NS", "BAJAJ-AUTO.NS", "3MINDIA.NS"]
    for ticker in valid_tickers:
        try:
            TickerValidator(ticker=ticker)
            print(f"✅ Valid ticker accepted: {ticker}")
        except ValidationError as e:
            failures.append(f"Valid ticker rejected: {ticker} ({e})")
            print(f"❌ Valid ticker rejected: {ticker}")

    # Invalid tickers
    invalid_tickers = ["123", "A" * 21, "invalid ticker", "ABC.TOOLONG", ""]
    for ticker in invalid_tickers:
        try:
            TickerValidator(ticker=ticker)
            failures.append(f"Invalid ticker accepted: {ticker!r}")
            print(f"❌ Invalid ticker accepted: {ticker!r}")
        except ValidationError:
            print(f"✅ Invalid ticker rejected: {ticker!r}")

    assert not failures, "; ".join(failures)


def test_date_validation():
    """Test date range validation"""
    print("\n📅 Testing Date Range Validation...")

    # Valid date range
    start = date.today() - timedelta(days=30)
    end = date.today()
    DateRangeValidator(start_date=start, end_date=end)
    print(f"✅ Valid date range accepted: {start} to {end}")

    # Invalid date range (end before start)
    try:
        DateRangeValidator(start_date=date.today(), end_date=date.today() - timedelta(days=30))
        raise AssertionError("Invalid date range accepted (end before start)")
    except ValidationError:
        print("✅ Invalid date range rejected (end before start)")


def test_imports():
    """Test that all required modules can be imported"""
    print("\n📦 Testing Module Imports...")

    modules_to_test = [
        "fastapi",
        "jose",
        "bcrypt",
        "slowapi",
        "dotenv",
        "sqlalchemy",
        "pydantic",
        "redis",
    ]
    
    failed = []
    for module in modules_to_test:
        try:
            __import__(module)
            print(f"✅ {module}")
        except ImportError:
            print(f"❌ {module} - NOT INSTALLED")
            failed.append(module)
    
    if failed:
        print(f"\n⚠️  Missing modules: {', '.join(failed)}")
        print("   Run: pip install -r requirements.txt")
        return False
    return True

def main():
    """Run all tests"""
    print("=" * 60)
    print("🚀 Step 1 Authentication - Quick Test Suite")
    print("=" * 60)
    
    try:
        # Test imports first
        if not test_imports():
            print("\n❌ Some modules are not installed. Install dependencies first.")
            sys.exit(1)
        
        # Run functional tests
        test_password_hashing()
        test_jwt_tokens()
        test_ticker_validation()
        test_date_validation()
        
        print("\n" + "=" * 60)
        print("✅ All tests passed! Authentication system is ready.")
        print("=" * 60)
        print("\nNext steps:")
        print("1. Create .env file: cp .env.example .env")
        print("2. Initialize database: python init_auth_db.py")
        print("3. Start server: uvicorn main:app --reload")
        print("4. Test endpoints: see README.md")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
