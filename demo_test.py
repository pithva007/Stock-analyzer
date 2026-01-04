"""
Quick Demo: Test New Analytics Modules
Run this to verify all new modules are working correctly
"""

import sys
sys.path.append('/Users/khushpithva/Documents/Stock1')

print("="*60)
print("🧪 TESTING NEW ANALYTICS MODULES")
print("="*60)

# Test 1: Sentiment Analyzer
print("\n1️⃣ Testing Sentiment Analyzer...")
try:
    from analytics.sentiment_analyzer import SentimentAnalyzer
    
    news_data = [
        {"title": "Stock surges on strong earnings", "link": "#", "date": "2026-01-04"},
        {"title": "Profit growth exceeds expectations", "link": "#", "date": "2026-01-04"},
        {"title": "Market decline affects tech stocks", "link": "#", "date": "2026-01-03"}
    ]
    
    analyzer = SentimentAnalyzer(news_data)
    report = analyzer.generate_sentiment_report()
    
    print(f"   ✅ Overall Sentiment: {report['aggregate_sentiment']['overall_label']}")
    print(f"   ✅ Sentiment Score: {report['aggregate_sentiment']['overall_score']:.3f}")
    print(f"   ✅ Price Impact: {report['price_impact_prediction']['expected_impact']}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 2: Backtesting Engine
print("\n2️⃣ Testing Backtesting Engine...")
try:
    import yfinance as yf
    from analytics.backtest_engine import BacktestEngine
    
    ticker = yf.Ticker("RELIANCE.NS")
    df = ticker.history(period="1y")
    
    engine = BacktestEngine(df, initial_capital=100000)
    results = engine.generate_backtest_report("buy_hold")
    
    print(f"   ✅ Strategy: Buy & Hold")
    print(f"   ✅ Total Return: {results['total_return']:.2f}%")
    print(f"   ✅ Sharpe Ratio: {results['sharpe_ratio']:.2f}")
    print(f"   ✅ Performance: {results['performance_rating']}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 3: Stock Comparison
print("\n3️⃣ Testing Stock Comparison...")
try:
    from analytics.comparison_engine import StockComparator
    
    tickers = ["RELIANCE.NS", "TCS.NS"]
    comparator = StockComparator(tickers)
    report = comparator.generate_comparison_report()
    
    print(f"   ✅ Compared: {', '.join(report['tickers'])}")
    print(f"   ✅ Best Value: {report['summary']['best_value']}")
    print(f"   ✅ Best Performance: {report['summary']['best_performance']}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 4: Explainability Engine
print("\n4️⃣ Testing Explainability Engine...")
try:
    import pandas as pd
    import numpy as np
    from explainability.explainer import ExplainabilityEngine
    from sklearn.ensemble import RandomForestRegressor
    
    # Create dummy model and data
    X = pd.DataFrame({
        'RSI': [45.2],
        'MACD': [12.3],
        'SMA_50': [2500],
        'Momentum': [0.05]
    })
    
    model = RandomForestRegressor(n_estimators=10, random_state=42)
    model.fit(np.random.rand(100, 4), np.random.rand(100))
    
    explainer = ExplainabilityEngine(model, list(X.columns))
    card = explainer.create_explanation_card(X, prediction=2600, current_price=2500, confidence=75)
    
    print(f"   ✅ Prediction: ₹{card['prediction']['target_price']}")
    print(f"   ✅ Change: {card['prediction']['change_percentage']}%")
    print(f"   ✅ Top Factor: {card['top_factors'][0]['name']}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 5: Database Tables
print("\n5️⃣ Testing Database Tables...")
try:
    from database import engine
    from sqlalchemy import inspect
    
    inspector = inspect(engine)
    tables = inspector.get_table_names()
    
    new_tables = ['trading_signals', 'risk_metrics', 'portfolio_optimizations', 
                  'sentiment_data', 'backtest_results']
    
    for table in new_tables:
        if table in tables:
            print(f"   ✅ Table '{table}' exists")
        else:
            print(f"   ❌ Table '{table}' missing")
except Exception as e:
    print(f"   ❌ Error: {e}")

print("\n" + "="*60)
print("✨ TESTING COMPLETE!")
print("="*60)
print("\n📌 To access the web dashboard:")
print("   Open: http://localhost:8000")
print("\n💡 Note: New features not yet in web UI (need API integration)")
print("="*60)
