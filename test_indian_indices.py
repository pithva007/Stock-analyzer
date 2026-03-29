"""
Test script for Step 1 - Indian Indices Module
Tests the analytics module and API endpoints
"""

import asyncio
import sys
from analytics.indian_indices import IndianIndicesAnalyzer, INDIAN_INDICES

def test_analyzer():
    """Test the IndianIndicesAnalyzer class"""
    print("=" * 80)
    print("TESTING INDIAN INDICES ANALYZER - STEP 1")
    print("=" * 80)
    
    analyzer = IndianIndicesAnalyzer(cache_duration=300)
    
    # Test 1: Fetch single index (NIFTY 50)
    print("\n[TEST 1] Fetching NIFTY 50 data...")
    nifty_data = analyzer.fetch_index_data("NIFTY_50")
    if nifty_data:
        print(f"✅ NIFTY 50 fetched successfully")
        print(f"   Price: {nifty_data['price_formatted']}")
        print(f"   Change: {nifty_data['change']} ({nifty_data['change_pct']}%)")
        print(f"   Trend: {nifty_data['trend']}")
        print(f"   52-Week Range: {nifty_data['week_52_low']} - {nifty_data['week_52_high']}")
    else:
        print("❌ Failed to fetch NIFTY 50")
        return False
    
    # Test 2: Fetch SENSEX
    print("\n[TEST 2] Fetching SENSEX data...")
    sensex_data = analyzer.fetch_index_data("SENSEX")
    if sensex_data:
        print(f"✅ SENSEX fetched successfully")
        print(f"   Price: {sensex_data['price_formatted']}")
        print(f"   Change: {sensex_data['change']} ({sensex_data['change_pct']}%)")
    else:
        print("❌ Failed to fetch SENSEX")
        return False
    
    # Test 3: Fetch NIFTY BANK
    print("\n[TEST 3] Fetching NIFTY BANK data...")
    bank_data = analyzer.fetch_index_data("NIFTY_BANK")
    if bank_data:
        print(f"✅ NIFTY BANK fetched successfully")
        print(f"   Price: {bank_data['price_formatted']}")
        print(f"   Change: {bank_data['change']} ({bank_data['change_pct']}%)")
    else:
        print("❌ Failed to fetch NIFTY BANK")
        return False
    
    # Test 4: Fetch sectoral indices
    print("\n[TEST 4] Fetching sectoral indices...")
    sectoral = analyzer.get_sectoral_indices()
    if sectoral:
        print(f"✅ Sectoral indices fetched: {len(sectoral)} sectors")
        for sector, indices in list(sectoral.items())[:3]:  # Show first 3
            print(f"   - {sector}: {len(indices)} indices")
    else:
        print("❌ Failed to fetch sectoral indices")
        return False
    
    # Test 5: Get heatmap data
    print("\n[TEST 5] Generating heatmap data...")
    heatmap = analyzer.get_heatmap_data()
    if heatmap:
        print(f"✅ Heatmap data generated: {len(heatmap)} sectors")
        print("\n   Top 3 Performers:")
        for i, sector in enumerate(heatmap[:3], 1):
            print(f"   {i}. {sector['sector']}: {sector['change_pct']:+.2f}%")
        print("\n   Bottom 3 Performers:")
        for i, sector in enumerate(heatmap[-3:], 1):
            print(f"   {i}. {sector['sector']}: {sector['change_pct']:+.2f}%")
    else:
        print("❌ Failed to generate heatmap")
        return False
    
    # Test 6: Compare indices
    print("\n[TEST 6] Comparing indices...")
    comparison = analyzer.compare_indices(["NIFTY_50", "SENSEX", "NIFTY_BANK"])
    if comparison:
        print(f"✅ Comparison successful: {len(comparison)} indices")
        for idx in comparison:
            print(f"   - {idx['name']}: {idx['change_pct']:+.2f}%")
    else:
        print("❌ Comparison failed")
        return False
    
    # Test 7: Market overview
    print("\n[TEST 7] Fetching market overview...")
    overview = analyzer.get_market_overview()
    if overview:
        print("✅ Market overview fetched")
        if overview.get('nifty_50'):
            print(f"   NIFTY 50: {overview['nifty_50']['price']}")
        if overview.get('sensex'):
            print(f"   SENSEX: {overview['sensex']['price']}")
        if overview.get('market_breadth'):
            breadth = overview['market_breadth']
            print(f"   Market Breadth - Advancing: {breadth['advancing']}, Declining: {breadth['declining']}")
    else:
        print("❌ Failed to fetch market overview")
        return False
    
    # Test 8: List all indices
    print("\n[TEST 8] Checking all indices configuration...")
    print(f"✅ Total indices configured: {len(INDIAN_INDICES)}")
    
    categories = {}
    for key, info in INDIAN_INDICES.items():
        cat = info['category']
        categories[cat] = categories.get(cat, 0) + 1
    
    print("   Breakdown by category:")
    for cat, count in categories.items():
        print(f"   - {cat}: {count} indices")
    
    print("\n" + "=" * 80)
    print("✅ ALL TESTS PASSED - STEP 1 COMPLETE")
    print("=" * 80)
    
    return True


if __name__ == "__main__":
    try:
        success = test_analyzer()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n❌ TEST FAILED with exception: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
