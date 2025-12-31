import requests
from bs4 import BeautifulSoup
from sqlalchemy.orm import Session
from database import SessionLocal
from models import Portfolio, Fundamental
import time
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

def get_google_price(symbol):
    """ Returns (price, previous_close) """
    clean_symbol = symbol.replace('.NS', '').replace('.BO', '')
    urls = [
        f"https://www.google.com/finance/quote/{clean_symbol}:NSE",
        f"https://www.google.com/finance/quote/{clean_symbol}:BOM"
    ]
    headers = {"User-Agent": "Mozilla/5.0"}

    for url in urls:
        try:
            response = requests.get(url, headers=headers, timeout=5)
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                price_div = soup.find("div", {"class": "YMlKec fxKbKc"})
                if price_div:
                    price = float(price_div.text.replace("₹", "").replace(",", "").strip())
                    # Google scraping prev close is hard, assuming 0 change if fallback
                    return price, price 
        except:
            pass
    return 0.0, 0.0

def get_yahoo_price_unsafe(symbol):
    """ Returns (price, previous_close) """
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range=1d"
    headers = {"User-Agent": "Mozilla/5.0"}
    
    try:
        response = requests.get(url, headers=headers, timeout=10, verify=False)
        data = response.json()
        result = data.get("chart", {}).get("result", [])
        if not result: return 0.0, 0.0
            
        meta = result[0].get("meta", {})
        price = meta.get("regularMarketPrice") or meta.get("chartPreviousClose") or 0.0
        prev_close = meta.get("chartPreviousClose") or price or 0.0
        
        return float(price), float(prev_close)
    except:
        return 0.0, 0.0

def update_all_stocks():
    db = SessionLocal()
    portfolio_stocks = db.query(Portfolio.stock_symbol).distinct().all()
    symbols = [s[0] for s in portfolio_stocks if s[0]]
    
    if not symbols:
        print("⚠️ No stocks found.")
        return

    print(f"📉 Found {len(symbols)} stocks. Updating Day P&L...")
    success_count = 0

    for symbol in symbols:
        print(f"   ⏳ Fetching {symbol}...", end=" ", flush=True)
        
        # 1. Yahoo Unsafe (Best for Day P&L data)
        price, prev_close = get_yahoo_price_unsafe(symbol)
        
        # 2. Google Fallback (If Yahoo fails)
        if price == 0:
            price, prev_close = get_google_price(symbol)
        
        if price > 0:
            fund_data = db.query(Fundamental).filter(Fundamental.stock_symbol == symbol).first()
            if not fund_data:
                fund_data = Fundamental(stock_symbol=symbol)
                db.add(fund_data)
            
            fund_data.current_price = price
            fund_data.previous_close = prev_close
            db.commit()
            print(f"✅ ₹{price} (Prev: ₹{prev_close})")
            success_count += 1
        else:
            print(f"❌ Failed")
        
        time.sleep(0.5)

    db.close()
    print(f"\n✨ Success! Updated {success_count}/{len(symbols)} stocks.")

if __name__ == "__main__":
    update_all_stocks()