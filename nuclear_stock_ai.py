import pandas as pd
import yfinance as yf
import pdfplumber
import os
import time
import re
import random
import requests
from bs4 import BeautifulSoup
import warnings

# Suppress warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# --- 1. CONFIGURATION ---
SYMBOL_MAP = {
    "WAAREEENERGIESLIMITED": "WAAREEENER", "ENVIROINFRA": "EIEL",
    "IRB INFRA.DEVL.": "IRB", "RELIANCE INDUSTR": "RELIANCE",
    "BAJAJHFL": "BAJAJHFL", "LICI": "LICI", "NETWORK18 MEDIA": "NETWORK18",
    "MTAR TECHNOLOGIE": "MTARTECH", "TATA TECHNOLOGIES": "TATATECH",
    "FSC": "FSC", "GMRAIRPORT": "GMRAIRPORT", "HDIL": "HDIL",
    "HINDZINC": "HINDZINC", "IREDA": "IREDA", "IRFC": "IRFC",
    "JAMNAAUTO": "JAMNAAUTO", "JIOFIN": "JIOFIN", "NMDC": "NMDC",
    "RAILTEL": "RAILTEL", "ROLTA": "ROLTA", "RPOWER": "RPOWER",
    "RVNL": "RVNL", "VEDL": "VEDL", "YESBANK": "YESBANK"
}

# Rotating User Agents (To trick servers)
USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/118.0.0.0 Safari/537.36"
]

class NuclearAI:
    def __init__(self, file_path):
        self.file_path = file_path.strip().replace("'", "").replace('"', "")

    # --- CLEANING HELPERS ---
    def clean_ticker(self, name):
        if pd.isna(name): return None
        raw = str(name).strip().upper()
        # Check Map
        for k, v in SYMBOL_MAP.items():
            if k in raw: return v
        # Clean Junk
        clean = re.sub(r'\s(INDUSTR|LTD|INDIA|DEV|TECHNOLOGIE|MEDIA|EQ|LIMITED).*', '', raw)
        clean = clean.replace(" ", "").replace("..", ".")
        # Remove extension for Google Finance (It adds it later)
        return clean.replace(".NS", "").replace(".BO", "")

    # --- BACKUP ENGINE: GOOGLE FINANCE SCRAPER ---
    def fetch_price_google(self, symbol):
        """If Yahoo fails, we scrape Google Finance directly."""
        try:
            url = f"https://www.google.com/finance/quote/{symbol}:NSE"
            headers = {"User-Agent": random.choice(USER_AGENTS)}
            response = requests.get(url, headers=headers, timeout=5)
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                # The class for price in Google Finance (often changes, but this is current)
                price_div = soup.find("div", {"class": "YMlKec fxKbKc"})
                if price_div:
                    return float(price_div.text.replace("₹", "").replace(",", ""))
        except:
            return None
        return None

    # --- PRIMARY ENGINE: YAHOO FINANCE ---
    def analyze_stock(self, symbol, buy_price):
        price = 0
        source = "Yahoo"
        
        # 1. Try Yahoo First (Fastest)
        try:
            ticker = f"{symbol}.NS"
            stock = yf.Ticker(ticker)
            price = stock.fast_info['last_price']
        except:
            # 2. IF YAHOO FAILS -> ACTIVATE GOOGLE BACKUP
            source = "Google"
            price = self.fetch_price_google(symbol)

        # If both fail, return error
        if not price:
            return {"Symbol": symbol, "Status": "FAILED"}

        # 3. Calculations
        pnl = ((price - buy_price) / buy_price) * 100 if buy_price > 0 else 0
        
        action = "HOLD"
        if pnl < -10: action = "🛑 EXIT"
        elif pnl > 20: action = "🚀 RIDE"
        elif pnl < -5: action = "⚠️ WATCH"

        return {
            "Symbol": symbol,
            "Buy": buy_price,
            "CMP": price,
            "PnL": pnl,
            "Source": source,
            "Action": action
        }

    # --- FILE LOADER (Standard) ---
    def load_file(self):
        if not os.path.exists(self.file_path): return None
        ext = self.file_path.split('.')[-1].lower()
        print(f"\n[📂] Scanning: .{ext.upper()}")

        try:
            if ext == 'csv': df = pd.read_csv(self.file_path, header=None)
            elif ext in ['xlsx', 'xls']: df = pd.read_excel(self.file_path, header=None)
            else: return None

            # Simple Header Search
            header_idx = -1
            col_map = {}
            target_cols = {"symbol": ["SYMBOL", "SCRIP", "INSTRUMENT"], "quantity": ["QTY", "QUANTITY"], "price": ["AVG", "PRICE", "BUY"]}
            
            for idx, row in df.head(20).iterrows():
                row_str = [str(x).upper() for x in row.values]
                curr_map = {}
                for key, keywords in target_cols.items():
                    for col_i, cell in enumerate(row_str):
                        if any(k in cell for k in keywords):
                            curr_map[key] = col_i
                            break
                if len(curr_map) >= 2:
                    header_idx = idx
                    col_map = curr_map
                    break
            
            if header_idx == -1: return None

            data = []
            for idx, row in df.iloc[header_idx+1:].iterrows():
                try:
                    s = self.clean_ticker(row.iloc[col_map["symbol"]])
                    q = float(str(row.iloc[col_map["quantity"]]).replace(",",""))
                    p = float(str(row.iloc[col_map["price"]]).replace(",",""))
                    if s and q > 0: data.append({"Symbol": s, "BuyPrice": p})
                except: continue
            return pd.DataFrame(data)

        except: return None

    def run(self):
        df = self.load_file()
        if df is None or df.empty: 
            print("❌ Could not read file. Check headers.")
            return

        print(f"\n🚀 Analyzing {len(df)} stocks (Hybrid Engine)...")
        print(f"{'='*80}")
        print(f"{'STOCK':<15} {'BUY':<10} {'CMP':<10} {'P&L%':<10} {'SOURCE':<10} {'ACTION'}")
        print(f"{'='*80}")

        for _, row in df.iterrows():
            res = self.analyze_stock(row['Symbol'], row['BuyPrice'])
            
            if res['Status'] != "FAILED":
                print(f"{res['Symbol']:<15} {res['Buy']:<10.2f} {res['CMP']:<10.2f} {res['PnL']:<10.1f} {res['Source']:<10} {res['Action']}")
            else:
                print(f"{row['Symbol']:<15} {'-':<10} {'-':<10} {'-':<10} {'BLOCKED':<10} {'RETRY LATER'}")
            
            # Random delay to look human
            time.sleep(random.uniform(1, 3))

if __name__ == "__main__":
    f_path = input("Drag and drop file: ")
    app = NuclearAI(f_path)
    app.run()