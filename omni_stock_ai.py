import pandas as pd
import yfinance as yf
import pdfplumber
import os
import time
import re
import random
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import warnings
import ssl

# --- 1. CONFIGURATION & ANTI-BLOCKING ---
warnings.simplefilter(action='ignore', category=FutureWarning)
ssl._create_default_https_context = ssl._create_unverified_context

# Create a "Unblockable" Session
def create_session():
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1"
    })
    # Retry strategy: Wait 2s, then 4s, then 8s if blocked
    retry = Retry(
        total=5,
        backoff_factor=2,
        status_forcelist=[403, 429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET", "OPTIONS"]
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    return session

# Global Session
session = create_session()

# --- 2. SMART MAPPING ---
COLUMN_DEFINITIONS = {
    "symbol": ["SYMBOL", "STOCK", "SCRIP", "INSTRUMENT", "SECURITY", "COMPANY", "ISIN", "DESCRIPTION"],
    "quantity": ["QTY", "QUANTITY", "UNITS", "BALANCE", "HOLDING", "NET QTY", "AVAILABLE"],
    "price": ["AVG", "PRICE", "COST", "RATE", "BUY"]
}

SYMBOL_MAP = {
    "WAAREEENERGIESLIMITED": "WAAREEENER.NS", "ENVIROINFRA": "EIEL.NS",
    "IRB INFRA.DEVL.": "IRB.NS", "RELIANCE INDUSTR": "RELIANCE.NS",
    "BAJAJHFL": "BAJAJHFL.NS", "LICI": "LICI.NS", "NETWORK18 MEDIA": "NETWORK18.NS",
    "MTAR TECHNOLOGIE": "MTARTECH.NS", "TATA TECHNOLOGIES": "TATATECH.NS",
    "FSC": "FSC.NS", "GMRAIRPORT": "GMRAIRPORT.NS", "HDIL": "HDIL.NS",
    "HINDZINC": "HINDZINC.NS", "IREDA": "IREDA.NS", "IRFC": "IRFC.NS",
    "JAMNAAUTO": "JAMNAAUTO.NS", "JIOFIN": "JIOFIN.NS", "NMDC": "NMDC.NS",
    "RAILTEL": "RAILTEL.NS", "ROLTA": "ROLTA.NS", "RPOWER": "RPOWER.NS",
    "RVNL": "RVNL.NS", "VEDL": "VEDL.NS", "YESBANK": "YESBANK.NS"
}

class OmniAI:
    def __init__(self, file_path):
        self.file_path = file_path.strip().replace("'", "").replace('"', "")

    # --- CLEANING ---
    def clean_ticker(self, name):
        if pd.isna(name): return None
        raw = str(name).strip().upper()
        # Check Map
        for k, v in SYMBOL_MAP.items():
            if k in raw: return v
        # Clean Junk
        clean = re.sub(r'\s(INDUSTR|LTD|INDIA|DEV|TECHNOLOGIE|MEDIA|EQ|LIMITED).*', '', raw)
        clean = clean.replace(" ", "").replace("..", ".")
        # Add Extension
        if not clean.endswith(".NS") and not clean.endswith(".BO") and len(clean) < 15:
            clean += ".NS"
        return clean

    # --- FILE LOADER (THE FIX) ---
    def load_file(self):
        if not os.path.exists(self.file_path):
            print("❌ File not found.")
            return None
        
        ext = self.file_path.split('.')[-1].lower()
        print(f"\n[📂] Scanning .{ext.upper()}...")

        try:
            if ext == 'csv': df = pd.read_csv(self.file_path, header=None)
            elif ext in ['xlsx', 'xls']: df = pd.read_excel(self.file_path, header=None)
            elif ext == 'pdf':
                all_data = []
                with pdfplumber.open(self.file_path) as pdf:
                    for page in pdf.pages:
                        table = page.extract_table()
                        if table: all_data.extend(table)
                df = pd.DataFrame(all_data)
            else: return None

            # --- HEADER HUNT (DEEP SCAN) ---
            header_idx = -1
            col_map = {}
            
            # Scan up to 50 rows
            for idx, row in df.head(50).iterrows():
                row_str = [str(val).upper().strip() for val in row.values if val is not None]
                
                # Check for "Symbol" and "Quantity" in the same row
                has_sym = any(k in cell for cell in row_str for k in COLUMN_DEFINITIONS["symbol"])
                has_qty = any(k in cell for cell in row_str for k in COLUMN_DEFINITIONS["quantity"])
                
                if has_sym and has_qty:
                    header_idx = idx
                    # Map columns
                    for db_col, keywords in COLUMN_DEFINITIONS.items():
                        for col_i, cell in enumerate(row_str):
                            if any(k in cell for k in keywords):
                                if db_col not in col_map: col_map[db_col] = col_i
                    break
            
            if header_idx == -1:
                print("❌ Could not find headers (Symbol/Qty). Trying Force Read...")
                # Fallback: Assume Col 0=Symbol, Col 1=Qty, Col 2=Price
                data = []
                for i, row in df.iterrows():
                    try:
                        s = self.clean_ticker(row[0])
                        q = float(str(row[1]).replace(",",""))
                        p = float(str(row[2]).replace(",",""))
                        if s: data.append({"Symbol": s, "BuyPrice": p, "Qty": q})
                    except: continue
                return pd.DataFrame(data)

            print(f"   ...Found Headers on Row {header_idx + 1}")
            
            data = []
            for idx, row in df.iloc[header_idx+1:].iterrows():
                try:
                    def get_val(key): return row.iloc[col_map[key]] if key in col_map else 0
                    
                    s_raw = get_val("symbol")
                    s = self.clean_ticker(s_raw)
                    if not s: continue
                    
                    q = float(str(get_val("quantity")).replace(",","").replace("nan","0"))
                    p_raw = str(get_val("price")).replace(",","").replace("nan","0")
                    p = float(p_raw)

                    if q > 0: data.append({"Symbol": s, "BuyPrice": p, "Qty": q})
                except: continue
                
            return pd.DataFrame(data)

        except Exception as e:
            print(f"❌ Read Error: {e}")
            return None

    # --- ANALYSIS ENGINE (ANTI-BLOCK) ---
    def analyze_stock(self, symbol, buy_price):
        try:
            # 1. Fetch Price
            stock = yf.Ticker(symbol, session=session)
            
            try:
                # Fast info is less likely to trigger block
                price = stock.fast_info['last_price']
            except:
                hist = stock.history(period="5d")
                if hist.empty: return None
                price = hist['Close'].iloc[-1]

            # 2. Basic Fundamentals (If available)
            try:
                info = stock.info
                pe = info.get('trailingPE', 0)
                debt = info.get('debtToEquity', 0) / 100
            except:
                pe = 0
                debt = 0

            # 3. Logic
            pnl = ((price - buy_price) / buy_price) * 100 if buy_price > 0 else 0
            
            action = "HOLD"
            reason = "Stable"
            
            if pnl < -10: 
                action = "🛑 EXIT"
                reason = "Loss Limit"
            elif pnl > 20: 
                action = "🚀 RIDE"
                reason = "Profit Run"
            elif pe > 80:
                action = "⚠️ CAUTION"
                reason = "High Valuation"

            return {
                "Symbol": symbol, "Buy": buy_price, "CMP": price, "PnL": pnl,
                "PE": pe, "Debt": debt, "Action": action, "Reason": reason
            }

        except Exception as e:
            # Return partial data if possible
            return {"Symbol": symbol, "Buy": buy_price, "CMP": 0, "PnL": 0, "PE": 0, "Debt": 0, "Action": "ERROR", "Reason": "Blocked"}

    def run(self):
        df = self.load_file()
        if df is None or df.empty: 
            print("❌ No valid stock data found.")
            return

        print(f"\n🚀 Analyzing {len(df)} stocks (Slow Mode enabled)...")
        print(f"{'='*100}")
        print(f"{'STOCK':<15} {'BUY':<8} {'CMP':<8} {'P&L%':<8} {'P/E':<6} {'DEBT':<5} {'ACTION':<10} {'REASON'}")
        print(f"{'='*100}")

        for _, row in df.iterrows():
            res = self.analyze_stock(row['Symbol'], row['BuyPrice'])
            
            if res['CMP'] > 0:
                print(f"{res['Symbol']:<15} {res['Buy']:<8.0f} {res['CMP']:<8.0f} {res['PnL']:<8.1f} {res['PE']:<6.1f} {res['Debt']:<5.1f} {res['Action']:<10} {res['Reason']}")
            else:
                print(f"{row['Symbol']:<15} {'-':<8} {'-':<8} {'-':<8} {'-':<6} {'-':<5} {'RETRY':<10} {'Connection Limit'}")
            
            # MANDATORY DELAY to keep Yahoo happy
            time.sleep(2) 

if __name__ == "__main__":
    f_path = input("Drag and drop file (CSV/XLSX): ")
    app = OmniAI(f_path)
    app.run()