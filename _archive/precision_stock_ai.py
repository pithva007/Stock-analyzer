import pandas as pd
import yfinance as yf
import pdfplumber
import os
import time
import re
import warnings
import ssl
import requests

# --- 1. BYPASS MAC SECURITY & YAHOO BLOCKING ---
ssl._create_default_https_context = ssl._create_unverified_context

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
})

warnings.simplefilter(action='ignore', category=FutureWarning)

# --- 2. CONFIGURATION ---
COLUMN_DEFINITIONS = {
    "symbol": ["SYMBOL", "STOCK SYMBOL", "SCRIP", "INSTRUMENT", "SECURITY", "STOCK"],
    "quantity": ["QTY", "QUANTITY", "UNITS", "BALANCE", "HOLDING"],
    "price": ["AVG. PRICE", "AVG PRICE", "BUY PRICE", "AVG. COST", "BUY AVG"]
}

SYMBOL_MAP = {
    "WAAREEENERGIESLIMITED": "WAAREEENER.NS",
    "ENVIROINFRA": "EIEL.NS",
    "IRB INFRA.DEVL.": "IRB.NS",
    "RELIANCE INDUSTR": "RELIANCE.NS",
    "BAJAJHFL": "BAJAJHFL.NS",
    "LICI": "LICI.NS",
    "NETWORK18 MEDIA": "NETWORK18.NS",
    "MTAR TECHNOLOGIE": "MTARTECH.NS"
}

class PrecisionAI:
    def __init__(self, file_path):
        self.file_path = file_path.strip().replace("'", "").replace('"', "")

    # --- CLEANING HELPERS ---
    def clean_ticker(self, name):
        if pd.isna(name): return None
        raw = str(name).strip().upper()
        for k, v in SYMBOL_MAP.items():
            if k in raw: return v
        clean = re.sub(r'\s(INDUSTR|LTD|INDIA|DEV|TECHNOLOGIE|MEDIA|EQ|LIMITED).*', '', raw)
        clean = clean.replace(" ", "").replace("..", ".")
        if not clean.endswith(".NS") and not clean.endswith(".BO") and len(clean) < 15:
            clean += ".NS"
        return clean

    # --- FILE LOADER (Smart) ---
    def load_file(self):
        if not os.path.exists(self.file_path): return None
        ext = self.file_path.split('.')[-1].lower()
        print(f"\n[📂] Scanning: .{ext.upper()}")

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

            # Header Hunter
            header_idx, col_map = -1, {}
            for idx, row in df.head(30).iterrows():
                row_vals = [str(v).strip().upper() for v in row.values if v is not None]
                curr_map = {}
                for db_col, possible in COLUMN_DEFINITIONS.items():
                    for col_idx, cell in enumerate(row_vals):
                        if any(p in cell for p in possible):
                            if db_col not in curr_map: curr_map[db_col] = col_idx
                if "symbol" in curr_map and "quantity" in curr_map:
                    header_idx = idx
                    col_map = curr_map
                    break
            
            if header_idx == -1: return None

            clean_list = []
            for idx, row in df.iloc[header_idx + 1:].iterrows():
                try:
                    def get_val(k): return row.iloc[col_map[k]] if k in col_map else 0
                    sym = self.clean_ticker(get_val("symbol"))
                    qty = str(get_val("quantity")).replace(",", "")
                    price = str(get_val("price")).replace(",", "")
                    if sym and float(qty) > 0:
                        clean_list.append({"Symbol": sym, "BuyPrice": float(price), "Qty": float(qty)})
                except: continue
            return pd.DataFrame(clean_list)
        except: return None

    # --- THE PRECISION ENGINE ---
    def analyze_stock(self, symbol, buy_price):
        try:
            stock = yf.Ticker(symbol, session=session)
            
            # 1. Fetch Fundamentals (This takes ~1 sec per stock)
            info = stock.info
            
            # Safe Getters (Handle missing data)
            pe = info.get('trailingPE', 0)
            pb = info.get('priceToBook', 0)
            roe = info.get('returnOnEquity', 0) * 100 if info.get('returnOnEquity') else 0
            opm = info.get('operatingMargins', 0) * 100 if info.get('operatingMargins') else 0
            debt_eq = info.get('debtToEquity', 0) / 100 if info.get('debtToEquity') else 0
            
            # 2. Fetch Technicals
            hist = stock.history(period="1y")
            if hist.empty: return None
            
            cmp = hist['Close'].iloc[-1]
            dma200 = hist['Close'].rolling(200).mean().iloc[-1]
            
            # 3. Calculate Health Score (0 to 5)
            health_score = 0
            health_msg = []
            
            # Valuation Check
            if pe > 0 and pe < 30: health_score += 1 # Reasonable P/E
            if pb < 4: health_score += 1 # Reasonable P/B
            
            # Efficiency Check
            if roe > 15: health_score += 1 # Excellent ROE
            else: health_msg.append("Low ROE")
                
            # Profitability Check
            if opm > 12: health_score += 1 # Good Margins
            
            # Safety Check
            if debt_eq < 1.0: health_score += 1 # Low Debt
            elif debt_eq > 2.0: health_msg.append("High Debt")

            # 4. Final Verdict Logic
            pnl = ((cmp - buy_price) / buy_price) * 100 if buy_price > 0 else 0
            trend = "UP" if cmp > dma200 else "DOWN"
            
            action = "HOLD"
            reason = "Standard"

            # --- DECISION MATRIX ---
            if health_score >= 4:
                quality = "💎 GEM"
                if trend == "UP": 
                    action = "🚀 BUY/HOLD"
                    reason = "High Quality + Uptrend"
                else: 
                    action = "🛒 ACCUMULATE"
                    reason = "Great Stock at Discount"
            elif health_score <= 2:
                quality = "🗑️ JUNK"
                if pnl < -10: 
                    action = "🛑 EXIT"
                    reason = "Weak Fundamentals + Loss"
                else: 
                    action = "⚠️ CAUTION"
                    reason = "Low Quality (Watch closely)"
            else:
                quality = "⚖️ AVG"
                if trend == "DOWN" and pnl < -5:
                    action = "🚫 EXIT"
                    reason = "Avg Stock in Downtrend"

            return {
                "Symbol": symbol, "Buy": buy_price, "CMP": cmp, "PnL": pnl,
                "PE": round(pe, 1), "ROE": round(roe, 1), "Debt": round(debt_eq, 1),
                "Score": f"{health_score}/5", "Action": action, "Reason": reason
            }

        except Exception as e:
            return None

    def run(self):
        df = self.load_file()
        if df is None or df.empty: return

        print(f"\n🚀 Analyzing {len(df)} stocks with DEEP FUNDAMENTALS...")
        print(f"{'='*115}")
        print(f"{'STOCK':<15} {'CMP':<8} {'P&L%':<8} {'P/E':<6} {'ROE%':<6} {'DEBT':<5} {'SCORE':<5} {'ACTION':<12} {'REASON'}")
        print(f"{'='*115}")

        for _, row in df.iterrows():
            res = self.analyze_stock(row['Symbol'], row['BuyPrice'])
            
            if res:
                print(f"{res['Symbol']:<15} {res['CMP']:<8.0f} {res['PnL']:<8.1f} {res['PE']:<6} {res['ROE']:<6} {res['Debt']:<5} {res['Score']:<5} {res['Action']:<12} {res['Reason']}")
            else:
                print(f"{row['Symbol']:<15} {'-':<8} {'-':<8} {'-':<6} {'-':<6} {'-':<5} {'-':<5} {'ERROR':<12} {'Data fetch failed'}")
            
            time.sleep(0.5) # Necessary for fetching deep data

if __name__ == "__main__":
    f_path = input("Drag and drop file (CSV/XLSX/PDF): ")
    app = PrecisionAI(f_path)
    app.run()