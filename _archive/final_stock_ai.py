import pandas as pd
import yfinance as yf
import pdfplumber
import os
import time
import re
import warnings
import ssl  # <--- NEW LIBRARY TO FIX MAC ERROR

# 1. THE MAC SECURITY FIX (Magic Lines)
ssl._create_default_https_context = ssl._create_unverified_context

# Suppress warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# --- CONFIGURATION ---
COLUMN_DEFINITIONS = {
    "symbol": ["SYMBOL", "STOCK SYMBOL", "SCRIP", "INSTRUMENT", "SECURITY", "STOCK", "COMPANY"],
    "quantity": ["QTY", "QUANTITY", "UNITS", "BALANCE", "HOLDING", "NET QTY"],
    "price": ["AVG. PRICE", "AVG PRICE", "BUY PRICE", "AVG. COST", "BUY AVG", "BUY RATE"]
}

SYMBOL_MAP = {
    "WAAREEENERGIESLIMITED": "WAAREEENER.NS",
    "ENVIROINFRA": "EIEL.NS",
    "IRB INFRA.DEVL.": "IRB.NS",
    "RELIANCE INDUSTR": "RELIANCE.NS",
    "BAJAJHFL": "BAJAJHFL.NS",
    "LICI": "LICI.NS",
    "NETWORK18 MEDIA": "NETWORK18.NS",
    "NETWRK.18 MEDIA": "NETWORK18.NS",
    "MTAR TECHNOLOGIE": "MTARTECH.NS",
    "TATA TECHNOLOGIES": "TATATECH.NS"
}

class UnstoppableAI:
    def __init__(self, file_path):
        self.file_path = file_path.strip().replace("'", "").replace('"', "")

    # --- CLEANING HELPERS ---
    def clean_ticker(self, name):
        if pd.isna(name): return None
        raw = str(name).strip().upper()
        
        # Check Manual Map
        for k, v in SYMBOL_MAP.items():
            if k in raw: return v

        # Remove Junk
        clean = re.sub(r'\s(INDUSTR|LTD|INDIA|DEV|TECHNOLOGIE|MEDIA|EQ|LIMITED).*', '', raw)
        clean = clean.replace(" ", "").replace("..", ".")
        
        # Add Extension
        if not clean.endswith(".NS") and not clean.endswith(".BO") and len(clean) < 15:
            clean += ".NS"
        return clean

    def find_header_and_map(self, df):
        """Finds the row with 'Symbol' and 'Quantity'"""
        best_idx, best_map, max_matches = -1, {}, 0
        
        for idx, row in df.head(30).iterrows():
            row_vals = [str(v).strip().upper() for v in row.values if v is not None]
            curr_map = {}
            for db_col, possible in COLUMN_DEFINITIONS.items():
                for col_idx, cell in enumerate(row_vals):
                    if any(p in cell for p in possible):
                        if db_col not in curr_map: curr_map[db_col] = col_idx
            
            if "symbol" in curr_map and "quantity" in curr_map:
                if len(curr_map) > max_matches:
                    max_matches = len(curr_map)
                    best_idx = idx
                    best_map = curr_map
                    
        return best_idx, best_map

    # --- FILE LOADER ---
    def load_file(self):
        if not os.path.exists(self.file_path):
            print(f"❌ Error: File not found.")
            return None

        ext = self.file_path.split('.')[-1].lower()
        print(f"\n[📂] Processing: .{ext.upper()}")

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

            header_idx, col_map = self.find_header_and_map(df)
            if header_idx == -1:
                print("❌ Could not detect headers. Check your file columns.")
                return None

            print(f"   ...Headers found on Row {header_idx + 1}")
            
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
        except Exception as e:
            print(f"❌ File Error: {e}")
            return None

    # --- THE ANALYSIS ENGINE ---
    def analyze_stock(self, symbol, buy_price):
        try:
            # 1. Try to get Full History (Technicals)
            stock = yf.Ticker(symbol)
            
            try:
                # Use 'fast_info' for current price (Faster & Reliable)
                cmp = stock.fast_info['last_price']
            except:
                # Fallback to history if fast_info fails
                hist = stock.history(period="5d")
                if hist.empty: return None
                cmp = hist['Close'].iloc[-1]

            # 2. P&L Calculation
            pnl = ((cmp - buy_price) / buy_price) * 100 if buy_price > 0 else 0
            
            # 3. Trends (Try to get 200 DMA, but don't crash if it fails)
            dma200 = 0
            rsi = 50
            trend_msg = "N/A"
            
            try:
                hist_long = stock.history(period="1y")
                if not hist_long.empty:
                    dma200 = hist_long['Close'].rolling(200).mean().iloc[-1]
                    dma50 = hist_long['Close'].rolling(50).mean().iloc[-1]
                    
                    # RSI
                    delta = hist_long['Close'].diff()
                    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
                    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
                    rs = gain / loss
                    rsi = (100 - (100 / (1 + rs))).iloc[-1]
                    
                    if cmp > dma200: trend_msg = "Bullish" 
                    else: trend_msg = "Bearish"
            except:
                trend_msg = "Data Limited"

            # 4. Final Verdict Logic
            action = "✋ HOLD"
            reason = "Standard Hold"

            # LOSS Logic
            if pnl < -5:
                if trend_msg == "Bearish":
                    action = "🛑 EXIT"
                    reason = "Trend Broken (< 200 DMA)"
                elif rsi < 30:
                    action = "🛒 BUY"
                    reason = "Oversold (Good Entry)"
                else:
                    action = "✋ HOLD"
                    reason = "Wait for recovery"
            
            # PROFIT Logic
            elif pnl > 20:
                if trend_msg == "Bearish": # Rare: Price < 200DMA but you have 20% profit?
                    action = "💰 BOOK"
                    reason = "Trend Reversal Warning"
                elif rsi > 75:
                    action = "⚠️ CAUTION"
                    reason = "Overbought (RSI High)"
                else:
                    action = "🚀 RIDE"
                    reason = "Strong Uptrend"

            return {
                "Symbol": symbol, "Buy": buy_price, "CMP": cmp, 
                "PnL": pnl, "Action": action, "Reason": reason, "Trend": trend_msg
            }

        except Exception as e:
            # Absolute fallback
            return {"Symbol": symbol, "Buy": buy_price, "CMP": 0, "PnL": 0, "Action": "⚠️ ERROR", "Reason": str(e), "Trend": "-"}

    def run(self):
        df = self.load_file()
        if df is None or df.empty: return

        print(f"\n🚀 Analyzing {len(df)} stocks... (SSL Bypass Active)")
        print(f"{'='*105}")
        print(f"{'STOCK':<18} {'BUY':<10} {'CMP':<10} {'P&L%':<10} {'TREND':<12} {'ACTION':<10} {'REASON'}")
        print(f"{'='*105}")

        for _, row in df.iterrows():
            res = self.analyze_stock(row['Symbol'], row['BuyPrice'])
            
            if res and res['CMP'] > 0:
                print(f"{res['Symbol']:<18} {res['Buy']:<10.2f} {res['CMP']:<10.2f} {res['PnL']:<10.1f} {res['Trend']:<12} {res['Action']:<10} {res['Reason']}")
            elif res:
                print(f"{res['Symbol']:<18} {'ERROR':<10} {'-':<10} {'-':<10} {'-':<12} {'CHECK':<10} {res['Reason']}")
            
            time.sleep(0.5) # Gentle delay

if __name__ == "__main__":
    f_path = input("Drag and drop file (CSV/XLSX/PDF): ")
    app = UnstoppableAI(f_path)
    app.run()