import pandas as pd
import numpy as np
import yfinance as yf
from flask import Flask, render_template, request, jsonify
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import re
import pdfplumber
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.ensemble import RandomForestRegressor
import ssl

# --- CONFIG & SETUP ---
# Fix NLTK SSL Error (Mac/Linux specific)
try: _create_unverified_https_context = ssl._create_unverified_context
except AttributeError: pass
else: ssl._create_default_https_context = _create_unverified_https_context

try: nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError: nltk.download('vader_lexicon')
vader = SentimentIntensityAnalyzer()

app = Flask(__name__)

# --- SYMBOL MAPPING (For Indian Brokers) ---
SYMBOL_MAP = {
    "WAAREEENERGIES": "WAAREEENER.NS", "RELIANCE INDUSTR": "RELIANCE.NS",
    "TATA TECHNOLOGIES": "TATATECH.NS", "IRB INFRA": "IRB.NS", 
    "JIO FINANCIAL": "JIOFIN.NS", "NHPC LIMITED": "NHPC.NS",
    "HDFC BANK": "HDFCBANK.NS", "BAJAJ FINANCE": "BAJFINANCE.NS",
    "AVANTEL": "AVANTEL.NS", "IREDA": "IREDA.NS"
}

# =====================================================
# 🧠 INTELLIGENT FILE PARSER (The Fix)
# =====================================================
def process_file_smart(file_storage):
    filename = file_storage.filename.lower()
    df = None
    
    # 1. READ RAW DATA (Handle all formats)
    try:
        if filename.endswith('.pdf'):
            with pdfplumber.open(file_storage) as pdf:
                # Extract all tables from all pages
                all_rows = []
                for page in pdf.pages:
                    tables = page.extract_tables()
                    for table in tables:
                        for row in table:
                            # Remove None values and clean text
                            clean_row = [str(cell).replace('\n', ' ') if cell else '' for cell in row]
                            all_rows.append(clean_row)
                df = pd.DataFrame(all_rows)
        elif filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file_storage, header=None)
        else:
            # Try different encodings for CSV
            try: df = pd.read_csv(file_storage, header=None, on_bad_lines='skip')
            except: 
                file_storage.seek(0)
                df = pd.read_csv(file_storage, header=None, encoding='ISO-8859-1', on_bad_lines='skip')
    except Exception as e: return {"error": f"File Read Error: {str(e)}"}

    if df is None or df.empty: return {"error": "File appears empty or unreadable."}

    # 2. LOCATE THE HEADER ROW (The "Search & Destroy" Logic)
    # We look for keywords like "Symbol", "ISIN", "Quantity" to find where the real data starts.
    
    header_row_idx = -1
    col_map = {}
    
    # Keywords to search for (Aggressive matching)
    keywords = {
        "symbol": ["SYMBOL", "SCRIP", "SECURITY", "COMPANY", "STOCK", "INSTRUMENT", "ISIN"],
        "qty": ["QTY", "QUANTITY", "UNITS", "BALANCE", "HOLDING", "AVAILABLE"],
        "price": ["AVG", "PRICE", "COST", "RATE", "VALUE", "BUY"]
    }

    # Scan first 50 rows to find the one with the most matches
    best_score = 0
    
    for idx, row in df.head(50).iterrows():
        # Convert row to simple uppercase strings
        row_str = [str(val).upper().strip() for val in row.values]
        
        current_map = {}
        score = 0
        
        # Check for matches
        for col_type, key_list in keywords.items():
            for i, cell_val in enumerate(row_str):
                if any(k in cell_val for k in key_list):
                    current_map[col_type] = i
                    score += 1
                    break # Found this column type, move to next
        
        # We need at least Symbol and Qty to be valid
        if "symbol" in current_map and "qty" in current_map:
            if score > best_score:
                best_score = score
                header_row_idx = idx
                col_map = current_map

    if header_row_idx == -1:
        return {"error": "Could not find 'Symbol' or 'Quantity' columns. Please convert file to simple CSV."}

    # 3. EXTRACT DATA BELOW HEADER
    stocks = []
    data_rows = df.iloc[header_row_idx + 1:] # Skip everything above the header
    
    for idx, row in data_rows.iterrows():
        try:
            # Safe Extraction
            def get_clean_val(key):
                if key not in col_map: return ""
                val = row.iloc[col_map[key]] if hasattr(row, 'iloc') else row[col_map[key]]
                return str(val).upper().strip()

            raw_sym = get_clean_val("symbol")
            
            # Skip junk lines (e.g., "Total", "Page 1", empty lines)
            if not raw_sym or len(raw_sym) < 3 or any(x in raw_sym for x in ["TOTAL", "PAGE", "ZERODHA", "ACCOUNT"]):
                continue

            # Cleaning Symbol Name
            # Remove "LTD", "INDIA", numbers, etc.
            sym = re.sub(r'\s(LTD|INDIA|EQ|LIMITED|INDUSTRIES).*', '', raw_sym)
            sym = re.sub(r'[^A-Z0-9]', '', sym) # Remove special chars
            
            # Map known weird names
            for k, v in SYMBOL_MAP.items():
                if k in raw_sym: sym = v.replace('.NS', '')
            
            # Add extension
            if not sym.endswith(".NS"): sym += ".NS"
            
            # Clean Numbers (Remove commas, currency symbols)
            qty_str = get_clean_val("qty").replace(',', '').replace('₹', '')
            try: qty = float(qty_str)
            except: continue # Skip if qty is not a number

            price_str = get_clean_val("price").replace(',', '').replace('₹', '')
            try: price = float(price_str)
            except: price = 0.0

            if qty > 0:
                stocks.append({"symbol": sym, "qty": qty, "avg_price": price})
                
        except Exception: continue

    if not stocks: return {"error": "Found header but no valid stocks. Check file format."}
    
    return {"stocks": stocks}

# =====================================================
# 📊 ANALYTICS ENGINE (Unified)
# =====================================================
# =====================================================
# 📊 ANALYTICS ENGINE (Updated with Pro Chart)
# =====================================================
def run_analysis(ticker, buy_price):
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period="2y")
        if len(hist) < 60: return {"error": "Insufficient Historical Data"}
        
        info = stock.info
        df = hist.copy()
        
        # --- TECHNICALS ---
        df['50_SMA'] = df['Close'].rolling(50).mean()
        df['200_SMA'] = df['Close'].rolling(200).mean()
        
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        df['RSI'] = 100 - (100 / (1 + (gain / loss)))
        
        df['BB_Mid'] = df['Close'].rolling(20).mean()
        df['BB_Std'] = df['Close'].rolling(20).std()
        df['BB_Up'] = df['BB_Mid'] + (2 * df['BB_Std'])
        df['BB_Low'] = df['BB_Mid'] - (2 * df['BB_Std'])
        df.dropna(inplace=True)

        # --- AI PREDICTION ---
        df['Target'] = df['Close'].shift(-5)
        features = ['Close', 'RSI', '50_SMA', 'Volume', 'BB_Up', 'BB_Low']
        
        model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
        model.fit(df[features][:-5], df['Target'].dropna())
        pred_price = model.predict(df[features].iloc[[-1]])[0]
        curr_price = df['Close'].iloc[-1]
        upside = ((pred_price - curr_price) / curr_price) * 100

        # --- NEWS SENTIMENT ---
        news_score, news_verdict = 50, "Neutral ⚪"
        news_items = []
        try:
            for n in stock.news[:5]:
                s = vader.polarity_scores(n['title'])['compound']
                label = "🟢" if s > 0.05 else "🔴" if s < -0.05 else "⚪"
                news_items.append({"title": n['title'], "label": label, "link": n['link']})
                news_score += (s * 20)
            if news_score >= 60: news_verdict = "Bullish 🟢"
            elif news_score <= 40: news_verdict = "Bearish 🔴"
        except: pass

        # --- 3-SEGMENT LOGIC ---
        s_act = "BUY 🟢" if upside > 2 and df['RSI'].iloc[-1] < 70 else "SELL 🔴" if upside < -2 else "WAIT ✋"
        m_act = "ACCUMULATE 🟢" if curr_price > df['50_SMA'].iloc[-1] else "WEAKNESS 🔴"
        l_act = "BULLISH 💎" if curr_price > df['200_SMA'].iloc[-1] else "BEARISH ⚠️"
        
        segments = {
            "Short": {"Title": "Short Term", "Action": s_act, "Note": f"Target: ₹{pred_price:.0f}"},
            "Mid": {"Title": "Mid Term", "Action": m_act, "Note": f"Sup: ₹{df['50_SMA'].iloc[-1]:.0f}"},
            "Long": {"Title": "Long Term", "Action": l_act, "Note": f"Sup: ₹{df['200_SMA'].iloc[-1]:.0f}"}
        }

        # --- VERDICT SCORE ---
        pros, cons = [], []
        if curr_price > df['50_SMA'].iloc[-1]: pros.append("Uptrend (>50 SMA)")
        else: cons.append("Downtrend (<50 SMA)")
        if upside > 3: pros.append(f"AI: +{upside:.1f}% Upside")
        elif upside < -2: cons.append(f"AI: {upside:.1f}% Downside")

        score = int((len(pros)/(len(pros)+len(cons)+0.1))*100) if (pros or cons) else 50
        if score >= 65: verdict, v_cls = "STRONG BUY 🚀", "buy"
        elif score <= 35: verdict, v_cls = "EXIT NOW ❌", "sell"
        else: verdict, v_cls = "HOLD ✋", "wait"

        # =========================================
        # 📈 CHART GENERATION (BIGGER & BETTER)
        # =========================================
        img = io.BytesIO()
        plt.style.use('bmh') # Cleaner financial style
        
        # 1. Increase Figure Size (12x8 is much bigger than before)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), dpi=100, sharex=True, gridspec_kw={'height_ratios': [4, 1]})
        
        plot_df = df.iloc[-120:]
        dates = plot_df.index
        
        # --- TOP PANEL: PRICE ---
        # Bands
        ax1.plot(dates, plot_df['BB_Up'], color='#22c55e', linewidth=1, alpha=0.3)
        ax1.plot(dates, plot_df['BB_Low'], color='#ef4444', linewidth=1, alpha=0.3)
        ax1.fill_between(dates, plot_df['BB_Up'], plot_df['BB_Low'], color='gray', alpha=0.1)
        
        # Moving Averages
        ax1.plot(dates, plot_df['50_SMA'], color='#3b82f6', linestyle='--', linewidth=1.5, label='50 SMA')
        ax1.plot(dates, plot_df['200_SMA'], color='#a855f7', linestyle='-.', linewidth=1.5, label='200 SMA')
        
        # Price Line
        ax1.plot(dates, plot_df['Close'], color='#0f172a', linewidth=2, label='Price')
        
        # Current Price Tag (The Red Dot & Text)
        last_date = dates[-1]
        last_price = plot_df['Close'].iloc[-1]
        ax1.plot(last_date, last_price, marker='o', color='#ef4444', markersize=6)
        ax1.text(last_date, last_price, f'  ₹{last_price:.2f}', color='#ef4444', fontweight='bold', fontsize=11, verticalalignment='center')

        ax1.set_title(f"{ticker} Technical Analysis", fontsize=14, fontweight='bold', loc='left')
        ax1.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.9)
        ax1.grid(True, which='major', color='#d1d5db', linestyle=':', alpha=0.5)
        ax1.set_ylabel("Price (₹)")
        
        # --- BOTTOM PANEL: VOLUME ---
        vol_colors = np.where(plot_df['Close'] > plot_df['Close'].shift(1), '#22c55e', '#ef4444')
        ax2.bar(dates, plot_df['Volume'], color=vol_colors, alpha=0.7, width=0.6)
        ax2.set_ylabel("Volume")
        ax2.grid(True, which='major', color='#d1d5db', linestyle=':', alpha=0.5)
        
        plt.subplots_adjust(hspace=0.02) # Remove gap between plots
        plt.margins(x=0.02) # Tighter margins
        
        plt.savefig(img, format='png', bbox_inches='tight')
        img.seek(0)
        chart_b64 = base64.b64encode(img.getvalue()).decode()
        plt.close(fig)
        # =========================================

        # Pack Data
        pnl = ((curr_price - buy_price)/buy_price)*100
        fundamentals = {
            "M.Cap": f"₹{info.get('marketCap',0)/1e7:,.0f}Cr", "P/E": f"{info.get('trailingPE',0):.2f}",
            "ROE": f"{info.get('returnOnEquity',0)*100:.1f}%", "Book Val": f"₹{info.get('bookValue',0):.1f}"
        }
        debt = {
            "Total Debt": f"₹{info.get('totalDebt',0)/1e7:,.0f}Cr", "D/E Ratio": f"{info.get('debtToEquity',0)/100:.2f}",
            "Risk": "Low ✅" if info.get('debtToEquity',0) < 100 else "High ⚠️"
        }
        share = { "Promoters": f"{info.get('heldPercentInsiders',0)*100:.1f}%", "FII/DII": f"{info.get('heldPercentInstitutions',0)*100:.1f}%" }
        fin = stock.quarterly_financials
        q_data = {"Rev": f"₹{fin.iloc[0].get('Total Revenue',0)/1e7:,.0f}Cr", "Net": f"₹{fin.iloc[0].get('Net Income',0)/1e7:,.0f}Cr"} if not fin.empty else {"Note":"N/A"}

        return {
            "ticker": ticker, "current_price": f"₹{curr_price:.2f}", "buy_price": f"₹{buy_price:.2f}",
            "pnl": f"{pnl:+.2f}%", "pnl_color": "text-green-600" if pnl>=0 else "text-red-600",
            "verdict": verdict, "verdict_class": v_cls, "confidence": score,
            "segments": segments, "pros": pros, "cons": cons,
            "fundamentals": fundamentals, "debt": debt, "share": share, "quarterly": q_data,
            "chart_image": chart_b64, 
            "news": {"score": news_score, "verdict": news_verdict, "reasons": news_items}
        }
        
    except Exception as e: return {"error": str(e)}# --- ROUTES ---
@app.route('/')
def index(): return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files: return jsonify({"error": "No file"})
    return jsonify(process_file_smart(request.files['file']))

@app.route('/analyze', methods=['POST'])
def analyze_stock():
    d = request.json
    return jsonify(run_analysis(f"{d['ticker']}.NS" if not d['ticker'].endswith('.NS') else d['ticker'], float(d['buy_price'])))

if __name__ == '__main__':
    app.run(debug=True, port=5000)