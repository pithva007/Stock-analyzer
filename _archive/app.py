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
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
import ssl
import logging

# --- ATTEMPT TO IMPORT XGBOOST (With Fallback) ---
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
except Exception as e:
    # Catch the specific Mac OpenMP error
    XGBOOST_AVAILABLE = False
    print(f"XGBoost disabled (using Random Forest): {e}")

# --- CONFIG ---
try: _create_unverified_https_context = ssl._create_unverified_context
except AttributeError: pass
else: ssl._create_default_https_context = _create_unverified_https_context

try: nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError: nltk.download('vader_lexicon', quiet=True)
vader = SentimentIntensityAnalyzer()

app = Flask(__name__)

# --- SYMBOL MAPPING ---
SYMBOL_MAP = {
    "WAAREEENERGIES": "WAAREEENER.NS", "RELIANCE INDUSTR": "RELIANCE.NS",
    "TATA TECHNOLOGIES": "TATATECH.NS", "IRB INFRA": "IRB.NS", 
    "JIO FINANCIAL": "JIOFIN.NS", "NHPC LIMITED": "NHPC.NS",
    "HDFC BANK": "HDFCBANK.NS", "BAJAJ FINANCE": "BAJFINANCE.NS",
    "AVANTEL": "AVANTEL.NS", "IREDA": "IREDA.NS", "ZOMATO": "ZOMATO.NS"
}

# --- HELPERS ---
def fmt_cr(val):
    if val is None or pd.isna(val) or val == 0: return "-"
    return f"₹{val/1e7:,.2f} Cr"

def fmt_pct(val):
    if val is None or pd.isna(val): return "-"
    return f"{val*100:.2f}%"

# --- 1. FILE PARSER (FULL LOGIC) ---
def process_file_smart(file_storage):
    filename = file_storage.filename.lower()
    df = None
    try:
        if filename.endswith('.pdf'):
            with pdfplumber.open(file_storage) as pdf:
                all_rows = []
                for page in pdf.pages:
                    tables = page.extract_tables()
                    for table in tables:
                        for row in table:
                            clean_row = [str(cell).replace('\n', ' ') if cell else '' for cell in row]
                            all_rows.append(clean_row)
                df = pd.DataFrame(all_rows)
        elif filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file_storage, header=None)
        else:
            try: df = pd.read_csv(file_storage, header=None, on_bad_lines='skip')
            except: 
                file_storage.seek(0)
                df = pd.read_csv(file_storage, header=None, encoding='ISO-8859-1', on_bad_lines='skip')
    except Exception as e: return {"error": f"File Read Error: {str(e)}"}

    if df is None or df.empty: return {"error": "File appears empty."}

    header_row_idx = -1
    col_map = {}
    keywords = {
        "symbol": ["SYMBOL", "SCRIP", "SECURITY", "COMPANY", "STOCK", "ISIN"],
        "qty": ["QTY", "QUANTITY", "UNITS", "BALANCE", "HOLDING"],
        "price": ["AVG", "PRICE", "COST", "RATE", "BUY"]
    }

    best_score = 0
    for idx, row in df.head(50).iterrows():
        row_str = [str(val).upper().strip() for val in row.values]
        current_map = {}
        score = 0
        for col_type, key_list in keywords.items():
            for i, cell_val in enumerate(row_str):
                if any(k in cell_val for k in key_list):
                    current_map[col_type] = i
                    score += 1
                    break
        if "symbol" in current_map and "qty" in current_map:
            if score > best_score:
                best_score = score
                header_row_idx = idx
                col_map = current_map

    if header_row_idx == -1: return {"error": "Columns not found."}

    stocks = []
    data_rows = df.iloc[header_row_idx + 1:]
    
    for idx, row in data_rows.iterrows():
        try:
            def get_val(key):
                if key not in col_map: return ""
                val = row.iloc[col_map[key]] if hasattr(row, 'iloc') else row[col_map[key]]
                return str(val).upper().strip()

            raw_sym = get_val("symbol")
            if not raw_sym or len(raw_sym) < 3 or any(x in raw_sym for x in ["TOTAL", "PAGE", "ZERODHA"]): continue

            sym = re.sub(r'\s(LTD|INDIA|EQ|LIMITED|INDUSTRIES).*', '', raw_sym)
            sym = re.sub(r'[^A-Z0-9]', '', sym)
            for k, v in SYMBOL_MAP.items():
                if k in raw_sym: sym = v.replace('.NS', '')
            if not sym.endswith(".NS") and not sym.endswith(".BO"): sym += ".NS"
            
            qty = float(get_val("qty").replace(',', '').replace('₹', ''))
            price = 0.0
            if "price" in col_map:
                try: price = float(get_val("price").replace(',', '').replace('₹', ''))
                except: pass
            
            if qty > 0: stocks.append({"symbol": sym, "qty": qty, "avg_price": price})
        except: continue

    if not stocks: return {"error": "No valid stocks found."}
    return {"stocks": stocks}

# --- 2. THE ADVANCED ANALYTICS ENGINE (HYBRID) ---
def run_analysis(ticker, buy_price):
    try:
        stock = yf.Ticker(ticker)
        # Fetch 5 years for maximum training data
        hist = stock.history(period="5y")
        
        # Check if enough data exists
        if len(hist) < 200: 
            return {"error": "Insufficient Data for Analysis"}
        
        info = stock.info
        df = hist.copy()
        
        # SEARCH HANDLING: If buy_price is 0, use current price
        curr_price = df['Close'].iloc[-1]
        if buy_price == 0:
            buy_price = curr_price

        # --- A. FEATURE ENGINEERING (ALL INDICATORS) ---
        
        # 1. Moving Averages
        df['SMA_10'] = df['Close'].rolling(window=10).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['SMA_200'] = df['Close'].rolling(window=200).mean()
        
        # 2. RSI (Relative Strength Index)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # 3. MACD (Moving Average Convergence Divergence)
        ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
        ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = ema_12 - ema_26
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        
        # 4. Bollinger Bands
        df['BB_Mid'] = df['Close'].rolling(window=20).mean()
        df['BB_Std'] = df['Close'].rolling(window=20).std()
        df['BB_Up'] = df['BB_Mid'] + (2 * df['BB_Std'])
        df['BB_Low'] = df['BB_Mid'] - (2 * df['BB_Std'])
        
        # 5. ATR (Average True Range) - Volatility
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['ATR'] = true_range.rolling(14).mean()

        df.dropna(inplace=True)

        # --- B. AI PREDICTION MODEL (HYBRID) ---
        
        prediction_days = 5
        df['Target'] = df['Close'].shift(-prediction_days)
        
        features = ['Close', 'Volume', 'RSI', 'MACD', 'MACD_Signal', 'SMA_50', 'SMA_200', 'BB_Up', 'BB_Low', 'ATR']
        
        data_valid = df.dropna()
        X = data_valid[features]
        y = data_valid['Target']
        
        # Train/Test Split
        train_size = int(len(X) * 0.9)
        X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
        y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
        
        # HYBRID LOGIC: Try XGBoost -> Fallback to RandomForest
        model = None
        used_model = "RandomForest"
        
        if XGBOOST_AVAILABLE:
            try:
                model = XGBRegressor(
                    n_estimators=500, learning_rate=0.05, max_depth=5, 
                    subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
                )
                model.fit(X_train, y_train)
                used_model = "XGBoost"
            except:
                # If XGBoost crashes during fit (rare but possible), fallback
                model = None
        
        if model is None:
            # Fallback to robust Random Forest
            model = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42)
            model.fit(X_train, y_train)
            used_model = "RandomForest"
            
        # Calc Accuracy (MAE)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        accuracy_score = max(0, 100 - (mae / y_test.mean() * 100))
        
        # Future Prediction
        current_features = df[features].iloc[[-1]]
        pred_price = model.predict(current_features)[0]
        upside = ((pred_price - curr_price) / curr_price) * 100

        # --- C. WEIGHTED SCORING SYSTEM ---
        score = 50
        pros, cons = [], []
        
        # 1. Trend (Weight: 15)
        if df['SMA_50'].iloc[-1] > df['SMA_200'].iloc[-1]:
            score += 15
            pros.append("Long-term Uptrend (Golden Cross)")
        else:
            score -= 15
            cons.append("Long-term Downtrend (Death Cross)")
            
        # 2. Position (Weight: 10)
        if curr_price > df['SMA_50'].iloc[-1]:
            score += 10
            pros.append("Price > 50-Day SMA")
        else:
            score -= 10
            cons.append("Price < 50-Day SMA")
            
        # 3. Momentum (Weight: 10)
        if df['MACD'].iloc[-1] > df['MACD_Signal'].iloc[-1]:
            score += 10
            pros.append("MACD Buy Signal")
        else:
            score -= 10
            cons.append("MACD Sell Signal")
            
        # 4. RSI (Weight: 15 - Reversal)
        rsi_val = df['RSI'].iloc[-1]
        if rsi_val < 30:
            score += 15
            pros.append(f"Oversold (RSI {rsi_val:.0f})")
        elif rsi_val > 70:
            score -= 15
            cons.append(f"Overbought (RSI {rsi_val:.0f})")
            
        # 5. AI Prediction (Weight: 20)
        if upside > 3:
            score += 20
            pros.append(f"AI ({used_model}): +{upside:.1f}% Upside")
        elif upside < -2:
            score -= 20
            cons.append(f"AI ({used_model}): {upside:.1f}% Downside")
            
        # Final Verdict
        score = max(5, min(95, score))
        if score >= 65: verdict, v_cls = "STRONG BUY 🚀", "buy"
        elif score <= 35: verdict, v_cls = "EXIT NOW ❌", "sell"
        else: verdict, v_cls = "HOLD ✋", "wait"

        # --- D. CHART GENERATION ---
        img = io.BytesIO()
        plt.style.use('seaborn-v0_8-white') 
        fig, ax1 = plt.subplots(figsize=(10, 4.5), dpi=100)
        
        plot_df = df.iloc[-180:]
        dates = plot_df.index
        
        ax1.plot(dates, plot_df['Close'], color='#1e293b', linewidth=2, label='Price')
        ax1.plot(dates, plot_df['SMA_50'], color='#f59e0b', linestyle='--', linewidth=1.5, label='50 SMA')
        ax1.fill_between(dates, plot_df['BB_Up'], plot_df['BB_Low'], color='#e0f2fe', alpha=0.5, label='Volatility')
        ax1.scatter(dates[-1], curr_price, color='#2563eb', s=80, zorder=5, edgecolor='white', linewidth=2)
        
        ax1.set_title(f"{ticker} ({used_model})", fontweight='bold', loc='left', fontsize=14)
        ax1.grid(True, which='major', color='#f1f5f9')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        ax1.legend(loc='upper left', frameon=False, fontsize='small')
        
        fig.autofmt_xdate()
        plt.tight_layout()
        plt.savefig(img, format='png', bbox_inches='tight')
        img.seek(0)
        chart_b64 = base64.b64encode(img.getvalue()).decode()
        plt.close(fig)

        # --- E. DETAILED FUNDAMENTALS ---
        overview = {
            "Market Cap": fmt_cr(info.get('marketCap')),
            "Current Price": f"₹{curr_price:.2f}",
            "High / Low": f"₹{info.get('fiftyTwoWeekHigh',0)} / ₹{info.get('fiftyTwoWeekLow',0)}",
            "Stock P/E": f"{info.get('trailingPE',0):.2f}",
            "Book Value": f"₹{info.get('bookValue',0):.2f}",
            "Div Yield": fmt_pct(info.get('dividendYield')),
            "ROCE": f"{info.get('returnOnAssets', 0)*100:.2f}%", 
            "ROE": fmt_pct(info.get('returnOnEquity')),
            "Face Value": f"₹{info.get('regularMarketVolume', 10)/info.get('regularMarketVolume', 1):.0f}" if 'currency' in info else "₹10"
        }

        prom = info.get('heldPercentInsiders', 0) * 100
        fiis = info.get('heldPercentInstitutions', 0) * 100
        shareholding = {
            "Promoters": f"{prom:.2f}%",
            "FIIs/DIIs": f"{fiis:.2f}%",
            "Public": f"{100 - (prom + fiis):.2f}%"
        }

        quarterly = {}
        try:
            q = stock.quarterly_financials
            if not q.empty:
                latest = q.iloc[:, 0]
                sales = latest.get('Total Revenue', 0)
                op_profit = latest.get('Operating Income', 0)
                quarterly = {
                    "Sales": fmt_cr(sales),
                    "Expenses": fmt_cr(latest.get('Total Expenses', sales - op_profit)),
                    "Op. Profit": fmt_cr(op_profit),
                    "OPM": f"{(op_profit/sales)*100:.1f}%" if sales > 0 else "-",
                    "PBT": fmt_cr(latest.get('Pretax Income')),
                    "Net Profit": fmt_cr(latest.get('Net Income')),
                    "EPS": f"₹{latest.get('Basic EPS', 0):.2f}"
                }
            else: quarterly = {"Sales":"-", "Expenses":"-", "Op. Profit":"-", "OPM":"-", "PBT":"-", "Net Profit":"-", "EPS":"-"}
        except: quarterly = {"Sales":"-", "Expenses":"-", "Op. Profit":"-", "OPM":"-", "PBT":"-", "Net Profit":"-", "EPS":"-"}

        pnl = ((curr_price - buy_price)/buy_price)*100
        day_change = curr_price - info.get('previousClose', curr_price)

        news_items = []
        try:
            for n in (stock.news[:3] if stock.news else []):
                s = vader.polarity_scores(n['title'])['compound']
                label = "🟢" if s > 0.05 else "🔴" if s < -0.05 else "⚪"
                news_items.append({"title": n['title'], "label": label, "link": n['link']})
        except: pass

        return {
            "ticker": ticker, 
            "current_price": f"₹{curr_price:.2f}", 
            "buy_price": f"₹{buy_price:.2f}",
            "pnl": f"{pnl:+.2f}%", 
            "day_change": day_change,
            "verdict": verdict, 
            "verdict_class": v_cls, 
            "confidence": score,
            "predictions": {
                "Short": {"Action": "BUY" if upside>2 else "SELL", "Target": f"₹{pred_price:.0f}"},
                "Mid": {"Action": "HOLD", "Target": "Trend"},
                "Long": {"Action": "BULLISH" if curr_price > df['SMA_200'].iloc[-1] else "BEARISH", "Target": "Value"}
            },
            "overview": overview,
            "shareholding": shareholding,
            "quarterly": quarterly,
            "pros": pros, "cons": cons,
            "chart_image": chart_b64,
            # Include serialized OHLCV history so the frontend can render interactive charts
            "history": [
                {
                    "date": (lambda d: d.strftime('%Y-%m-%d') if hasattr(d, 'strftime') else str(d))(row.iloc[0]),
                    "open": float(row['Open']),
                    "high": float(row['High']),
                    "low": float(row['Low']),
                    "close": float(row['Close']),
                    "volume": int(row['Volume']) if 'Volume' in row else 0
                }
                for _, row in hist.reset_index().iterrows()
            ],
            "news": news_items
        }
        
    except Exception as e: return {"error": str(e)}

# --- ROUTES ---
@app.route('/')
def index(): return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files: return jsonify({"error": "No file"})
    return jsonify(process_file_smart(request.files['file']))

@app.route('/analyze', methods=['POST'])
def analyze_stock():
    d = request.json
    ticker = d['ticker']
    if not ticker.endswith('.NS') and not ticker.endswith('.BO'): ticker += '.NS'
    return jsonify(run_analysis(ticker, float(d.get('buy_price', 0))))

if __name__ == '__main__':
    app.run(debug=True, port=5000)