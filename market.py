import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
import ssl

# ==========================================
# 🔧 SYSTEM CONFIG (SSL & AI Fixes)
# ==========================================
# 1. Bypass Mac/Linux SSL Errors
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# 2. Download Sentiment Dictionary
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    print("[⬇️] Downloading AI Dictionary...")
    nltk.download('vader_lexicon')

class ZenithProPlus:
    def __init__(self, ticker, buy_price):
        self.user_ticker = ticker.upper()
        # Auto-detect Indian stocks
        self.symbol = f"{self.user_ticker}.NS" if not self.user_ticker.endswith(".NS") else self.user_ticker
        self.buy_price = float(buy_price)
        self.ticker_obj = yf.Ticker(self.symbol)
        
        # Data Storage
        self.hist_data = None
        self.market_data = None
        self.info = {}
        self.financials = None
        self.news = []
        self.vader = SentimentIntensityAnalyzer()
        
        # Analysis Storage
        self.fundamentals = {}
        self.quarterly = {}
        self.shareholding = {}
        self.analyst_data = {}
        self.is_new_listing = False

    def load_data(self):
        print(f"\n[📡] Connecting to Satellite... Fetching Deep Data for {self.symbol}...")
        try:
            self.info = self.ticker_obj.info
            self.hist_data = self.ticker_obj.history(period="max")
            self.financials = self.ticker_obj.quarterly_financials
            self.news = self.ticker_obj.news
            
            # Fetch Benchmark (Nifty 50) for Relative Strength
            self.market_data = yf.Ticker("^NSEI").history(period="6mo")
            
            if self.hist_data.empty: raise ValueError("No Data Found")
            
            # Check for IPOs / New Listings
            if len(self.hist_data) < 200:
                self.is_new_listing = True
                print("   ⚠️ New Listing Detected. Adjusting Algorithms.")
                
            return True
        except Exception as e:
            print(f"[❌] Data Error: {e}")
            return False

    # ==========================================
    # 1. MATHEMATICAL INDICATORS (Precision)
    # ==========================================
    def add_indicators(self, df):
        # Moving Averages
        df['50_DMA'] = df['Close'].rolling(50).mean()
        df['200_DMA'] = df['Close'].rolling(200).mean()
        
        # RSI (Momentum)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # VWAP (Institutional Volume Price)
        df['VWAP'] = (df['Volume'] * (df['High'] + df['Low'] + df['Close']) / 3).cumsum() / df['Volume'].cumsum()
        
        # ATR (Volatility / Risk)
        high_low = df['High'] - df['Low']
        true_range = np.max(pd.concat([high_low, np.abs(df['High'] - df['Close'].shift()), np.abs(df['Low'] - df['Close'].shift())], axis=1), axis=1)
        df['ATR'] = true_range.rolling(14).mean()
        
        df.dropna(inplace=True)
        return df

    def get_fibonacci_levels(self):
        # Calculate Pivot Points based on recent Price Action
        recent = self.hist_data.iloc[-20:]
        high = recent['High'].max()
        low = recent['Low'].min()
        close = recent['Close'].iloc[-1]
        
        pivot = (high + low + close) / 3
        r1 = (2 * pivot) - low
        s1 = (2 * pivot) - high
        
        return {"Pivot": pivot, "R1": r1, "S1": s1}

    def get_relative_strength(self):
        # Compare vs Nifty 50
        if self.market_data is None or self.market_data.empty: return "N/A"
        stock_ret = ((self.hist_data['Close'].iloc[-1] - self.hist_data['Close'].iloc[0]) / self.hist_data['Close'].iloc[0]) * 100
        market_ret = ((self.market_data['Close'].iloc[-1] - self.market_data['Close'].iloc[0]) / self.market_data['Close'].iloc[0]) * 100
        return f"{stock_ret - market_ret:+.2f}% (vs Nifty 50)"

    # ==========================================
    # 2. FUNDAMENTALS (Screener.in Replica)
    # ==========================================
    def analyze_fundamentals(self):
        i = self.info
        curr = self.hist_data['Close'].iloc[-1]
        
        # A. Key Metrics
        self.fundamentals = {
            "Market Cap": f"₹{i.get('marketCap', 0)/10000000:,.0f} Cr",
            "Current Price": f"₹{curr:.2f}",
            "High / Low": f"₹{i.get('fiftyTwoWeekHigh', 0)} / ₹{i.get('fiftyTwoWeekLow', 0)}",
            "Stock P/E": f"{i.get('trailingPE', 0):.2f}",
            "Book Value": f"₹{i.get('bookValue', 0):.2f}",
            "Dividend Yield": f"{i.get('dividendYield', 0)*100:.2f}%",
            "ROCE": f"{i.get('returnOnEquity', 0)*1.3*100:.2f}% (Est)",
            "ROE": f"{i.get('returnOnEquity', 0)*100:.2f}%",
            "Face Value": "₹10 (Default)", # Placeholder as API rarely provides this
        }

        # B. Shareholding
        prom = i.get('heldPercentInsiders', 0) * 100
        inst = i.get('heldPercentInstitutions', 0) * 100
        self.shareholding = {
            "Promoters": f"{prom:.2f}%",
            "FIIs/DIIs": f"{inst:.2f}%",
            "Public": f"{100-(prom+inst):.2f}%"
        }

        # C. Quarterly Results
        try:
            latest = self.financials.iloc[:, 0]
            sales = latest.get('Total Revenue', 0)
            net = latest.get('Net Income', 0)
            
            # Logic for missing Total Expenses
            exp = latest.get('Total Expenses', 0)
            if pd.isna(exp) or exp == 0: exp = latest.get('Operating Expense', 0)
            
            opm = ((sales-exp)/sales*100) if sales > 0 else 0
            eps = latest.get('Basic EPS', 0)

            self.quarterly = {
                "Sales": f"₹{sales/10000000:,.0f} Cr",
                "Expenses": f"₹{exp/10000000:,.0f} Cr",
                "Op Profit": f"₹{(sales-exp)/10000000:,.0f} Cr",
                "OPM %": f"{opm:.2f}%",
                "Net Profit": f"₹{net/10000000:,.0f} Cr",
                "EPS": f"₹{eps:.2f}"
            }
        except: self.quarterly = {"Status": "Data Unavailable"}

        # D. Debt & Analyst
        d_e = i.get('debtToEquity', 0)
        self.debt = f"{'Healthy ✅' if d_e < 50 else 'High Debt ⚠️'} (D/E: {d_e/100:.2f})"
        
        rec = i.get('recommendationKey', 'none').upper()
        tgt = i.get('targetMeanPrice', 0)
        self.analyst_data = {"Rating": rec, "Target": f"₹{tgt:,.2f}" if tgt else "N/A"}

    # ==========================================
    # 3. AI PREDICTION (Gradient Boosting)
    # ==========================================
    def run_ai_brain(self):
        print("   -> Training Gradient Boosting AI (High Precision)...")
        
        # 1. Sentiment Scan
        sent_score = 0
        if self.news:
            blobs = [self.vader.polarity_scores(n.get('title', ''))['compound'] for n in self.news[:5] if n.get('title')]
            if blobs: sent_score = sum(blobs) / len(blobs)
            
        # 2. Prepare Data
        df = self.hist_data.copy()
        df = self.add_indicators(df)
        
        if len(df) < 60: return sent_score, 0, 0, df, {}
        
        # 3. Train Model (Target: 7 Days Out)
        df['Target'] = df['Close'].shift(-7)
        features = ['Close', 'RSI', 'VWAP', 'ATR']
        
        X = np.array(df[features])[:-7]
        y = np.array(df['Target'])[:-7]
        
        gb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
        gb.fit(X, y)
        
        forecast = gb.predict([df[features].iloc[-1].values])[0]
        accuracy = gb.score(X, y) * 100
        
        # 4. Generate Strategy Signal
        curr = df['Close'].iloc[-1]
        vwap = df['VWAP'].iloc[-1]
        fib = self.get_fibonacci_levels()

        
        # Signal Logic
        action = "WAIT / WATCH ✋"
        
        # Buy Condition: AI Bullish + News Positive + Institutional Buying (Price > VWAP)
        if forecast > curr and sent_score > -0.1 and curr > vwap:
             action = "BUY 🟢"
        # Sell Condition: AI Bearish + News Negative
        elif forecast < curr and sent_score < 0:
             action = "SELL 🔴"
             
        strategy = {
            "Action": action,
            "Entry": "CMP" if "BUY" in action else f"Wait for ₹{fib['Pivot']:.2f}",
            "Stop Loss": f"₹{fib['S1']:.2f} (Fib S1)",
            "Target": f"₹{forecast:.2f} (AI Target)"
        }
        
        return sent_score, forecast, accuracy, df, strategy

    # ==========================================
    # 4. REPORT GENERATION
    # ==========================================
    def generate_report(self):
        if not self.load_data(): return
        
        self.analyze_fundamentals()
        s_score, forecast, acc, df, strat = self.run_ai_brain()
        
        curr = self.hist_data['Close'].iloc[-1]
        upside = ((forecast - curr)/curr)*100
        pnl = ((curr - self.buy_price)/self.buy_price)*100
        rel_str = self.get_relative_strength()
        
        print(f"\n{'='*65}")
        print(f"💎 ZENITH PRO+ REPORT: {self.symbol}")
        print(f"{'='*65}")
        
        print(f"\n🏗️ FUNDAMENTALS (Screener.in):")
        print(f"{'-'*30}")
        for k, v in self.fundamentals.items(): print(f"   • {k:<15} : {v}")
        
        print(f"\n🍰 SHAREHOLDING & DEBT:")
        print(f"   • Promoters      : {self.shareholding['Promoters']}")
        print(f"   • FIIs/DIIs      : {self.shareholding['FIIs/DIIs']}")
        print(f"   • Debt Health    : {self.debt}")

        print(f"\n📅 LATEST QUARTERLY RESULTS:")
        for k, v in self.quarterly.items(): print(f"   • {k:<15} : {v}")

        print(f"\n💰 YOUR POSITION:")
        print(f"   • Buy Price      : ₹{self.buy_price}")
        print(f"   • Current Price  : ₹{curr:.2f}")
        print(f"   • P&L            : {pnl:+.2f}%")
        
        print(f"\n👨‍💼 MARKET CONTEXT:")
        print(f"   • Relative Str.  : {rel_str}")
        print(f"   • Analyst Rating : {self.analyst_data['Rating']} (Target: {self.analyst_data['Target']})")
        
        print(f"\n🧠 AI PREDICTION (Gradient Boosting):")
        print(f"   • Market Mood    : {'Bullish 🐂' if s_score > 0 else 'Bearish 🐻'} (Score: {s_score:.2f})")
        print(f"   • AI Target (7d) : ₹{forecast:.2f} ({upside:+.2f}%)")
        print(f"   • Model Accuracy : {acc:.1f}%")
        
        print(f"\n📢 ACTIONABLE SIGNAL:")
        print(f"   {'='*40}")
        print(f"   👉 ACTION      : {strat.get('Action', 'N/A')}")
        print(f"   👉 ENTRY ZONE  : {strat.get('Entry', 'N/A')}")
        print(f"   👉 STOP LOSS   : {strat.get('Stop Loss', 'N/A')}")
        print(f"   👉 TARGET      : {strat.get('Target', 'N/A')}")
        print(f"   {'='*40}")
        
        self.plot_charts(df)

    def plot_charts(self, df):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        
        # Graph 1: Price + VWAP + 200 DMA + Fib
        ax1.plot(df.index, df['Close'], label='Price', color='blue')
        ax1.plot(df.index, df['VWAP'], label='VWAP (Inst. Price)', color='orange', linestyle='--')
        
        if not self.is_new_listing:
            ax1.plot(df.index, df['200_DMA'], label='200 DMA', color='red')
            
        fib = self.get_fibonacci_levels()
        ax1.axhline(fib['Pivot'], color='black', linestyle=':', label='Pivot')
        ax1.set_title(f"{self.symbol} - Trend & Key Levels")
        ax1.legend()
        ax1.grid()
        
        # Graph 2: RSI
        ax2.plot(df.index, df['RSI'], label='RSI Momentum', color='purple')
        ax2.axhline(70, color='red', linestyle='--')
        ax2.axhline(30, color='green', linestyle='--')
        ax2.set_title("Momentum (Timing)")
        ax2.legend()
        ax2.grid()
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    t = input("Enter Stock (e.g. ZOMATO): ")
    try:
        b = float(input("Enter Buy Price: "))
        engine = ZenithProPlus(t, b)
        engine.generate_report()
    except Exception as e: print(f"Error: {e}")