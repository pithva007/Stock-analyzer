import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
import ssl

# ==========================================
# 🔧 SSL & NLTK BYPASS
# ==========================================
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    print("[⬇️] Downloading AI Dictionary...")
    nltk.download('vader_lexicon')

class ZenithProPlusEngine:
    def __init__(self, ticker, buy_price):
        self.user_ticker = ticker.upper()
        self.symbol = f"{self.user_ticker}.NS" if not self.user_ticker.endswith(".NS") else self.user_ticker
        self.buy_price = float(buy_price)
        self.ticker_obj = yf.Ticker(self.symbol)
        
        self.hist_data = None
        self.info = {}
        self.financials = None
        self.balance_sheet = None
        self.news = []
        self.vader = SentimentIntensityAnalyzer()
        
        # Data Containers
        self.fundamentals = {}
        self.quarterly = {}
        self.shareholding = {}
        self.analyst_data = {}
        self.is_new_listing = False

    def load_data(self):
        print(f"\n[📡] Connecting to Satellite... Fetching Deep Data for {self.symbol}...")
        try:
            self.info = self.ticker_obj.info
            self.hist_data = self.ticker_obj.history(period="2y")
            self.financials = self.ticker_obj.quarterly_financials
            self.balance_sheet = self.ticker_obj.balance_sheet
            self.news = self.ticker_obj.news
            
            # Fetch Nifty 50 for Relative Strength
            self.market_data = yf.Ticker("^NSEI").history(period="6mo")
            
            if self.hist_data.empty: raise ValueError("No Data Found")
            
            if len(self.hist_data) < 200:
                self.is_new_listing = True
                print("   ⚠️ New Listing Detected. Adjusting Algorithms.")
                
            return True
        except Exception as e:
            print(f"[❌] Data Error: {e}")
            return False

    # ==========================================
    # 1. DETAILED FUNDAMENTALS (Screener.in Style)
    # ==========================================
    def analyze_fundamentals(self):
        i = self.info
        curr = self.hist_data['Close'].iloc[-1]
        
        # A. Core Screener Stats
        self.fundamentals = {
            "Market Cap": f"₹{i.get('marketCap', 0)/10000000:,.0f} Cr",
            "Current Price": f"₹{curr:.2f}",
            "High / Low": f"₹{i.get('fiftyTwoWeekHigh', 0)} / ₹{i.get('fiftyTwoWeekLow', 0)}",
            "Stock P/E": f"{i.get('trailingPE', 0):.2f}",
            "Book Value": f"₹{i.get('bookValue', 0):.2f}",
            "Dividend Yield": f"{i.get('dividendYield', 0)*100:.2f}%",
            "ROCE": f"{i.get('returnOnEquity', 0)*1.3*100:.2f}% (Est)",
            "ROE": f"{i.get('returnOnEquity', 0)*100:.2f}%",
            "Face Value": "₹10 (Default)",
        }

        # B. Shareholding Pattern
        promoters = i.get('heldPercentInsiders', 0) * 100
        fiis = i.get('heldPercentInstitutions', 0) * 100
        public = 100 - (promoters + fiis)
        self.shareholding = {
            "Promoters": f"{promoters:.2f}%",
            "FIIs/DIIs": f"{fiis:.2f}%",
            "Public": f"{public:.2f}%"
        }

        # C. Detailed Quarterly Results
        try:
            latest = self.financials.iloc[:, 0]
            sales = latest.get('Total Revenue', 0)
            net_profit = latest.get('Net Income', 0)
            
            # Smart Expense Calculation
            exp = latest.get('Total Expenses', 0)
            if pd.isna(exp) or exp == 0: exp = latest.get('Operating Expense', 0)
            
            # Operating Profit
            op_profit = sales - exp
            opm = ((op_profit) / sales * 100) if sales > 0 else 0
            
            # Tax & EPS
            tax = latest.get('Tax Provision', 0)
            pbt = net_profit + tax
            eps = latest.get('Basic EPS', 0)

            self.quarterly = {
                "Sales": f"₹{sales/10000000:,.0f} Cr",
                "Expenses": f"₹{exp/10000000:,.0f} Cr",
                "Op. Profit": f"₹{op_profit/10000000:,.0f} Cr",
                "OPM %": f"{opm:.2f}%",
                "PBT": f"₹{pbt/10000000:,.0f} Cr",
                "Net Profit": f"₹{net_profit/10000000:,.0f} Cr",
                "EPS": f"₹{eps:.2f}"
            }
        except:
            self.quarterly = {"Status": "Data Unavailable"}

        # D. Analyst Consensus
        tgt = i.get('targetMeanPrice', 0)
        rec = i.get('recommendationKey', 'none').upper()
        self.analyst_data = {
            "Rating": rec,
            "Target": f"₹{tgt:,.2f}" if tgt else "N/A"
        }

    # ==========================================
    # 2. ADVANCED AI & STRATEGY
    # ==========================================
    def add_indicators(self, df):
        df['50_DMA'] = df['Close'].rolling(50).mean()
        df['200_DMA'] = df['Close'].rolling(200).mean()
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # VWAP
        df['VWAP'] = (df['Volume'] * (df['High'] + df['Low'] + df['Close']) / 3).cumsum() / df['Volume'].cumsum()
        
        # ATR (Volatility)
        high_low = df['High'] - df['Low']
        true_range = np.max(pd.concat([high_low, np.abs(df['High'] - df['Close'].shift()), np.abs(df['Low'] - df['Close'].shift())], axis=1), axis=1)
        df['ATR'] = true_range.rolling(14).mean()
        
        df.dropna(inplace=True)
        return df

    def get_fibonacci(self):
        recent = self.hist_data.iloc[-20:]
        high = recent['High'].max()
        low = recent['Low'].min()
        close = recent['Close'].iloc[-1]
        pivot = (high + low + close) / 3
        return {"Pivot": pivot, "R1": (2*pivot)-low, "S1": (2*pivot)-high}

    def run_ai_analysis(self):
        print("   -> Training Gradient Boosting AI...")
        
        # Sentiment
        sent_score = 0
        if self.news:
            blobs = [self.vader.polarity_scores(n.get('title', ''))['compound'] for n in self.news[:5] if n.get('title')]
            if blobs: sent_score = sum(blobs) / len(blobs)

        # AI Model
        df = self.hist_data.copy()
        df = self.add_indicators(df)
        
        if len(df) < 60: return sent_score, 0, 0, df, {}
        
        df['Target'] = df['Close'].shift(-7)
        features = ['Close', 'RSI', 'VWAP', 'ATR']
        
        X = np.array(df[features])[:-7]
        y = np.array(df['Target'])[:-7]
        
        gb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
        gb.fit(X, y)
        
        forecast = gb.predict([df[features].iloc[-1].values])[0]
        accuracy = gb.score(X, y) * 100
        
        # Strategy Signal
        curr = df['Close'].iloc[-1]
        fib = self.get_fibonacci()
        
        action = "WAIT ✋"
        if forecast > curr and sent_score > 0 and curr > df['VWAP'].iloc[-1]:
            action = "STRONG BUY 🚀"
        elif forecast < curr and sent_score < 0:
            action = "STRONG SELL 🔴"
            
        strategy = {
            "Action": action,
            "Entry": f"Above ₹{fib['Pivot']:.2f}",
            "Stop Loss": f"₹{fib['S1']:.2f}",
            "Target": f"₹{fib['R1']:.2f}"
        }
        
        return sent_score, forecast, accuracy, df, strategy

    # ==========================================
    # 3. FINAL REPORT
    # ==========================================
    def generate_report(self):
        if not self.load_data(): return
        
        self.analyze_fundamentals()
        s_score, forecast, acc, df, strategy = self.run_ai_analysis()
        
        curr = self.hist_data['Close'].iloc[-1]
        upside = ((forecast - curr)/curr)*100
        pnl = ((curr - self.buy_price)/self.buy_price)*100
        
        print(f"\n{'='*60}")
        print(f"💎 ZENITH PRO+ REPORT: {self.symbol}")
        print(f"{'='*60}")
        
        print(f"\n🏗️ FUNDAMENTALS (Detailed):")
        for k, v in self.fundamentals.items(): print(f"   • {k:<15} : {v}")
        
        print(f"\n🍰 SHAREHOLDING PATTERN:")
        for k, v in self.shareholding.items(): print(f"   • {k:<15} : {v}")

        print(f"\n📅 LATEST QUARTERLY RESULTS:")
        for k, v in self.quarterly.items(): print(f"   • {k:<15} : {v}")

        print(f"\n👨‍💼 ANALYST CONSENSUS:")
        print(f"   • Rating         : {self.analyst_data['Rating']}")
        print(f"   • Target Price   : {self.analyst_data['Target']}")

        print(f"\n💰 YOUR POSITION:")
        print(f"   • P&L            : {pnl:+.2f}%")
        
        print(f"\n🧠 AI PREDICTION (Gradient Boosting):")
        print(f"   • Market Mood    : {'Bullish 🐂' if s_score > 0 else 'Bearish 🐻'}")
        print(f"   • AI Target (7d) : ₹{forecast:.2f} ({upside:+.2f}%)")
        print(f"   • Model Accuracy : {acc:.1f}%")
        
        print(f"\n📢 ACTIONABLE SIGNAL:")
        print(f"   -----------------------------------")
        print(f"   👉 ACTION      : {strategy['Action']}")
        print(f"   👉 ENTRY ZONE  : {strategy['Entry']}")
        print(f"   👉 STOP LOSS   : {strategy['Stop Loss']}")
        print(f"   👉 TARGET      : {strategy['Target']}")
        print(f"   -----------------------------------")
        
        print(f"{'='*60}")
        self.plot_charts(df)

    def plot_charts(self, df):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        
        # Graph 1: Price + VWAP + Fib
        ax1.plot(df.index, df['Close'], label='Price', color='blue')
        ax1.plot(df.index, df['VWAP'], label='VWAP (Inst. Price)', color='orange', linestyle='--')
        fib = self.get_fibonacci()
        ax1.axhline(fib['Pivot'], color='black', linestyle=':', label='Pivot (Support)')
        ax1.set_title(f"{self.symbol} - Price & Key Levels")
        ax1.legend()
        ax1.grid()
        
        # Graph 2: RSI
        ax2.plot(df.index, df['RSI'], label='RSI', color='purple')
        ax2.axhline(70, color='red', linestyle='--')
        ax2.axhline(30, color='green', linestyle='--')
        ax2.set_title("RSI Momentum")
        ax2.legend()
        ax2.grid()
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    t = input("Enter Stock (e.g. TATASTEEL): ")
    try:
        b = float(input("Enter Buy Price: "))
        engine = ZenithProPlusEngine(t, b)
        engine.generate_report()
    except Exception as e: print(f"Error: {e}")