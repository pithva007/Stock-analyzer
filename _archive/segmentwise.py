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

class UniversalZenithEngine:
    def __init__(self, ticker, buy_price):
        self.user_ticker = ticker.upper()
        self.symbol = f"{self.user_ticker}.NS" if not self.user_ticker.endswith(".NS") else self.user_ticker
        self.buy_price = float(buy_price)
        self.ticker_obj = yf.Ticker(self.symbol)
        
        self.hist_data = None
        self.info = {}
        self.financials = None
        self.news = []
        self.vader = SentimentIntensityAnalyzer()
        self.fundamentals = {}
        self.is_new_listing = False

    def load_data(self):
        print(f"\n[📡] Connecting to Satellite... Fetching Universal Data for {self.symbol}...")
        try:
            self.info = self.ticker_obj.info
            self.hist_data = self.ticker_obj.history(period="max")
            self.financials = self.ticker_obj.quarterly_financials
            self.news = self.ticker_obj.news
            
            if self.hist_data.empty: raise ValueError("No Data Found")
            
            if len(self.hist_data) < 200:
                self.is_new_listing = True
                print("   ⚠️ New Listing Detected.")
                
            return True
        except Exception as e:
            print(f"[❌] Data Error: {e}")
            return False

    # ==========================================
    # 1. INDICATORS (Math)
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
        return {"Pivot": pivot, "R1": (2*pivot)-low, "S1": (2*pivot)-high, "R2": pivot + (high-low)}

    # ==========================================
    # 2. FUNDAMENTALS (Detailed Screener Style)
    # ==========================================
    def analyze_fundamentals(self):
        i = self.info
        curr = self.hist_data['Close'].iloc[-1]
        
        self.fundamentals = {
            "Market Cap": f"₹{i.get('marketCap', 0)/10000000:,.0f} Cr",
            "P/E Ratio": f"{i.get('trailingPE', 0):.2f}",
            "ROCE": f"{i.get('returnOnEquity', 0)*1.3*100:.2f}%",
            "ROE": f"{i.get('returnOnEquity', 0)*100:.2f}%",
            "Book Value": f"₹{i.get('bookValue', 0):.2f}",
            "Div Yield": f"{i.get('dividendYield', 0)*100:.2f}%"
        }
        
        d_e = i.get('debtToEquity', 0)
        verdict = "Healthy ✅" if d_e < 50 else "High Debt ⚠️" if d_e > 150 else "Moderate"
        self.debt = f"{verdict} ({d_e/100:.2f})"

    # ==========================================
    # 3. MULTI-TIMEFRAME AI ENGINE
    # ==========================================
    def run_universal_ai(self):
        print("   -> Running 3-Layer AI Analysis (Short/Mid/Long)...")
        
        df = self.hist_data.copy()
        df = self.add_indicators(df)
        
        if len(df) < 60: return {}, df
        
        curr = df['Close'].iloc[-1]
        atr = df['ATR'].iloc[-1]
        fib = self.get_fibonacci()
        
        # 1. SHORT TERM (7 Days) - Momentum Focus
        df['Target_7'] = df['Close'].shift(-7)
        gb_short = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)
        X_s = np.array(df[['Close', 'RSI', 'VWAP', 'ATR']])[:-7]
        y_s = np.array(df['Target_7'].dropna())
        gb_short.fit(X_s, y_s)
        pred_7 = gb_short.predict([df[['Close', 'RSI', 'VWAP', 'ATR']].iloc[-1].values])[0]
        
        # Short Term Signal
        action_s = "WAIT ✋"
        if curr > df['VWAP'].iloc[-1] and df['RSI'].iloc[-1] < 70 and pred_7 > curr:
            action_s = "BUY (Swing) 🟢"
        elif curr < df['VWAP'].iloc[-1]:
            action_s = "SELL (Swing) 🔴"
            
        short_term = {
            "Forecast": pred_7,
            "Action": action_s,
            "Entry": "CMP" if "BUY" in action_s else "Wait for Dip",
            "Stop": curr - (atr * 1.5),
            "Target": pred_7
        }

        # 2. MID TERM (30 Days) - Trend Focus
        df['Target_30'] = df['Close'].shift(-30)
        gb_mid = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)
        X_m = np.array(df[['Close', '50_DMA', 'RSI']])[:-30]
        y_m = np.array(df['Target_30'].dropna())
        gb_mid.fit(X_m, y_m)
        pred_30 = gb_mid.predict([df[['Close', '50_DMA', 'RSI']].iloc[-1].values])[0]
        
        # Mid Term Signal
        action_m = "HOLD 🟡"
        if curr > df['50_DMA'].iloc[-1] and pred_30 > curr:
            action_m = "ACCUMULATE 🟢"
        elif curr < df['50_DMA'].iloc[-1]:
            action_m = "REDUCE 🔴"
            
        mid_term = {
            "Forecast": pred_30,
            "Action": action_m,
            "Entry": f"Above ₹{fib['Pivot']:.2f}",
            "Stop": fib['S1'],
            "Target": fib['R1']
        }

        # 3. LONG TERM (Investing) - Fundamental Focus
        # (No AI Price prediction for long term, uses Fundamentals + 200 DMA)
        dma200 = df['200_DMA'].iloc[-1] if '200_DMA' in df else 0
        roce = float(self.fundamentals['ROCE'].replace('%',''))
        
        action_l = "AVOID 🔴"
        if curr > dma200 and roce > 15:
            action_l = "STRONG BUY (Wealth) 💎"
        elif curr < dma200 and roce > 15:
            action_l = "WAIT (Good Stock/Bad Trend) 🟡"
        elif roce < 10:
            action_l = "EXIT (Bad Fundamentals) ❌"
            
        long_term = {
            "Action": action_l,
            "Entry": f"Near ₹{dma200:.2f}" if dma200 > 0 else "N/A",
            "Stop": "Quarterly Review",
            "Target": "Wealth Creation (3-5 Yrs)"
        }

        return {"Short": short_term, "Mid": mid_term, "Long": long_term}, df

    # ==========================================
    # 4. REPORT
    # ==========================================
    def generate_report(self):
        if not self.load_data(): return
        
        self.analyze_fundamentals()
        signals, df = self.run_universal_ai()
        if not signals: return
        
        curr = self.hist_data['Close'].iloc[-1]
        pnl = ((curr - self.buy_price)/self.buy_price)*100
        
        print(f"\n{'='*65}")
        print(f"🌍 UNIVERSAL ZENITH REPORT: {self.symbol}")
        print(f"{'='*65}")
        
        print(f"\n📊 FUNDAMENTAL HEALTH (The Base):")
        print(f"   • Market Cap     : {self.fundamentals['Market Cap']}")
        print(f"   • P/E Ratio      : {self.fundamentals['P/E Ratio']}")
        print(f"   • ROCE           : {self.fundamentals['ROCE']}")
        print(f"   • Debt Health    : {self.debt}")
        
        print(f"\n💰 YOUR POSITION:")
        print(f"   • P&L            : {pnl:+.2f}% (Current: ₹{curr:.2f})")
        
        print(f"\n{'='*65}")
        print(f"🚀 SECTION 1: SHORT TERM (Swing / 7 Days)")
        print(f"{'-'*65}")
        s = signals['Short']
        print(f"   • AI Forecast    : ₹{s['Forecast']:.2f}")
        print(f"   👉 ACTION        : {s['Action']}")
        print(f"   👉 ENTRY ZONE    : {s['Entry']}")
        print(f"   👉 STOP LOSS     : ₹{s['Stop']:.2f} (Strict)")
        print(f"   👉 TARGET        : ₹{s['Target']:.2f}")

        print(f"\n{'='*65}")
        print(f"📈 SECTION 2: MID TERM (Position / 1 Month)")
        print(f"{'-'*65}")
        m = signals['Mid']
        print(f"   • AI Forecast    : ₹{m['Forecast']:.2f}")
        print(f"   👉 ACTION        : {m['Action']}")
        print(f"   👉 ENTRY ZONE    : {m['Entry']}")
        print(f"   👉 STOP LOSS     : ₹{m['Stop']:.2f} (Fib S1)")
        print(f"   👉 TARGET        : ₹{m['Target']:.2f} (Fib R1)")

        print(f"\n{'='*65}")
        print(f"💎 SECTION 3: LONG TERM (Investing / >1 Year)")
        print(f"{'-'*65}")
        l = signals['Long']
        print(f"   👉 ACTION        : {l['Action']}")
        print(f"   👉 IDEAL ENTRY   : {l['Entry']}")
        print(f"   👉 STRATEGY      : {l['Target']}")
        
        print(f"{'='*65}")
        self.plot_charts(df)

    def plot_charts(self, df):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        
        # Graph 1: Price + VWAP + 200 DMA
        ax1.plot(df.index, df['Close'], label='Price', color='blue')
        ax1.plot(df.index, df['VWAP'], label='VWAP (Short Term)', color='orange', linestyle='--')
        if not self.is_new_listing:
            ax1.plot(df.index, df['200_DMA'], label='200 DMA (Long Term)', color='red', linewidth=2)
        ax1.set_title(f"{self.symbol} - Universal Trend Analysis")
        ax1.legend()
        ax1.grid()
        
        # Graph 2: RSI
        ax2.plot(df.index, df['RSI'], label='RSI Momentum', color='purple')
        ax2.axhline(70, color='red', linestyle='--')
        ax2.axhline(30, color='green', linestyle='--')
        ax2.set_title("Entry Timing (RSI)")
        ax2.legend()
        ax2.grid()
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    t = input("Enter Stock (e.g. ZOMATO): ")
    try:
        b = float(input("Enter Buy Price: "))
        engine = UniversalZenithEngine(t, b)
        engine.generate_report()
    except Exception as e: print(f"Error: {e}")