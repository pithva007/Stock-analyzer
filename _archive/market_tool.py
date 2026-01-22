import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from textblob import TextBlob

class UltraStockEngine:
    def __init__(self, ticker, buy_price):
        self.user_ticker = ticker.upper()
        self.symbol = f"{self.user_ticker}.NS" if not self.user_ticker.endswith(".NS") else self.user_ticker
        self.buy_price = float(buy_price)
        self.ticker_obj = yf.Ticker(self.symbol)
        
        # Data Containers
        self.info = {}
        self.hist_data = None
        self.financials = None
        self.news = []
        
        # Analysis Storage
        self.basic_ratios = {}
        self.shareholding = {}
        self.quarterly = {}
        self.debt_profile = {}
        self.technical_verdict = ""
        self.is_new_listing = False

    def load_data(self):
        print(f"\n[⏳] Connecting to Satellite... Fetching deep data for {self.symbol}...")
        try:
            self.info = self.ticker_obj.info
            self.hist_data = self.ticker_obj.history(period="max") # Fetch max for IPO logic
            self.financials = self.ticker_obj.quarterly_financials
            self.news = self.ticker_obj.news
            
            if self.hist_data.empty: raise ValueError("No Data Found")
            
            # Check for New Listing (< 200 days)
            if len(self.hist_data) < 200:
                self.is_new_listing = True
                print(f"   ⚠️ NOTE: New Listing detected. Adjusting analysis...")
                
            print("[✅] Data Stream Active.")
            return True
        except Exception as e:
            print(f"[❌] Error: {e}")
            return False

    # ==========================================
    # 1. COMPREHENSIVE FUNDAMENTALS (Screener Style)
    # ==========================================
    def analyze_fundamentals(self):
        print("   -> Calculating All Screener.in Metrics...")
        i = self.info
        
        # --- A. Basic Ratios ---
        curr_price = self.hist_data['Close'].iloc[-1]
        self.basic_ratios = {
            "Market Cap": f"₹{i.get('marketCap', 0)/10000000:,.0f} Cr",
            "Current Price": f"₹{curr_price:.2f}",
            "High / Low": f"₹{i.get('fiftyTwoWeekHigh', 0)} / ₹{i.get('fiftyTwoWeekLow', 0)}",
            "Stock P/E": f"{i.get('trailingPE', 0):.2f}",
            "Book Value": f"₹{i.get('bookValue', 0):.2f}",
            "Dividend Yield": f"{i.get('dividendYield', 0)*100:.2f}%",
            "ROCE": f"{i.get('returnOnEquity', 0)*1.3*100:.2f}% (Est)",
            "ROE": f"{i.get('returnOnEquity', 0)*100:.2f}%",
            "Face Value": "₹10 (Default)",
        }

        # --- B. Shareholding ---
        promoters = i.get('heldPercentInsiders', 0) * 100
        institutions = i.get('heldPercentInstitutions', 0) * 100
        public = 100 - (promoters + institutions)
        self.shareholding = {
            "Promoters": f"{promoters:.2f}%",
            "FIIs/DIIs": f"{institutions:.2f}%",
            "Public": f"{public:.2f}%"
        }

        # --- C. Quarterly Results (Sales, Exp, Profit) ---
        try:
            # Grab the latest column (most recent quarter)
            latest = self.financials.iloc[:, 0] 
            
            sales = latest.get('Total Revenue', 0)
            net_profit = latest.get('Net Income', 0)
            
            # Expense Logic: If 'Total Expenses' missing, calc as Sales - Net Income (approx)
            exp = latest.get('Total Expenses', 0) 
            if pd.isna(exp) or exp == 0:
                exp = latest.get('Operating Expense', 0)
                
            op_profit = sales - exp
            opm = (op_profit / sales * 100) if sales > 0 else 0
            eps = latest.get('Basic EPS', 0)
            if pd.isna(eps): eps = i.get('trailingEps', 0)

            self.quarterly = {
                "Sales": f"₹{sales/10000000:,.0f} Cr",
                "Expenses": f"₹{exp/10000000:,.0f} Cr",
                "Op. Profit": f"₹{op_profit/10000000:,.0f} Cr",
                "OPM %": f"{opm:.2f}%",
                "Net Profit": f"₹{net_profit/10000000:,.0f} Cr",
                "EPS": f"₹{eps:.2f}"
            }
        except:
            self.quarterly = {"Status": "Quarterly Data Unavailable in API"}

        # --- D. Debt Profile ---
        total_debt = i.get('totalDebt', 0)
        d_e = i.get('debtToEquity', 0)
        debt_verdict = "Healthy ✅"
        if d_e > 150: debt_verdict = "High Debt (Risky) ⚠️"
        elif d_e < 10: debt_verdict = "Debt Free 💎"
        
        self.debt_profile = {
            "Total Debt": f"₹{total_debt/10000000:,.0f} Cr",
            "Debt/Eq Ratio": f"{d_e/100:.2f}",
            "Verdict": debt_verdict
        }

    # ==========================================
    # 2. TECHNICALS (Smart IPO Mode)
    # ==========================================
    def analyze_technicals(self):
        print("   -> Analyzing Chart Patterns...")
        
        # 50 DMA
        if len(self.hist_data) >= 50:
            self.hist_data['50_DMA'] = self.hist_data['Close'].rolling(50).mean()
        else:
            self.hist_data['50_DMA'] = np.nan

        # 200 DMA (Only if enough data)
        if not self.is_new_listing:
            self.hist_data['200_DMA'] = self.hist_data['Close'].rolling(200).mean()
            curr = self.hist_data['Close'].iloc[-1]
            dma200 = self.hist_data['200_DMA'].iloc[-1]
            
            if curr > dma200: self.technical_verdict = "BULLISH (Trend is UP) 🐂"
            else: self.technical_verdict = "BEARISH (Trend is DOWN) 🐻"
        else:
            self.technical_verdict = "VOLATILE (New Listing) ⚠️"

        return self.hist_data['Close'].iloc[-1]

    # ==========================================
    # 3. AI PREDICTION
    # ==========================================
    def predict(self):
        print("   -> Running AI Models...")
        sent_score = 0
        if self.news:
            blobs = [TextBlob(n.get('title', '')).sentiment.polarity for n in self.news[:5] if n.get('title')]
            if blobs: sent_score = sum(blobs)/len(blobs)
        
        # ML needs > 60 days
        if len(self.hist_data) < 60: return sent_score, 0
            
        df = self.hist_data[['Close']].dropna().copy()
        df['Target'] = df['Close'].shift(-30)
        df.dropna(inplace=True)
        
        if df.empty: return sent_score, 0
        
        model = LinearRegression().fit(np.array(df['Close']).reshape(-1,1), df['Target'])
        pred = model.predict([[self.hist_data['Close'].iloc[-1]]])[0]
        return sent_score, pred

    # ==========================================
    # 4. REPORT GENERATOR
    # ==========================================
    def generate_report(self):
        if not self.load_data(): return
        
        self.analyze_fundamentals()
        curr_price = self.analyze_technicals()
        sent, pred = self.predict()
        
        print(f"\n{'='*60}")
        print(f"🚀 ULTRA STOCK ENGINE: {self.symbol}")
        print(f"{'='*60}")
        
        # 1. SCREENER FUNDAMENTALS
        print(f"\n🏗️ FUNDAMENTALS (Screener.in Style):")
        for k, v in self.basic_ratios.items(): print(f"   • {k:<15} : {v}")

        # 2. DEBT
        print(f"\n💳 DEBT PROFILE:")
        for k, v in self.debt_profile.items(): print(f"   • {k:<15} : {v}")

        # 3. SHAREHOLDING
        print(f"\n🍰 SHAREHOLDING:")
        for k, v in self.shareholding.items(): print(f"   • {k:<15} : {v}")

        # 4. QUARTERLY RESULTS
        print(f"\n📅 LATEST QUARTERLY RESULTS:")
        for k, v in self.quarterly.items(): print(f"   • {k:<15} : {v}")

        # 5. YOUR POSITION
        pnl = ((curr_price - self.buy_price)/self.buy_price)*100
        print(f"\n💰 YOUR POSITION:")
        print(f"   • Buy Price      : ₹{self.buy_price}")
        print(f"   • Current Price  : ₹{curr_price:.2f}")
        print(f"   • P&L            : {pnl:+.2f}%")

        # 6. VERDICT
        print(f"\n🔮 AI & TECHNICAL VERDICT:")
        print(f"   • Trend          : {self.technical_verdict}")
        print(f"   • Market Mood    : {'Positive' if sent > 0 else 'Negative'}")
        if pred > 0: print(f"   • AI Target (30d): ₹{pred:.2f}")
        
        print(f"\n📢 FINAL ADVICE:")
        if pnl < -5 and "BEARISH" in self.technical_verdict:
            print("   👉 CRITICAL: You are losing money and the trend is Down. EXIT / STOP LOSS recommended.")
        elif pnl > 10 and sent > 0:
            print("   👉 STRONG: You are in profit and sentiment is good. HOLD for more gains.")
        else:
            print("   👉 HOLD/WATCH: Market is mixed. Don't take aggressive action yet.")
            
        print(f"{'='*60}")
        
        # GRAPH
        plt.figure(figsize=(10,5))
        plt.plot(self.hist_data['Close'], label='Price')
        if '50_DMA' in self.hist_data.columns:
            plt.plot(self.hist_data['50_DMA'], label='50 DMA (Green)', linestyle='--')
        if not self.is_new_listing:
            plt.plot(self.hist_data['200_DMA'], label='200 DMA (Red)', color='red')
            
        plt.title(f"{self.symbol} - Technical Analysis")
        plt.legend()
        plt.show()

if __name__ == "__main__":
    t = input("Enter Stock (e.g. BHEL, ZOMATO): ")
    try:
        b = float(input("Enter Buy Price: "))
        engine = UltraStockEngine(t, b)
        engine.generate_report()
    except Exception as e: print(f"Error: {e}")