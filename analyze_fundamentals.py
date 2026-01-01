import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from textblob import TextBlob  # For Sentiment Analysis
import datetime

class SuperStockEngine:
    def __init__(self, ticker):
        # Handle Indian Ticker Suffix automatically
        self.clean_ticker = ticker.upper()
        self.symbol = f"{self.clean_ticker}.NS" if not ticker.endswith(".NS") else ticker.upper()
        self.ticker_obj = yf.Ticker(self.symbol)
        
        # Data Containers
        self.info = {}
        self.hist_data = None
        self.financials = None
        self.balance_sheet = None
        self.cashflow = None
        self.news = []
        
        # Analysis Results
        self.sentiment_score = 0
        self.ml_prediction = 0
        self.fundamental_data = {}

    def load_data(self):
        print(f"\n[⏳] Fetching massive dataset for {self.symbol}...")
        try:
            self.info = self.ticker_obj.info
            self.hist_data = self.ticker_obj.history(period="5y") # Need long history for ML
            self.financials = self.ticker_obj.financials
            self.balance_sheet = self.ticker_obj.balance_sheet
            self.cashflow = self.ticker_obj.cashflow
            self.news = self.ticker_obj.news
            
            if self.hist_data.empty:
                raise ValueError("No Data Found")
            print("[✅] Data Download Complete.")
            return True
        except Exception as e:
            print(f"[❌] Data Error: {e}")
            return False

    # ==========================================
    # 1. SCREENER.IN STYLE FUNDAMENTALS
    # ==========================================
    def analyze_fundamentals(self):
        """Calculates metrics specifically requested (Screener.in style)"""
        print("   -> Calculating Screener.in Metrics...")
        
        # Helper to safely get data
        def get_fin(df, keys):
            for k in keys:
                if k in df.index: return df.loc[k].iloc[0]
            return 0

        # 1. Basic Info
        current_price = self.hist_data['Close'].iloc[-1]
        market_cap = self.info.get('marketCap', 0) / 10000000 # In Cr
        high_low = f"{self.info.get('fiftyTwoWeekHigh', 0)} / {self.info.get('fiftyTwoWeekLow', 0)}"
        pe = self.info.get('trailingPE', 0)
        book_value = self.info.get('bookValue', 0)
        roce = self.info.get('returnOnEquity', 0) * 1.5 # Approximation as ROCE isn't standard in US GAAP
        roe = self.info.get('returnOnEquity', 0) * 100
        
        # 2. Quarterly/Annual Results Parsing (Sales, Exp, OPM)
        sales = get_fin(self.financials, ['Total Revenue', 'Total Revenue'])
        net_profit = get_fin(self.financials, ['Net Income', 'Net Income Common Stockholders'])
        
        # Calculate Operating Profit & OPM manually
        ebit = get_fin(self.financials, ['EBIT', 'Operating Income'])
        opm = (ebit / sales * 100) if sales > 0 else 0
        
        eps = self.info.get('trailingEps', 0)
        
        # 3. Shareholding (Approximation)
        promoters = self.info.get('heldPercentInsiders', 0) * 100
        fiis = self.info.get('heldPercentInstitutions', 0) * 100
        public = 100 - (promoters + fiis)

        self.fundamental_data = {
            "Market Cap": f"₹{market_cap:,.0f} Cr",
            "Current Price": f"₹{current_price:.2f}",
            "High / Low": high_low,
            "Stock P/E": f"{pe:.2f}",
            "Book Value": f"₹{book_value:.2f}",
            "ROE": f"{roe:.2f}%",
            "OPM %": f"{opm:.2f}%",
            "EPS": f"₹{eps:.2f}",
            "Promoters": f"{promoters:.2f}%",
            "FIIs/DIIs": f"{fiis:.2f}%",
            "Public": f"{public:.2f}%"
        }

    # ==========================================
    # 2. SENTIMENT ANALYSIS ENGINE
    # ==========================================
    def analyze_sentiment(self):
        print("   -> Reading News & Calculating Sentiment...")
        if not self.news:
            self.sentiment_score = 0
            return

        polarity_sum = 0
        count = 0
        
        print("\n   [📰] Recent Headlines:")
        for article in self.news[:3]: # Analyze top 3 news
            title = article.get('title', '')
            if title:
                analysis = TextBlob(title)
                score = analysis.sentiment.polarity
                polarity_sum += score
                count += 1
                sentiment_label = "🟢" if score > 0 else "🔴" if score < 0 else "⚪"
                print(f"      {sentiment_label} {title[:60]}...")

        if count > 0:
            self.sentiment_score = (polarity_sum / count) * 100 # Scale to -100 to 100
        
    # ==========================================
    # 3. ML PRICE PREDICTION MODEL
    # ==========================================
    def run_ml_prediction(self):
        print("   -> Training AI Model on Historical Data...")
        
        # Prepare Data
        df = self.hist_data[['Close']].copy()
        df['Prediction'] = df[['Close']].shift(-30) # Trying to predict 30 days out logic
        
        # Feature Engineering (Moving Averages as features)
        df['MA_50'] = df['Close'].rolling(window=50).mean()
        df['MA_200'] = df['Close'].rolling(window=200).mean()
        df.dropna(inplace=True)
        
        X = np.array(df[['Close', 'MA_50', 'MA_200']])
        y = np.array(df['Prediction'])
        
        # Train/Test Split
        x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        
        # Linear Regression (Fast & Effective for trends)
        lr = LinearRegression()
        lr.fit(x_train, y_train)
        
        # Predict for "Next Month" based on current data
        current_data = np.array([[
            self.hist_data['Close'].iloc[-1],
            self.hist_data['Close'].rolling(50).mean().iloc[-1],
            self.hist_data['Close'].rolling(200).mean().iloc[-1]
        ]])
        
        self.ml_prediction = lr.predict(current_data)[0]
        self.model_accuracy = lr.score(x_test, y_test) * 100

    # ==========================================
    # 4. GRAPH ANALYZER
    # ==========================================
    def show_graph(self):
        print("   -> Generating Charts...")
        plt.figure(figsize=(12, 6))
        
        # Plot Price
        plt.plot(self.hist_data.index, self.hist_data['Close'], label='Close Price', alpha=0.5)
        
        # Plot Moving Averages
        plt.plot(self.hist_data.index, self.hist_data['Close'].rolling(50).mean(), label='50 DMA (Short Term)', color='orange')
        plt.plot(self.hist_data.index, self.hist_data['Close'].rolling(200).mean(), label='200 DMA (Long Term)', color='black')
        
        plt.title(f"{self.symbol} - Technical Analysis")
        plt.xlabel("Date")
        plt.ylabel("Price (INR)")
        plt.legend()
        plt.grid()
        plt.show()

    # ==========================================
    # 5. FINAL DASHBOARD GENERATION
    # ==========================================
    def generate_full_report(self):
        if not self.load_data(): return
        
        self.analyze_fundamentals()
        self.analyze_sentiment()
        self.run_ml_prediction()
        
        print(f"\n{'='*70}")
        print(f"🚀 ULTRA STOCK ADVISOR REPORT: {self.clean_ticker}")
        print(f"{'='*70}")
        
        # Section 1: Screener.in Style Data
        print(f"\n📊 FUNDAMENTAL OVERVIEW (Screener Style):")
        print(f"{'-'*30}")
        for key, value in self.fundamental_data.items():
            print(f"{key:<20} : {value}")
            
        # Section 2: Sentiment
        print(f"\n🧠 SENTIMENT ANALYSIS:")
        print(f"{'-'*30}")
        sent_verdict = "Positive 😃" if self.sentiment_score > 5 else "Negative 😡" if self.sentiment_score < -5 else "Neutral 😐"
        print(f"Market Sentiment    : {sent_verdict} (Score: {self.sentiment_score:.2f})")
        
        # Section 3: AI Prediction
        print(f"\n🤖 AI PRICE PREDICTION MODEL:")
        print(f"{'-'*30}")
        current = float(self.fundamental_data['Current Price'].replace('₹',''))
        upside = ((self.ml_prediction - current) / current) * 100
        
        print(f"Model Confidence    : {self.model_accuracy:.1f}%")
        print(f"Predicted Price (30d): ₹{self.ml_prediction:.2f}")
        print(f"Potential Upside    : {upside:.2f}%")
        
        if upside > 5 and self.sentiment_score > 0:
            print("\n🌟 FINAL VERDICT: STRONG BUY")
        elif upside < -5:
            print("\n⚠️ FINAL VERDICT: SELL / AVOID")
        else:
            print("\n✋ FINAL VERDICT: HOLD / WATCH")
            
        print(f"{'='*70}")
        
        # Trigger Graph
        self.show_graph()

# --- RUNNER ---
if __name__ == "__main__":
    ticker = input("Enter Company Name (e.g. BHEL, RELIANCE, ZOMATO): ")
    engine = SuperStockEngine(ticker)
    engine.generate_full_report()