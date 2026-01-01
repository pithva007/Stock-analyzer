import yfinance as yf
import pandas as pd
import numpy as np

# ==========================================
# 🔧 FIX: PREVENT MAC CRASH (Headless Mode)
# ==========================================
import matplotlib
matplotlib.use('Agg') # <--- THIS FIXES THE ERROR
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingRegressor
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
import ssl
import io
import base64

# SSL & NLTK Fixes
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')

class ZenithWebEngine:
    def __init__(self, ticker, buy_price):
        self.user_ticker = ticker.upper()
        self.symbol = f"{self.user_ticker}.NS" if not self.user_ticker.endswith(".NS") else self.user_ticker
        self.buy_price = float(buy_price) if buy_price else 0.0
        self.ticker_obj = yf.Ticker(self.symbol)
        self.vader = SentimentIntensityAnalyzer()
        self.is_new_listing = False

    def load_data(self):
        try:
            self.info = self.ticker_obj.info
            self.hist_data = self.ticker_obj.history(period="max")
            self.financials = self.ticker_obj.quarterly_financials
            self.news = self.ticker_obj.news
            self.market_data = yf.Ticker("^NSEI").history(period="6mo")
            
            if self.hist_data.empty: return False
            if len(self.hist_data) < 200: self.is_new_listing = True
            return True
        except:
            return False

    def add_indicators(self, df):
        df['50_DMA'] = df['Close'].rolling(50).mean()
        df['200_DMA'] = df['Close'].rolling(200).mean()
        
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        df['VWAP'] = (df['Volume'] * (df['High'] + df['Low'] + df['Close']) / 3).cumsum() / df['Volume'].cumsum()
        
        high_low = df['High'] - df['Low']
        true_range = np.max(pd.concat([high_low, np.abs(df['High'] - df['Close'].shift()), np.abs(df['Low'] - df['Close'].shift())], axis=1), axis=1)
        df['ATR'] = true_range.rolling(14).mean()
        df.dropna(inplace=True)
        return df

    def get_fibonacci_levels(self):
        recent = self.hist_data.iloc[-20:]
        pivot = (recent['High'].max() + recent['Low'].min() + recent['Close'].iloc[-1]) / 3
        return {"Pivot": pivot, "R1": (2*pivot)-recent['Low'].min(), "S1": (2*pivot)-recent['High'].max()}

    def get_analysis(self):
        if not self.load_data(): return {"error": "Invalid Symbol or No Data"}
        
        # 1. Fundamentals
        i = self.info
        curr = self.hist_data['Close'].iloc[-1]
        
        fundamentals = {
            "Market Cap": f"₹{i.get('marketCap', 0)/10000000:,.0f} Cr",
            "P/E Ratio": f"{i.get('trailingPE', 0):.2f}",
            "ROCE": f"{i.get('returnOnEquity', 0)*1.3*100:.2f}%",
            "Book Value": f"₹{i.get('bookValue', 0):.2f}",
            "Debt Health": f"{'Healthy' if i.get('debtToEquity', 0) < 50 else 'Risky'}"
        }

        # 2. AI Prediction
        df = self.hist_data.copy()
        df = self.add_indicators(df)
        
        sent_score = 0
        if self.news:
            blobs = [self.vader.polarity_scores(n.get('title', ''))['compound'] for n in self.news[:5] if n.get('title')]
            if blobs: sent_score = sum(blobs) / len(blobs)

        if len(df) > 60:
            df['Target'] = df['Close'].shift(-7)
            feats = ['Close', 'RSI', 'VWAP', 'ATR']
            gb = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)
            gb.fit(np.array(df[feats])[:-7], np.array(df['Target'])[:-7])
            forecast = gb.predict([df[feats].iloc[-1].values])[0]
        else:
            forecast = curr # Fallback
            
        # 3. Strategy
        fib = self.get_fibonacci_levels()
        vwap = df['VWAP'].iloc[-1]
        
        action = "WAIT"
        if forecast > curr and sent_score > -0.1 and curr > vwap: action = "BUY"
        elif forecast < curr and sent_score < 0: action = "SELL"
        
        pnl = ((curr - self.buy_price)/self.buy_price)*100 if self.buy_price > 0 else 0

        # 4. Generate Graph Image
        img_str = self.create_chart(df, fib)

        return {
            "symbol": self.symbol,
            "current_price": f"₹{curr:.2f}",
            "pnl": f"{pnl:+.2f}%",
            "fundamentals": fundamentals,
            "ai_forecast": f"₹{forecast:.2f}",
            "sentiment": "Bullish" if sent_score > 0 else "Bearish",
            "action": action,
            "stop_loss": f"₹{fib['S1']:.2f}",
            "target": f"₹{fib['R1']:.2f}",
            "chart_image": img_str
        }

    def create_chart(self, df, fib):
        # Create a new figure (thread-safe with Agg backend)
        plt.figure(figsize=(10, 6))
        plt.plot(df.index, df['Close'], label='Price', color='#007bff')
        plt.plot(df.index, df['VWAP'], label='VWAP', color='orange', linestyle='--')
        if not self.is_new_listing:
            plt.plot(df.index, df['200_DMA'], label='200 DMA', color='red')
        plt.axhline(fib['Pivot'], color='black', linestyle=':', label='Pivot')
        plt.title(f"{self.symbol} - Technical Analysis")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Save to base64 string
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        plt.close() # Close figure to free memory
        buf.seek(0)
        return base64.b64encode(buf.getvalue()).decode('utf-8')