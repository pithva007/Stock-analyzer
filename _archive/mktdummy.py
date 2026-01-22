import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') # Server-safe backend
import matplotlib.pyplot as plt

# --- ML MODELS ---
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
import ssl
import io
import base64

# --- SETUP ---
try: _create_unverified_https_context = ssl._create_unverified_context
except AttributeError: pass
else: ssl._create_default_https_context = _create_unverified_https_context

try: nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError: nltk.download('vader_lexicon')

# --- PEER DATABASE ---
SECTOR_PEERS = {
    "RELIANCE.NS": ["TCS.NS", "HDFCBANK.NS"], 
    "TATASTEEL.NS": ["JSWSTEEL.NS", "SAIL.NS", "JINDALSTEL.NS"],
    "INFY.NS": ["TCS.NS", "WIPRO.NS", "HCLTECH.NS"],
    "HDFCBANK.NS": ["ICICIBANK.NS", "SBIN.NS", "KOTAKBANK.NS"],
    "TATAMOTORS.NS": ["MARUTI.NS", "M&M.NS", "ASHOKLEY.NS"],
    "ZOMATO.NS": ["NAUKRI.NS", "PAYTM.NS"],
    "ADANIENT.NS": ["ADANIGREEN.NS", "ADANIPORTS.NS"],
    "IRFC.NS": ["RVNL.NS", "RITES.NS"],
}

class ZenithWebEngine:
    def __init__(self, ticker, buy_price):
        self.user_ticker = str(ticker).upper().strip()
        if not self.user_ticker.endswith(".NS") and not self.user_ticker.endswith(".BO"):
             self.symbol = f"{self.user_ticker}.NS"
        else:
             self.symbol = self.user_ticker
        try: self.buy_price = float(buy_price)
        except: self.buy_price = 0.0
        self.ticker_obj = yf.Ticker(self.symbol)
        self.vader = SentimentIntensityAnalyzer()

    def add_technical_indicators(self, df):
        # Rolling Averages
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
        
        # Bollinger Bands
        df['BB_Upper'] = df['Close'].rolling(20).mean() + (df['Close'].rolling(20).std() * 2)
        df['BB_Lower'] = df['Close'].rolling(20).mean() - (df['Close'].rolling(20).std() * 2)
        
        # MACD
        exp12 = df['Close'].ewm(span=12, adjust=False).mean()
        exp26 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp12 - exp26
        df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
        
        return df.dropna()
    
    def get_peer_comparison(self):
        # FIX: Use .copy() to prevent infinite list growth bug
        peers = SECTOR_PEERS.get(self.symbol, []).copy()
        comparison_data = []
        
        # Add self to comparison
        if self.symbol not in peers:
            peers.insert(0, self.symbol)
        
        for p in peers[:3]: # Limit to 3 to prevent timeouts
            try:
                t = yf.Ticker(p)
                i = t.info
                
                # Safe formatting for Peers
                pe = i.get('trailingPE', 0)
                pe_str = f"{pe:.2f}" if isinstance(pe, (int, float)) else "N/A"
                
                pb = i.get('bookValue', 0)
                pb_str = f"{pb:.2f}" if isinstance(pb, (int, float)) else "N/A"
                
                mcap = i.get('marketCap', 0)
                mcap_str = f"₹{mcap/10000000:,.0f}Cr" if isinstance(mcap, (int, float)) else "N/A"

                comparison_data.append({
                    "Ticker": p.replace(".NS",""),
                    "P/E": pe_str,
                    "P/B": pb_str,
                    "M.Cap": mcap_str
                })
            except: continue
            
        return comparison_data

    def get_analysis(self):
        try:
            # 1. FETCH DATA
            hist = self.ticker_obj.history(period="2y")
            if hist.empty: return {"error": f"Stock '{self.symbol}' not found."}
            
            info = self.ticker_obj.info
            fin = self.ticker_obj.quarterly_financials
            curr = hist['Close'].iloc[-1]
            
            # 2. GET PEERS (Safe Call)
            peers_table = self.get_peer_comparison()

            # 3. PREPARE AI DATA
            df = self.add_technical_indicators(hist.copy())
            
            # 4. ENSEMBLE AI (GBR + RF)
            forecast = curr
            accuracy_score = 0
            model_confidence = "Low"
            
            if len(df) > 100:
                try:
                    df['Target'] = df['Close'].shift(-5)
                    features = ['Close', 'RSI', 'MACD', 'VWAP', 'BB_Upper', 'BB_Lower']
                    
                    valid_data = df.dropna()
                    X = valid_data[features].iloc[:-5].values
                    y = valid_data['Target'].iloc[:-5].values
                    
                    # Manual Split
                    split = int(len(X) * 0.8)
                    X_train, X_test = X[:split], X[split:]
                    y_train, y_test = y[:split], y[split:]
                    
                    # Train Models
                    gbr = GradientBoostingRegressor(n_estimators=100, max_depth=3)
                    gbr.fit(X_train, y_train)
                    
                    rf = RandomForestRegressor(n_estimators=100, max_depth=5)
                    rf.fit(X_train, y_train)
                    
                    # Test Accuracy
                    pred_gbr = gbr.predict(X_test)
                    pred_rf = rf.predict(X_test)
                    
                    # Avoid division by zero
                    with np.errstate(divide='ignore', invalid='ignore'):
                        mape_gbr = np.mean(np.abs((y_test - pred_gbr) / y_test)) * 100
                        mape_rf = np.mean(np.abs((y_test - pred_rf) / y_test)) * 100
                    
                    avg_mape = (mape_gbr + mape_rf) / 2
                    accuracy_score = max(0, 100 - avg_mape)
                    
                    if accuracy_score > 95: model_confidence = "Very High 🔥"
                    elif accuracy_score > 90: model_confidence = "High ✅"
                    elif accuracy_score > 80: model_confidence = "Moderate ⚠️"
                    else: model_confidence = "Low (Volatile)"
                    
                    # Forecast
                    latest_feats = [valid_data[features].iloc[-1].values]
                    f1 = gbr.predict(latest_feats)[0]
                    f2 = rf.predict(latest_feats)[0]
                    forecast = (f1 + f2) / 2
                    
                except Exception as e: 
                    print(f"AI Model Error: {e}")

            # 5. SENTIMENT
            sent_score = 0
            try:
                news = self.ticker_obj.news
                if news:
                    scores = [self.vader.polarity_scores(n['title'])['compound'] for n in news[:5]]
                    sent_score = sum(scores)/len(scores)
            except: pass

            # 6. SIGNAL LOGIC
            vwap = df['VWAP'].iloc[-1]
            macd = df['MACD'].iloc[-1]
            sig_line = df['Signal_Line'].iloc[-1]
            
            final_advice = "HOLD / WATCH ✋"
            advice_color = "wait"
            reason = "Signals are mixed. AI and Technicals do not agree."

            if forecast > curr and curr > vwap and macd > sig_line and sent_score > -0.05:
                final_advice = "BUY OPPORTUNITY 🚀"
                advice_color = "buy"
                reason = f"Strong Buy: AI sees upside (₹{forecast:.2f}) + Price > VWAP + Bullish Momentum."
            elif forecast < curr and curr < vwap:
                final_advice = "SELL / EXIT 🔴"
                advice_color = "sell"
                reason = f"Bearish: AI predicts drop (₹{forecast:.2f}) + Price below VWAP."

            # 7. FORMAT DATA
            def safe(val, fmt="{:,.2f}", mult=1):
                try: 
                    if val is None: return "N/A"
                    return fmt.format(float(val) * mult)
                except: return "N/A"

            fundamentals = {
                "Market Cap": f"₹{info.get('marketCap', 0)/10000000:,.0f} Cr",
                "Current Price": f"₹{curr:.2f}",
                "High / Low": f"₹{info.get('fiftyTwoWeekHigh',0)} / ₹{info.get('fiftyTwoWeekLow',0)}",
                "Stock P/E": safe(info.get('trailingPE')),
                "Book Value": safe(info.get('bookValue'), "₹{:.2f}"),
                "Dividend Yield": safe(info.get('dividendYield'), "{:.2f}%", 100),
                "ROCE": safe(info.get('returnOnEquity'), "{:.2f}%", 130),
                "ROE": safe(info.get('returnOnEquity'), "{:.2f}%", 100),
                "Face Value": "₹10"
            }
            
            d_e = info.get('debtToEquity', 0)
            debt_profile = {
                "Total Debt": safe(info.get('totalDebt')/10000000, "₹{:.0f} Cr"),
                "Debt/Eq Ratio": f"{d_e/100:.2f}",
                "Verdict": "Risky ⚠️" if d_e > 100 else "Safe ✅"
            }

            prom = info.get('heldPercentInsiders', 0) * 100
            inst = info.get('heldPercentInstitutions', 0) * 100
            shareholding = {
                "Promoters": f"{prom:.2f}%",
                "FIIs/DIIs": f"{inst:.2f}%",
                "Public": f"{100-(prom+inst):.2f}%"
            }

            # Quarterly
            try:
                latest = fin.iloc[:, 0]
                sales = latest.get('Total Revenue', 0)
                net_profit = latest.get('Net Income', 0)
                op_exp = latest.get('Operating Expense', 0)
                opm = ((sales - op_exp)/sales)*100 if sales > 0 else 0
                quarterly = {
                    "Sales": f"₹{sales/10000000:,.0f} Cr",
                    "Expenses": f"₹{op_exp/10000000:,.0f} Cr",
                    "Op. Profit": f"₹{(sales-op_exp)/10000000:,.0f} Cr",
                    "OPM %": f"{opm:.2f}%",
                    "Net Profit": f"₹{net_profit/10000000:,.0f} Cr",
                    "EPS": f"₹{latest.get('Basic EPS', 0):.2f}"
                }
            except: quarterly = {"Sales": "N/A", "Net Profit": "N/A"}

            pnl_str = "0.00%"
            pnl_color = "black"
            if self.buy_price > 0:
                pnl = ((curr - self.buy_price) / self.buy_price) * 100
                pnl_str = f"{pnl:+.2f}%"
                pnl_color = "green" if pnl > 0 else "red"

            img_str = self.create_chart(df)

            return {
                "symbol": self.symbol,
                "current_price": f"₹{curr:.2f}",
                "buy_price": f"₹{self.buy_price}",
                "pnl": pnl_str,
                "pnl_color": pnl_color,
                "fundamentals": fundamentals,
                "debt_profile": debt_profile,
                "shareholding": shareholding,
                "quarterly": quarterly,
                "peers": peers_table,
                "ai_verdict": {
                    "Forecast (5d)": f"₹{forecast:.2f}",
                    "Model Conf.": model_confidence,
                    "Accuracy Score": f"{accuracy_score:.1f}%",
                    "Sentiment": "Positive" if sent_score > 0 else "Negative"
                },
                "final_advice": final_advice,
                "advice_color": advice_color,
                "advice_reason": reason,
                "chart_image": img_str
            }

        except Exception as e:
            # Print error to terminal so we can see it
            print(f"CRITICAL ERROR in mktdummy: {e}")
            return {"error": f"Analysis Error: {str(e)}"}

    def create_chart(self, df):
        try:
            plt.figure(figsize=(10, 5), dpi=300)
            plt.plot(df.index, df['Close'], label='Price', color='#2563eb', linewidth=2)
            plt.plot(df.index, df['VWAP'], label='VWAP', color='#f59e0b', linestyle='--', linewidth=1.5)
            plt.fill_between(df.index, df['BB_Upper'], df['BB_Lower'], color='gray', alpha=0.1, label='Volatility Band')
            plt.title(f"{self.symbol} - Trend", fontsize=12, fontweight='bold')
            plt.legend(loc='upper left', fontsize=8)
            plt.grid(True, alpha=0.2, linestyle='--')
            
            buf = io.BytesIO()
            plt.savefig(buf, format='png', bbox_inches='tight')
            plt.close()
            buf.seek(0)
            return base64.b64encode(buf.getvalue()).decode('utf-8')
        except: return ""

if __name__ == "__main__":
    print(ZenithWebEngine("RELIANCE", 2400).get_analysis())