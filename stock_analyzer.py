import yfinance as yf
import pandas as pd
import requests
from bs4 import BeautifulSoup

class ProStockAnalyzer:
    def __init__(self, ticker):
        self.ticker = ticker.upper()
        self.data = {}
        self.score = 0
        self.max_score = 0
        self.verdict = []
        
        # Headers to mimic a real browser (prevents blocking)
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }

    def fetch_technicals(self):
        """Fetches Price, Market Cap, and Moving Averages using yfinance"""
        try:
            # Handle Indian tickers for yfinance
            yf_ticker = f"{self.ticker}.NS"
            stock = yf.Ticker(yf_ticker)
            hist = stock.history(period="1y")
            
            if hist.empty:
                print("❌ Technical data not found. Check ticker.")
                return False

            self.data['price'] = hist['Close'].iloc[-1]
            self.data['50dma'] = hist['Close'].rolling(50).mean().iloc[-1]
            self.data['200dma'] = hist['Close'].rolling(200).mean().iloc[-1]
            self.data['market_cap'] = stock.info.get('marketCap', 0) / 10000000 # In Crores
            self.data['pe'] = stock.info.get('trailingPE', 0)
            return True
        except Exception as e:
            print(f"Error fetching technicals: {e}")
            return False

    def fetch_fundamentals(self):
        """Scrapes Screener.in for deep data (Quarterly, BS, Shareholding)"""
        url = f"https://www.screener.in/company/{self.ticker}/consolidated/"
        try:
            response = requests.get(url, headers=self.headers)
            if response.status_code != 200:
                # Try standalone if consolidated fails
                url = f"https://www.screener.in/company/{self.ticker}/"
                response = requests.get(url, headers=self.headers)
            
            soup = BeautifulSoup(response.text, 'html.parser')

            # --- Parsing Tables ---
            # Helper function to parse table data into a dictionary
            def parse_table(section_id):
                section = soup.find('section', {'id': section_id})
                if not section: return {}
                
                table_data = {}
                rows = section.find_all('tr')
                for row in rows:
                    cols = row.find_all(['td', 'th'])
                    if not cols: continue
                    name = cols[0].text.strip()
                    # Get the last valid column (Most recent data)
                    values = [c.text.strip().replace(',', '') for c in cols[1:]]
                    if values:
                        try:
                            # Try to convert to float, else keep string
                            latest_val = float(values[-1]) if values[-1] not in ['-', ''] else 0
                            table_data[name] = latest_val
                        except:
                            table_data[name] = values[-1]
                return table_data

            self.data['quarterly'] = parse_table('quarters')
            self.data['pnl'] = parse_table('profit-loss')
            self.data['balance_sheet'] = parse_table('balance-sheet')
            self.data['cash_flow'] = parse_table('cash-flow')
            self.data['ratios'] = parse_table('ratios')
            self.data['shareholding'] = parse_table('shareholding')
            
            return True
        except Exception as e:
            print(f"Error fetching fundamentals: {e}")
            return False

    def analyze(self):
        print(f"\n{'='*50}")
        print(f"💎 PRO AI ANALYSIS: {self.ticker}")
        print(f"{'='*50}\n")

        # --- 1. Valuation & Size ---
        mc = self.data.get('market_cap', 0)
        cat = "Small Cap" if mc < 5000 else "Mid Cap" if mc < 20000 else "Large Cap"
        print(f"📊 Market Cap: ₹{mc:,.0f} Cr ({cat})")
        
        pe = self.data.get('pe', 0)
        print(f"💰 Stock P/E: {pe:.2f}")
        if pe < 30: 
            self.score += 1
            print("   ✅ P/E is reasonable")
        elif pe > 80:
            self.score -= 1
            print("   ⚠️ P/E is very high (Overvalued?)")
        
        # --- 2. Technical Trends ---
        price = self.data.get('price', 0)
        dma200 = self.data.get('200dma', 0)
        print(f"\n📈 Trend Analysis:")
        print(f"   Price: {price:.2f} | 200 DMA: {dma200:.2f}")
        if price > dma200:
            self.score += 2
            print("   ✅ Bullish (Above 200 DMA)")
        else:
            self.score -= 2
            print("   ❌ Bearish (Below 200 DMA)")

        # --- 3. Quarterly Health (OPM) ---
        q_opm = self.data['quarterly'].get('OPM %', 0)
        print(f"\n📋 Quarterly Health:")
        print(f"   Latest OPM: {q_opm}%")
        if q_opm > 15:
            self.score += 1
            print("   ✅ Healthy Margins (>15%)")
        
        # --- 4. Balance Sheet (Debt) ---
        borr = self.data['balance_sheet'].get('Borrowings', 0)
        equity = self.data['balance_sheet'].get('Equity Share Capital', 1) # Avoid div/0
        reserves = self.data['balance_sheet'].get('Reserves', 0)
        
        # Calculate Debt-to-Equity approx
        total_equity = equity + reserves
        de_ratio = borr / total_equity if total_equity > 0 else 0
        
        print(f"\n⚖️ Balance Sheet:")
        print(f"   Debt: ₹{borr} Cr | Equity: ₹{total_equity} Cr")
        print(f"   Debt-to-Equity: {de_ratio:.2f}")
        
        if de_ratio < 1:
            self.score += 2
            print("   ✅ Low Debt (< 1.0)")
        elif de_ratio > 2:
            self.score -= 2
            print("   ❌ High Debt (> 2.0) - RISK")

        # --- 5. Efficiency (CCC & ROCE) ---
        roce = self.data['ratios'].get('ROCE %', 0)
        print(f"\n⚙️ Efficiency:")
        print(f"   ROCE: {roce}%")
        if roce > 20:
            self.score += 1
            print("   ✅ Excellent ROCE (>20%)")
            
        d_days = self.data['ratios'].get('Debtor Days', 0)
        print(f"   Debtor Days: {d_days}")

        # --- 6. Shareholding Pattern (The "Smart Money") ---
        # Note: Keys depend on Screener's exact text, usually "Promoters", "FIIs"
        promoter = self.data['shareholding'].get('Promoters', 0)
        fii = self.data['shareholding'].get('FIIs', 0)
        dii = self.data['shareholding'].get('DIIs', 0)
        
        print(f"\n🤝 Shareholding:")
        print(f"   Promoters: {promoter}% | FIIs: {fii}% | DIIs: {dii}%")
        
        if promoter > 45:
            self.score += 1
            print("   ✅ High Promoter Confidence (>45%)")
        if fii + dii > 20:
            self.score += 1
            print("   ✅ Strong Institutional Holding (>20%)")

        # --- FINAL PREDICTION ---
        print(f"\n{'='*50}")
        print(f"🎯 FINAL PREDICTION")
        print(f"{'='*50}")
        print(f"Total Score: {self.score}")
        
        if self.score >= 6:
            print(">> VERDICT: STRONG BUY 🚀 (Fundamentally Sound + Technicially Good)")
        elif self.score >= 3:
            print(">> VERDICT: HOLD / NEUTRAL ⚠️ (Mixed Signals)")
        else:
            print(">> VERDICT: SELL / AVOID 🔻 (Weak Fundamentals or Trend)")

# --- RUN THE ENGINE ---
if __name__ == "__main__":
    stock = input("Enter Stock Symbol (e.g., TATASTEEL, VEDL, SUZLON): ")
    bot = ProStockAnalyzer(stock)
    
    print("Fetching Technicals...")
    tech_ok = bot.fetch_technicals()
    
    print("Fetching Fundamentals (Scraping Screener.in)...")
    fund_ok = bot.fetch_fundamentals()
    
    if tech_ok and fund_ok:
        bot.analyze()
    else:
        print("Could not fetch complete data. Check your internet or ticker spelling.")