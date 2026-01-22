import yfinance as yf
import pandas as pd
import numpy as np
import datetime

class UltimateStockAI:
    def __init__(self, ticker):
        # Automatically handle Indian extension
        self.symbol = ticker.upper() if ".NS" in ticker.upper() else f"{ticker.upper()}.NS"
        self.ticker = yf.Ticker(self.symbol)
        
        # Scoring & Verdict
        self.score = 0
        self.total_checks = 0
        self.report = []
        
        # Data Cache
        self.info = {}
        self.hist_data = None
        self.balance_sheet = None
        self.financials = None
        self.cashflow = None

    def load_data(self):
        """Fetches all raw data layers safely."""
        print(f"\n[🔄] Connecting to Data Servers for {self.symbol}...")
        
        try:
            self.info = self.ticker.info
            self.hist_data = self.ticker.history(period="2y")
            
            # Fundamentals (DataFrames)
            self.balance_sheet = self.ticker.balance_sheet
            self.financials = self.ticker.financials
            self.cashflow = self.ticker.cashflow
            
            if self.hist_data.empty:
                raise ValueError("No price data found. Check symbol.")
            
            print("[✅] Data Download Complete.")
            return True
        except Exception as e:
            print(f"[❌] Critical Error Loading Data: {e}")
            return False

    def check(self, condition, message_pass, message_fail, points=1):
        """Helper to apply rules and score."""
        self.total_checks += 1
        if condition:
            self.score += points
            self.report.append(f"✅ {message_pass}")
        else:
            self.report.append(f"❌ {message_fail}")

    # ==========================
    # 1. VALUATION & SIZE
    # ==========================
    def analyze_valuation(self):
        print("\n🔎 ANALYZING VALUATION & EFFICIENCY...")
        mcap = self.info.get('marketCap', 0) / 10000000 # To Crores
        pe = self.info.get('trailingPE', 0)
        sector_pe = self.info.get('industryPE', 25) # Approx if missing
        pb = self.info.get('priceToBook', 0)
        
        # Market Cap Category
        if mcap > 20000: cat = "Large Cap"
        elif mcap > 5000: cat = "Mid Cap"
        else: cat = "Small Cap"
        
        self.report.append(f"ℹ️  Size: {cat} (₹{mcap:,.0f} Cr)")

        # P/E Logic
        if pe > 0:
            self.check(pe < 30, 
                       f"P/E is {pe:.2f} (Attractive/Fair)", 
                       f"P/E is {pe:.2f} (Expensive > 30)")
            # Compare to Industry
            if pe > sector_pe * 1.5:
                self.report.append(f"⚠️ Stock P/E significantly higher than Industry ({sector_pe})")
        
        # P/B Logic
        self.check(pb < 5, f"P/B Ratio is {pb:.2f} (Reasonable)", f"P/B Ratio is {pb:.2f} (Premium Valuation)")

    # ==========================
    # 2. TECHNICAL TRENDS
    # ==========================
    def analyze_technicals(self):
        print("🔎 ANALYZING TECHNICAL TRENDS...")
        current_price = self.hist_data['Close'].iloc[-1]
        dma_50 = self.hist_data['Close'].rolling(50).mean().iloc[-1]
        dma_200 = self.hist_data['Close'].rolling(200).mean().iloc[-1]
        
        self.report.append(f"ℹ️  Price: ₹{current_price:.2f} | 200 DMA: ₹{dma_200:.2f}")
        
        # Trend Logic
        self.check(current_price > dma_200, 
                   "Bullish: Price > 200 DMA", 
                   "Bearish: Price < 200 DMA (Avoid)", points=2)
        
        self.check(dma_50 > dma_200, 
                   "Golden Cross Active (50 > 200 DMA)", 
                   "No Golden Cross")

    # ==========================
    # 3. FINANCIAL HEALTH (Balance Sheet)
    # ==========================
    def analyze_solvency(self):
        print("🔎 ANALYZING BALANCE SHEET (SOLVENCY)...")
        try:
            # yfinance keys are specific
            total_debt = self.balance_sheet.loc['Total Debt'].iloc[0] if 'Total Debt' in self.balance_sheet.index else 0
            stockholder_equity = self.balance_sheet.loc['Stockholders Equity'].iloc[0] if 'Stockholders Equity' in self.balance_sheet.index else 1
            
            de_ratio = total_debt / stockholder_equity
            
            self.report.append(f"ℹ️  Debt: ₹{total_debt/10000000:,.0f} Cr | D/E Ratio: {de_ratio:.2f}")
            
            # Debt Rule
            self.check(de_ratio < 1.0, 
                       "Debt-to-Equity is Safe (< 1)", 
                       "High Debt Levels (> 1)", points=2)
            
        except Exception as e:
            self.report.append(f"⚠️ Could not fully analyze Debt (Data missing)")

    # ==========================
    # 4. PROFIT & GROWTH (P&L)
    # ==========================
    def analyze_growth(self):
        print("🔎 ANALYZING PROFIT & LOSS (GROWTH)...")
        try:
            # Sales Growth (Current Year vs Previous Year)
            revenue = self.financials.loc['Total Revenue']
            if len(revenue) >= 2:
                curr_rev = revenue.iloc[0]
                prev_rev = revenue.iloc[1]
                growth = ((curr_rev - prev_rev) / prev_rev) * 100
                
                self.check(growth > 10, 
                           f"Sales Growth is Strong (+{growth:.2f}%)", 
                           f"Sales Growth is Weak (+{growth:.2f}%)")
            
            # Profit Margins
            net_income = self.financials.loc['Net Income'].iloc[0]
            margin = (net_income / curr_rev) * 100
            
            self.check(margin > 12, 
                       f"Net Profit Margin is Healthy ({margin:.1f}%)", 
                       f"Low Profit Margins ({margin:.1f}%)")
            
        except Exception:
            self.report.append("⚠️ Could not extract granular Growth metrics")

    # ==========================
    # 5. CASH FLOW & EFFICIENCY
    # ==========================
    def analyze_efficiency(self):
        print("🔎 ANALYZING CASH FLOW & ROCE...")
        try:
            # Operating Cash Flow
            oc_flow = self.cashflow.loc['Operating Cash Flow'].iloc[0] if 'Operating Cash Flow' in self.cashflow.index else 0
            net_income = self.financials.loc['Net Income'].iloc[0] if 'Net Income' in self.financials.index else 0
            
            # Cash vs Profit Reality Check
            self.check(oc_flow > 0, 
                       "Operating Cash Flow is Positive", 
                       "Negative Operating Cash Flow (Red Flag)", points=2)
            
            # Fake Profit Check
            if net_income > 0 and oc_flow < (net_income * 0.5):
                 self.report.append("❌ WARNING: Profits exist on paper, but Cash Flow is low (Collection issues?)")

            # ROCE (Approx: EBIT / (Total Assets - Current Liab)) -> Simplified to ROE for yfinance
            roe = self.info.get('returnOnEquity', 0) * 100
            self.check(roe > 15, 
                       f"ROE is Excellent ({roe:.2f}%)", 
                       f"ROE is Poor ({roe:.2f}%)")
            
        except Exception:
            pass

    # ==========================
    # 6. SHAREHOLDING (Proxy)
    # ==========================
    def analyze_shareholding(self):
        print("🔎 ANALYZING SHAREHOLDING...")
        # yfinance gives "Held by Insiders" (Promoters) and "Held by Institutions" (FII/DII)
        promoters = self.info.get('heldPercentInsiders', 0) * 100
        institutions = self.info.get('heldPercentInstitutions', 0) * 100
        
        self.report.append(f"ℹ️  Promoters: {promoters:.2f}% | Institutions: {institutions:.2f}%")
        
        self.check(promoters > 40, 
                   "Promoter Holding is Strong (>40%)", 
                   "Promoter Holding is Low (<40%)")
        
        self.check(institutions > 10, 
                   "Good Institutional Presence", 
                   "Low Institutional Interest")

    # ==========================
    # MASTER GENERATOR
    # ==========================
    def generate_full_report(self):
        if not self.load_data():
            return

        print(f"\n{'='*60}")
        print(f"🚀 AI STOCK HEALTH REPORT: {self.symbol}")
        print(f"{'='*60}")

        self.analyze_valuation()
        self.analyze_technicals()
        self.analyze_growth()
        self.analyze_solvency()
        self.analyze_efficiency()
        self.analyze_shareholding()

        print(f"\n{'='*60}")
        print(f"🏆 FINAL VERDICT")
        print(f"{'='*60}")
        
        for line in self.report:
            print(line)
            
        # Final Score Logic
        print(f"\nTotal Health Score: {self.score} / {self.total_checks + 2} (approx)")
        
        if self.score >= 7:
            print("\n🌟 RECOMMENDATION: STRONG BUY / ACCUMULATE")
            print("   (Fundamentals are solid, Trend is likely positive, Safe Debt)")
        elif self.score >= 4:
            print("\n✋ RECOMMENDATION: HOLD / WATCH")
            print("   (Some parameters are good, but others (like Debt or Trend) are risky)")
        else:
            print("\n🔻 RECOMMENDATION: SELL / AVOID")
            print("   (Weak Fundamentals, Downward Trend, or High Valuation)")

# --- RUN IT ---
if __name__ == "__main__":
    stock = input("Enter Stock Name (e.g. TATASTEEL, ZOMATO, SBIN): ")
    ai_bot = UltimateStockAI(stock)
    ai_bot.generate_full_report()