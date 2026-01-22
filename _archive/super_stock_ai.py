import yfinance as yf
import pandas as pd
import numpy as np

class SuperStockAdvisor:
    def __init__(self, ticker, buy_price):
        # 1. Setup & Config
        self.symbol = ticker.upper() if ".NS" in ticker.upper() else f"{ticker.upper()}.NS"
        self.buy_price = float(buy_price)
        self.ticker_obj = yf.Ticker(self.symbol)
        
        # 2. Data Storage
        self.info = {}
        self.hist_data = None
        self.financials = None
        self.balance_sheet = None
        self.cashflow = None
        
        # 3. Scoring System
        self.fund_score = 0
        self.fund_verdicts = []
        self.tech_verdicts = []
        self.final_action = ""

    def load_data(self):
        """Fetches all necessary data from Yahoo Finance"""
        print(f"\n[⏳] Connecting to global servers for {self.symbol}...")
        try:
            self.info = self.ticker_obj.info
            self.hist_data = self.ticker_obj.history(period="2y")
            self.financials = self.ticker_obj.financials
            self.balance_sheet = self.ticker_obj.balance_sheet
            self.cashflow = self.ticker_obj.cashflow
            
            if self.hist_data.empty:
                raise ValueError("No price data found. Check ticker symbol.")
            print("[✅] Data Download Complete.")
            return True
        except Exception as e:
            print(f"[❌] Error: {e}")
            return False

    # ==========================================
    # REPLACE THE OLD 'analyze_fundamentals' WITH THIS
    # ==========================================
    def analyze_fundamentals(self):
        print("\n🔎 RUNNING DEEP FUNDAMENTAL DIAGNOSTICS...")
        
        # 1. Valuation & Size
        pe = self.info.get('trailingPE', 0)
        if pe > 0 and pe < 30: 
            self.fund_score += 1
            self.fund_verdicts.append(f"✅ Attractive Valuation (P/E: {pe:.2f})")
        elif pe > 60:
            self.fund_verdicts.append(f"⚠️ Expensive Valuation (P/E: {pe:.2f})")

        # 2. P&L Deep Dive (Sales, Expenses, Profit)
        try:
            # Fetch latest annual data
            rev = self.financials.loc['Total Revenue'].iloc[0]
            # Try to fetch expenses (Yahoo finance keys vary, using logic if key missing)
            if 'Total Expenses' in self.financials.index:
                exp = self.financials.loc['Total Expenses'].iloc[0]
            else:
                exp = rev - self.financials.loc['Net Income'].iloc[0] # Approx
            
            net_profit = self.financials.loc['Net Income'].iloc[0]
            opm = (net_profit / rev) * 100
            
            print(f"   [Data] Sales: ₹{rev/10000000:,.0f}Cr | Exp: ₹{exp/10000000:,.0f}Cr | Profit: ₹{net_profit/10000000:,.0f}Cr")
            
            if opm > 12:
                self.fund_score += 1
                self.fund_verdicts.append(f"✅ Healthy Margins ({opm:.1f}%)")
            elif opm < 5:
                self.fund_verdicts.append(f"⚠️ Thin Profit Margins ({opm:.1f}%)")
                
        except Exception as e:
            print(f"   [⚠️] Could not parse detailed P&L: {e}")

        # 3. Debt Analysis
        try:
            total_debt = self.balance_sheet.loc['Total Debt'].iloc[0] if 'Total Debt' in self.balance_sheet.index else 0
            equity = self.balance_sheet.loc['Stockholders Equity'].iloc[0] if 'Stockholders Equity' in self.balance_sheet.index else 1
            de_ratio = total_debt / equity
            
            if de_ratio < 1.0:
                self.fund_score += 1
                self.fund_verdicts.append(f"✅ Low Debt (D/E: {de_ratio:.2f})")
            elif de_ratio > 2.0:
                self.fund_score -= 2
                self.fund_verdicts.append(f"❌ High Debt Alert (D/E: {de_ratio:.2f})")
        except:
            pass

        # 4. Shareholding (Promoters & Institutions)
        try:
            # Yahoo Finance keys for shareholding
            promoters = self.info.get('heldPercentInsiders', 0) * 100
            institutions = self.info.get('heldPercentInstitutions', 0) * 100
            
            print(f"   [Data] Promoters: {promoters:.2f}% | FII/DII: {institutions:.2f}%")

            if promoters > 40:
                self.fund_score += 1
                self.fund_verdicts.append(f"✅ Strong Promoter Holding ({promoters:.1f}%)")
            elif promoters < 10:
                self.fund_score -= 1 # Penalty
                self.fund_verdicts.append(f"⚠️ Low Promoter Confidence ({promoters:.1f}%)")
                
            if institutions > 15:
                self.fund_score += 1
                self.fund_verdicts.append(f"✅ Strong Institutional Interest ({institutions:.1f}%)")
        except:
            pass

        # 5. Cash Flow
        try:
            ocf = self.cashflow.loc['Operating Cash Flow'].iloc[0] if 'Operating Cash Flow' in self.cashflow.index else 0
            if ocf > 0:
                self.fund_score += 1
                self.fund_verdicts.append("✅ Positive Operating Cash Flow")
            else:
                self.fund_score -= 2
                self.fund_verdicts.append("❌ Negative Cash Flow (Red Flag)")
        except:
            pass

    # ==========================================
    # PART 2: TECHNICAL & TRADE ANALYSIS (The "Timing")
    # ==========================================
    def analyze_technicals(self):
        print("🔎 RUNNING TECHNICAL & TRADE ANALYSIS...")
        
        # Calculations
        current_price = self.hist_data['Close'].iloc[-1]
        dma_50 = self.hist_data['Close'].rolling(50).mean().iloc[-1]
        dma_200 = self.hist_data['Close'].rolling(200).mean().iloc[-1]
        
        # RSI Calculation
        delta = self.hist_data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        rsi = (100 - (100 / (1 + rs))).iloc[-1]

        # P&L Calculation
        pnl = ((current_price - self.buy_price) / self.buy_price) * 100
        
        # --- LOGIC ENGINE ---
        
        # 1. Trend Status
        trend = "BEARISH" if current_price < dma_200 else "BULLISH"
        
        # 2. Master Decision Matrix
        if pnl < -5: # User is in LOSS
            if trend == "BEARISH":
                self.final_action = "🛑 STOP LOSS / EXIT"
                self.tech_verdicts.append("Critical: You are losing money AND the trend is broken (Below 200 DMA).")
            elif trend == "BULLISH" and rsi < 35:
                if self.fund_score >= 3:
                    self.final_action = "🛒 BUY THE DIP (Average Down)"
                    self.tech_verdicts.append("Opportunity: Stock is fundamentally good + Oversold. Good time to lower avg price.")
                else:
                    self.final_action = "✋ HOLD (Wait)"
                    self.tech_verdicts.append("Warning: Stock is cheap, but Fundamentals are weak. Do not add more.")
            else:
                self.final_action = "✋ HOLD"
                self.tech_verdicts.append("You are in a small loss, but the Long Term Trend is still UP.")
                
        else: # User is in PROFIT
            if current_price < dma_50:
                self.final_action = "💰 BOOK PARTIAL PROFIT"
                self.tech_verdicts.append("Stock is weakening in the short term (Below 50 DMA). Secure your gains.")
            elif rsi > 75:
                 self.final_action = "⚠️ TIGHTEN STOP LOSS"
                 self.tech_verdicts.append(f"Stock is Overbought (RSI {rsi:.0f}). A correction is likely.")
            else:
                self.final_action = "🚀 RIDE THE TREND (HOLD)"
                self.tech_verdicts.append("Strong Momentum. Let your profits run.")

        # Store data for report
        self.metrics = {
            "Price": current_price,
            "RSI": rsi,
            "50DMA": dma_50,
            "200DMA": dma_200,
            "PnL": pnl
        }

    # ==========================================
    # PART 3: THE FINAL REPORT
    # ==========================================
    def generate_report(self):
        if not self.load_data(): return
        
        self.analyze_fundamentals()
        self.analyze_technicals()
        
        print(f"\n{'='*60}")
        print(f"🤖 SUPER STOCK ADVISOR: {self.symbol}")
        print(f"{'='*60}")
        
        print(f"\n📊 YOUR POSITION:")
        print(f"   Buy Price:    ₹{self.buy_price:.2f}")
        print(f"   Current Price: ₹{self.metrics['Price']:.2f}")
        print(f"   P&L:           {self.metrics['PnL']:.2f}%")
        
        print(f"\n🏥 FUNDAMENTAL HEALTH (Score: {self.fund_score}/5):")
        for v in self.fund_verdicts:
            print(f"   {v}")
            
        print(f"\n📈 TECHNICAL HEALTH (RSI: {self.metrics['RSI']:.0f}):")
        print(f"   200 DMA: ₹{self.metrics['200DMA']:.2f} (Long Term Trend Line)")
        for v in self.tech_verdicts:
            print(f"   {v}")
            
        print(f"\n{'='*60}")
        print(f"🎯 FINAL AI PREDICTION: {self.final_action}")
        print(f"{'='*60}")

# --- RUNNER ---
if __name__ == "__main__":
    s_name = input("Enter Stock Symbol (e.g. TATAPOWER, INFY): ")
    b_price = input("Enter Your Average Buy Price: ")
    
    app = SuperStockAdvisor(s_name, b_price)
    app.generate_report()