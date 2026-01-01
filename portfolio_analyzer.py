import pandas as pd
import yfinance as yf
import time

# Import your existing AI Logic (Assuming it's in a file named super_stock_ai.py)
# If you don't have it as a separate file yet, I have included the core logic below.

class PortfolioAI:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.results = []

    def load_portfolio(self):
        print(f"📂 Loading Portfolio from: {self.csv_path}")
        try:
            # 1. Read CSV
            df = pd.read_csv(self.csv_path)
            
            # 2. Clean Column Names (Remove spaces like "Qty." -> "Qty")
            df.columns = df.columns.str.strip()
            
            # 3. Map YOUR headers to Standard Headers
            # Mapping: "Instrument" -> Symbol, "Avg. cost" -> BuyPrice
            if 'Instrument' in df.columns:
                df.rename(columns={'Instrument': 'Symbol'}, inplace=True)
            if 'Avg. cost' in df.columns:
                df.rename(columns={'Avg. cost': 'BuyPrice'}, inplace=True)
            
            # Verify required columns exist
            if 'Symbol' not in df.columns or 'BuyPrice' not in df.columns:
                print(f"❌ Error: Columns missing. Found: {df.columns}")
                print("   Expected: 'Instrument' and 'Avg. cost'")
                return None
                
            return df
        except Exception as e:
            print(f"❌ File Error: {e}")
            return None

    def analyze_stock(self, symbol, buy_price):
        """Runs the AI analysis for a SINGLE stock"""
        # Format Symbol for NSE (e.g., "TATASTEEL" -> "TATASTEEL.NS")
        ticker = symbol.upper()
        if ".NS" not in ticker and ".BO" not in ticker:
            ticker = f"{ticker}.NS"
            
        try:
            stock = yf.Ticker(ticker)
            
            # Fast Fetch (Current Price & History)
            hist = stock.history(period="1y")
            if hist.empty:
                return {"Symbol": symbol, "Action": "⚠️ Data Error", "Reason": "Invalid Ticker"}
                
            curr_price = hist['Close'].iloc[-1]
            dma_200 = hist['Close'].rolling(200).mean().iloc[-1]
            dma_50 = hist['Close'].rolling(50).mean().iloc[-1]
            
            # RSI Calculation
            delta = hist['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            rs = gain / loss
            rsi = (100 - (100 / (1 + rs))).iloc[-1]
            
            # P&L Calc
            pnl_pct = ((curr_price - buy_price) / buy_price) * 100
            
            # --- AI LOGIC (Mini Version) ---
            action = "HOLD"
            reason = "Trend is stable"
            
            if pnl_pct < -5: # In Loss
                if curr_price < dma_200:
                    action = "🛑 SELL / EXIT"
                    reason = "Downtrend (Below 200 DMA)"
                elif rsi < 30:
                    action = "🛒 BUY DIP"
                    reason = "Oversold + Long term support"
            else: # In Profit
                if curr_price < dma_50:
                    action = "💰 BOOK PROFIT"
                    reason = "Weakness (Below 50 DMA)"
                elif rsi > 75:
                    action = "⚠️ CAUTION"
                    reason = "Overbought (High RSI)"
                else:
                    action = "🚀 RIDE TREND"
                    reason = "Strong Momentum"

            return {
                "Symbol": symbol,
                "Buy Price": round(buy_price, 2),
                "CMP": round(curr_price, 2),
                "P&L %": round(pnl_pct, 1),
                "AI Action": action,
                "Reason": reason
            }
            
        except Exception as e:
            return {"Symbol": symbol, "Action": "Error", "Reason": str(e)}

    def run_analysis(self):
        df = self.load_portfolio()
        if df is None: return

        print(f"\n🚀 Analyzing {len(df)} stocks... (This may take time)")
        print(f"{'='*80}")
        print(f"{'STOCK':<15} {'BUY':<10} {'CMP':<10} {'P&L%':<10} {'ACTION':<15} {'REASON'}")
        print(f"{'='*80}")

        for index, row in df.iterrows():
            # Handle cases where 'Avg. cost' might be a string with commas
            try:
                price = float(str(row['BuyPrice']).replace(',', ''))
            except:
                price = 0.0
                
            result = self.analyze_stock(row['Symbol'], price)
            
            # Pretty Print Row
            print(f"{result['Symbol']:<15} {result.get('Buy Price',0):<10} {result.get('CMP',0):<10} {result.get('P&L %',0):<10} {result['AI Action']:<15} {result['Reason']}")
            
            # Avoid getting banned by Yahoo (sleep small amount)
            time.sleep(0.5)

        print(f"{'='*80}")
        print("✅ Analysis Complete.")

# --- RUN IT ---
if __name__ == "__main__":
    # REPLACE 'portfolio.csv' with your actual file name
    file_name = input("Enter your CSV file name (e.g., holdings.csv): ")
    app = PortfolioAI(file_name)
    app.run_analysis()