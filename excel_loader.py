import pandas as pd
from sqlalchemy.orm import Session
from database import SessionLocal
from models import Portfolio, Stock, User
import os
import re

# --- ⚙️ CONFIGURATION ---
TARGET_FILE = "Stock2.xlsx" 

# --- 🧠 INTELLIGENCE LAYER: COLUMN ALIASES ---
COLUMN_DEFINITIONS = {
    "symbol": [
        "SYMBOL", "STOCK SYMBOL", "SCRIP", "SCRIP NAME", "INSTRUMENT", 
        "SECURITY", "STOCK", "COMPANY", "ISIN", "TYPE OF HOLDINGS",
        "COMPANY NAME", "BENEFICIARY OWNERSHIP", "DESCRIPTION"
    ],
    "quantity": [
        "QTY", "QUANTITY", "UNITS", "BALANCE", "HOLDING", 
        "AVAILABLE QTY", "NET QTY", "TOTAL QTY", "NO OF SCRIPS/FUNDS/BONDS",
        "TOTAL QUANTITY", "QTY.", "QUANTITY(NOS)"
    ],
    "price": [
        "AVG. PRICE", "AVG PRICE", "AVERAGE PRICE", "AVG. COST", "BUY AVG", 
        "BUY PRICE","BUY RATE", "COST PRICE", "AVG COST", "AT P", "AVG. RATE", "INVESTED VALUE",
        "AVG TRADING PRICE", "AVG. BUY PRICE", "BUY RATE"
    ]
}

# --- 📖 TRANSLATION DICTIONARY (Excel Name -> Yahoo Ticker) ---
SYMBOL_MAP = {
    "MTAR TECHNOLOGIE": "MTARTECH.NS",
    "NETWRK.18 MEDIA": "NETWORK18.NS",
    "IRB INFRA.DEVL.": "IRB.NS",
    "RELIANCE INDUSTR": "RELIANCE.NS",
    "BAJAJHFL": "BAJAJHFL.NS",
    "TATA TECHNOLOGIES": "TATATECH.NS",
    "HDFC LIFE": "HDFCLIFE.NS",
    "LICI": "LICI.NS"
}

def get_or_create_test_user(db: Session):
    # We use a single test user for this local dashboard
    user = db.query(User).filter(User.email == "excel_user@example.com").first()
    if not user:
        user = User(name="Excel User", email="excel_user@example.com")
        db.add(user)
        db.commit()
        db.refresh(user)
    return user

def find_header_row_and_map(df_raw):
    best_row_idx = -1
    best_map = {}
    max_matches = 0

    # Scan first 50 rows
    for idx, row in df_raw.head(50).iterrows():
        row_values = [str(val).strip().upper() for val in row.values]
        current_map = {}
        matches_found = 0

        for db_col, possible_names in COLUMN_DEFINITIONS.items():
            for col_idx, cell_value in enumerate(row_values):
                if cell_value in possible_names:
                    current_map[db_col] = col_idx
                    matches_found += 1
                    break 
        
        if "symbol" in current_map and "quantity" in current_map:
            if matches_found > max_matches:
                max_matches = matches_found
                best_row_idx = idx
                best_map = current_map

    return best_row_idx, best_map

def clean_company_name(name):
    raw_name_upper = str(name).strip().upper()

    # 1. Check Dictionary Match
    for excel_name, yahoo_ticker in SYMBOL_MAP.items():
        if excel_name in raw_name_upper:
            return yahoo_ticker

    # 2. Auto-Cleaning Fallback
    name = re.sub(r'\s(INDUSTR|LTD|INDIA|DEV|TECHNOLOGIE|MEDIA|EQ).*', '', raw_name_upper)
    name = name.replace(" ", "").replace("..", ".")
    
    if not name.endswith(".NS") and not name.endswith(".BO") and len(name) < 15:
        name += ".NS"
    
    return name

def load_portfolio_dynamic(file_path):
    if not os.path.exists(file_path):
        print(f"❌ Error: File '{file_path}' not found.")
        return

    print(f"📂 Scanning {file_path}...")
    try:
        df_raw = pd.read_excel(file_path, header=None)
    except Exception as e:
        print(f"❌ Could not open Excel file: {e}")
        return

    header_idx, col_map = find_header_row_and_map(df_raw)

    if header_idx == -1:
        print("❌ Could not identify a valid header row.")
        return

    print(f"   🔎 Found Header at Row {header_idx + 1}")
    print(f"   🗺️  Mapped Columns: {col_map}")

    db = SessionLocal()
    user = get_or_create_test_user(db)
    
    # 🟢 NEW: CLEAR OLD DATA BEFORE LOADING
    print(f"🧹 Clearing previous portfolio for user: {user.name}...")
    db.query(Portfolio).filter(Portfolio.user_id == user.id).delete()
    db.commit()
    print("   ✅ Old data wiped. Loading new file...")

    count = 0
    print("\n💾 Processing Rows...")

    data_rows = df_raw.iloc[header_idx + 1:]

    for idx, row in data_rows.iterrows():
        try:
            raw_symbol = row.iloc[col_map["symbol"]]
            raw_qty = row.iloc[col_map["quantity"]]
            raw_price = row.iloc[col_map["price"]] if "price" in col_map else 0.0
            
            if pd.isna(raw_symbol) or str(raw_symbol).strip() == "": continue
            
            # Use our intelligent cleaner
            symbol_str = clean_company_name(raw_symbol)
            
            # Skip junk rows
            if any(x in symbol_str for x in ["TOTAL", "EQUITY", "MUTUAL", "GRAND"]): 
                continue

            try:
                qty = float(raw_qty)
                price = float(raw_price)
            except:
                qty = 0
                price = 0

            if qty <= 0: continue

            # --- DATABASE LOGIC ---
            # Ensure Stock exists in Master Table
            stock = db.query(Stock).filter(Stock.symbol == symbol_str).first()
            if not stock:
                new_stock = Stock(symbol=symbol_str, company_name=str(raw_symbol), sector="Unknown")
                db.add(new_stock)
                db.commit()

            # Add to Portfolio (We already wiped old data, so just add new)
            new_portfolio = Portfolio(
                user_id=user.id,
                stock_symbol=symbol_str,
                quantity=qty,
                avg_price=price
            )
            db.add(new_portfolio)
            
            count += 1
            print(f"   ✅ Added: {symbol_str} (Qty: {qty})")

        except Exception as e:
            continue

    db.commit()
    db.close()
    print(f"✨ Success! Portfolio refreshed with {count} stocks.")

if __name__ == "__main__":
    load_portfolio_dynamic(TARGET_FILE)