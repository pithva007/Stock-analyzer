import pandas as pd
import pdfplumber
from sqlalchemy.orm import Session
from models import Portfolio, Stock, User
import re
import io

# --- CONFIGURATION ---
DEFAULT_EMAIL = "user@example.com"

# --- INTELLIGENCE LAYER ---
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
        "BUY PRICE", "BUY RATE", "COST PRICE", "AVG COST", "AT P", "AVG. RATE", 
        "INVESTED VALUE", "AVG TRADING PRICE", "AVG. BUY PRICE", "BUY RATE"
    ]
}

# 🟢 FULL SYMBOL MAPPING
SYMBOL_MAP = {
    "WAAREEENERGIESLIMITED": "WAAREEENER.NS",
    "WAAREEENERGIES": "WAAREEENER.NS",
    "ENVIROINFRAENGINEERSLIMITED": "EIEL.NS",
    "ENVIROINFRA": "EIEL.NS",
    "GALAPRECISIONENG": "GALAPREC.NS",
    "EMCUREPHARMACEUTICALSL": "EMCURE.NS",
    "EMCUREPHARM": "EMCURE.NS",
    "MTAR TECHNOLOGIE": "MTARTECH.NS",
    "NETWRK.18 MEDIA": "NETWORK18.NS",
    "IRB INFRA.DEVL.": "IRB.NS",
    "RELIANCE INDUSTR": "RELIANCE.NS",
    "BAJAJHFL": "BAJAJHFL.NS",
    "LICI": "LICI.NS",
    "TATA TECHNOLOGIES": "TATATECH.NS",
    "HDFC LIFE": "HDFCLIFE.NS",
    "JIO FINANCIAL SERV": "JIOFIN.NS"
}

def get_main_user(db: Session, filename="Unknown File"):
    user = db.query(User).filter(User.email == DEFAULT_EMAIL).first()
    if not user:
        user = User(name="Guest User", email=DEFAULT_EMAIL)
        db.add(user)
    
    user.source_file = filename
    db.commit()
    db.refresh(user)
    return user

def clean_company_name(name):
    if pd.isna(name) or str(name).lower() == 'nan': return "NAN"
    
    raw_name_upper = str(name).strip().upper()
    
    # 1. Map Check
    for excel_name, yahoo_ticker in SYMBOL_MAP.items():
        if excel_name in raw_name_upper: 
            return yahoo_ticker

    # 2. Standard Cleaning
    name = re.sub(r'\s(INDUSTR|LTD|INDIA|DEV|TECHNOLOGIE|MEDIA|EQ|LIMITED).*', '', raw_name_upper)
    name = name.replace(" ", "").replace("..", ".")
    
    # 3. Add Extension
    if not name.endswith(".NS") and not name.endswith(".BO") and len(name) < 15:
        name += ".NS"
    return name

def extract_user_name(df, user, db):
    try:
        for idx, row in df.head(20).iterrows():
            row_str = " ".join([str(x).upper() for x in row.values if pd.notna(x)])
            if "NAME" in row_str and len(row_str) < 100:
                parts = re.split(r'NAME[:,\s]*', row_str)
                if len(parts) > 1:
                    extracted_name = parts[1].strip()
                    extracted_name = re.sub(r'[^A-Z\s]', '', extracted_name).strip()
                    if len(extracted_name) > 3:
                        user.name = extracted_name.title()
                        db.commit()
                        print(f"👤 Detected User Name: {user.name}")
                        return
    except: pass

def find_header_and_map(df):
    best_idx = -1
    best_map = {}
    max_matches = 0

    for idx, row in df.head(60).iterrows():
        row_values = [str(val).strip().upper() for val in row.values if val is not None]
        current_map = {}
        matches = 0

        for db_col, possible_names in COLUMN_DEFINITIONS.items():
            for col_idx, cell_value in enumerate(row_values):
                if any(p == cell_value or p in cell_value for p in possible_names):
                    if db_col not in current_map: 
                        current_map[db_col] = col_idx
                        matches += 1
                    break
        
        if "symbol" in current_map and "quantity" in current_map:
            if matches > max_matches:
                max_matches = matches
                best_idx = idx
                best_map = current_map

    return best_idx, best_map

# --- ENTRY POINT (Synchronous) ---
def process_file_sync(file_content: bytes, filename: str, db: Session):
    user = get_main_user(db, filename)
    
    # Wipe old data
    db.query(Portfolio).filter(Portfolio.user_id == user.id).delete()
    db.commit()

    df = None
    try:
        if filename.lower().endswith('.pdf'):
            all_data = []
            with pdfplumber.open(io.BytesIO(file_content)) as pdf:
                for page in pdf.pages:
                    table = page.extract_table({"vertical_strategy": "text", "horizontal_strategy": "text"})
                    if table: all_data.extend(table)
            if all_data: df = pd.DataFrame(all_data)
        else:
            try: df = pd.read_excel(io.BytesIO(file_content), header=None)
            except: df = pd.read_csv(io.BytesIO(file_content), header=None)
            
    except Exception as e: return f"Error reading file: {str(e)}"

    if df is None or df.empty: return "Could not extract data."

    extract_user_name(df, user, db)
    header_idx, col_map = find_header_and_map(df)
    
    if header_idx == -1: return "Could not find headers (Symbol/Qty)."

    count = 0
    data_rows = df.iloc[header_idx + 1:]

    for idx, row in data_rows.iterrows():
        try:
            if max(col_map.values()) >= len(row): continue
            
            def get_val(key):
                if key not in col_map: return 0
                val = row[col_map[key]] if filename.lower().endswith('.pdf') else row.iloc[col_map[key]]
                return val

            raw_symbol = get_val("symbol")
            if pd.isna(raw_symbol): continue
            
            raw_symbol_str = str(raw_symbol).upper().strip()
            
            # KILL SWITCH
            if any(x in raw_symbol_str for x in ["RKSV", "BROKING", "ZERODHA", "TOTAL", "PAGE", "EQUITY"]): continue

            raw_qty = get_val("quantity")
            raw_price = get_val("price")

            if raw_symbol_str == "": continue
            
            symbol_str = clean_company_name(raw_symbol_str)
            
            # --- CRITICAL FILTER ---
            # Block invalid tickers like '604843.73.NS'
            if len(symbol_str) > 20 or len(symbol_str) < 3: continue
            # If it starts with a number, skip it (Avoids '604843.73.NS')
            if symbol_str[0].isdigit(): continue 

            def clean_num(n):
                try: return float(str(n).replace(",", "").strip())
                except: return 0.0

            qty = clean_num(raw_qty)
            price = clean_num(raw_price)

            if qty <= 0: continue

            stock = db.query(Stock).filter(Stock.symbol == symbol_str).first()
            if not stock:
                new_stock = Stock(symbol=symbol_str, company_name=raw_symbol_str, sector="Unknown")
                db.add(new_stock)
                db.commit()

            new_portfolio = Portfolio(
                user_id=user.id, stock_symbol=symbol_str, quantity=qty, avg_price=price
            )
            db.add(new_portfolio)
            count += 1
        except Exception:
            continue

    db.commit()
    return count # Returns integer count, not string