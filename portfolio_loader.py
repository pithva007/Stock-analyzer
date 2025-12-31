import pdfplumber
import re
from sqlalchemy.orm import Session
from database import SessionLocal
from models import Portfolio, Stock, User

# --- CONFIGURATION ---
PDF_PATH = "my_portfolio.pdf"  # ⚠️ We will create this dummy file next

def get_or_create_test_user(db: Session):
    """
    Creates a dummy user so we can assign the portfolio to someone.
    """
    user = db.query(User).filter(User.email == "test@example.com").first()
    if not user:
        print("👤 Creating a Test User...")
        user = User(name="Test User", email="test@example.com")
        db.add(user)
        db.commit()
        db.refresh(user)
    return user

def parse_portfolio_pdf(pdf_path):
    """
    Reads a PDF and extracts stock holdings.
    """
    holdings = []
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            print(f"📄 Analyzing {pdf_path}...")
            
            for page in pdf.pages:
                tables = page.extract_tables()
                
                for table in tables:
                    for row in table:
                        # Clean row data
                        clean_row = [str(cell).strip() if cell else "" for cell in row]
                        
                        # 🔍 LOGIC: Look for valid stock rows
                        # We look for a row where column 1 is a number (Quantity)
                        # Adjust indices [0], [1], [2] based on your specific PDF format
                        if len(clean_row) < 3: 
                            continue
                            
                        try:
                            company = clean_row[0]   # Name
                            qty = clean_row[1]       # Quantity
                            avg_price = clean_row[2] # Price
                            
                            # Validation: Quantity must be a number
                            if qty.replace('.', '', 1).isdigit():
                                holdings.append({
                                    "symbol": company, 
                                    "qty": float(qty), 
                                    "price": float(avg_price)
                                })
                                print(f"   Found: {company} | Qty: {qty}")
                        except ValueError:
                            continue 
    except FileNotFoundError:
        print(f"❌ Error: File '{pdf_path}' not found.")
        return []

    return holdings

def save_to_db(holdings):
    """
    Saves the parsed list into PostgreSQL.
    """
    if not holdings:
        print("⚠️ No data to save.")
        return

    db = SessionLocal()
    user = get_or_create_test_user(db) # Get our test user
    
    print(f"\n💾 Saving {len(holdings)} stocks to database...")
    
    for item in holdings:
        stock_symbol = item['symbol']
        
        # 1. Check if stock exists in our Master List (Stocks table)
        # If not, we create a placeholder so the Foreign Key doesn't fail
        stock = db.query(Stock).filter(Stock.symbol == stock_symbol).first()
        if not stock:
            print(f"   ↳ Auto-adding unknown stock: {stock_symbol}")
            new_stock = Stock(symbol=stock_symbol, company_name=stock_symbol, sector="Unknown")
            db.add(new_stock)
            db.commit()

        # 2. Add to Portfolio
        new_entry = Portfolio(
            user_id=user.id,
            stock_symbol=stock_symbol,
            quantity=item['qty'],
            avg_price=item['price']
        )
        db.add(new_entry)
    
    db.commit()
    db.close()
    print("✅ Portfolio successfully saved to PostgreSQL!")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    data = parse_portfolio_pdf(PDF_PATH)
    if data:
        save_to_db(data)