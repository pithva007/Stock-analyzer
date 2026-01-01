from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from database import get_db, engine
from models import Base, Portfolio, Fundamental, User
import math

# Force DB Creation
Base.metadata.create_all(bind=engine)

try:
    from market_loader import update_all_stocks
except ImportError:
    update_all_stocks = None

try:
    from processor import process_file
except ImportError:
    process_file = None

app = FastAPI(title="Stock Analyzer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def safe_float(value):
    if value is None: return 0.0
    try:
        val = float(value)
        if math.isnan(val) or math.isinf(val): return 0.0
        return val
    except: return 0.0

@app.get("/")
def home():
    return {"message": "System is Online 🟢"}

@app.post("/upload")
async def upload_file(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not process_file: raise HTTPException(status_code=501, detail="Processor missing.")
    content = await file.read()
    result_message = await process_file(content, file.filename, db)
    return {"message": result_message}

@app.post("/reset")
def reset_portfolio(db: Session = Depends(get_db)):
    db.query(Portfolio).delete()
    db.commit()
    return {"message": "Portfolio cleared successfully!"}

@app.post("/update-prices")
def trigger_price_update():
    if not update_all_stocks: raise HTTPException(status_code=501, detail="Market Loader missing.")
    try:
        update_all_stocks()
        return {"message": "Market data updated successfully!"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/portfolio")
def get_my_portfolio(db: Session = Depends(get_db)):
    # Fetch User & Portfolio Data
    user = db.query(User).first()
    portfolio_items = db.query(Portfolio).all()
    
    holdings_data = []
    total_invested = 0.0
    total_current_value = 0.0
    total_day_pnl = 0.0

    for item in portfolio_items:
        fund = db.query(Fundamental).filter(Fundamental.stock_symbol == item.stock_symbol).first()
        live_price = safe_float(fund.current_price) if fund else 0.0
        prev_close = safe_float(fund.previous_close) if fund else 0.0
        
        qty = safe_float(item.quantity)
        avg_price = safe_float(item.avg_price)

        invested = qty * avg_price
        current_val = qty * live_price
        
        pl = current_val - invested if invested > 0 else 0.0
        pl_pct = (pl / invested * 100) if invested > 0 else 0.0

        day_change = (live_price - prev_close) if prev_close > 0 else 0.0
        day_pnl = day_change * qty
        day_pnl_pct = (day_change / prev_close * 100) if prev_close > 0 else 0.0

        total_invested += invested
        total_current_value += current_val
        total_day_pnl += day_pnl

        holdings_data.append({
            "stock_symbol": item.stock_symbol,
            "quantity": qty,
            "avg_price": avg_price,
            "current_value": round(current_val, 2),
            "profit_loss": round(pl, 2),
            "profit_loss_pct": round(pl_pct, 2),
            "day_pnl": round(day_pnl, 2),
            "day_pnl_pct": round(day_pnl_pct, 2),
            "live_price": live_price
        })

    return {
        "user_name": user.name if user else "Guest", # 🟢 Sent to UI
        "file_name": user.source_file if user else "No File", # 🟢 Sent to UI
        "total_invested": round(total_invested, 2),
        "current_value": round(total_current_value, 2),
        "total_profit": round(total_current_value - total_invested, 2),
        "total_day_pnl": round(total_day_pnl, 2),
        "holdings": holdings_data
    }