from pydantic import BaseModel
from typing import List, Optional

# 1. Schema for Stock Fundamentals (The "Screener" data)
class StockBase(BaseModel):
    symbol: str
    company_name: str
    sector: Optional[str] = None

class FundamentalOut(BaseModel):
    current_price: float
    pe_ratio: Optional[float]
    roe: Optional[float]
    market_cap: Optional[float]
    
    class Config:
        from_attributes = True  # Allows reading from SQL models

# 2. Schema for Portfolio Items (What you own)
class PortfolioItem(BaseModel):
    stock_symbol: str
    quantity: float
    avg_price: float
    current_value: float  # We will calculate this on the fly!
    profit_loss: float    # We will calculate this too!
    profit_loss_pct: float

    class Config:
        from_attributes = True

# 3. Schema for the Full Portfolio Response
class PortfolioResponse(BaseModel):
    total_invested: float
    current_value: float
    total_profit: float
    holdings: List[PortfolioItem]
    