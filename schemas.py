from pydantic import BaseModel, Field
from typing import List, Optional, Dict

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

# New schemas for analytics API endpoints

class PortfolioOptimizationRequest(BaseModel):
    """Request schema for portfolio optimization"""
    tickers: List[str] = Field(..., min_length=2, max_length=10, description="List of 2-10 stock symbols")
    capital: float = Field(..., gt=0, description="Total investment capital")
    risk_tolerance: str = Field(..., pattern="^(low|medium|high)$", description="Risk tolerance level")
    
class StockComparisonRequest(BaseModel):
    """Request schema for stock comparison"""
    tickers: List[str] = Field(..., min_length=2, max_length=4, description="List of 2-4 stock symbols to compare")
    
class GoalPlanningRequest(BaseModel):
    """Request schema for goal-based planning"""
    capital: float = Field(..., gt=0)
    horizon: str = Field(..., pattern="^(short_term|medium_term|long_term)$")
    risk_tolerance: str = Field(..., pattern="^(low|medium|high)$")
    goal_name: Optional[str] = None
    goal_amount: Optional[float] = None
    target_years: Optional[int] = None
    age: Optional[int] = Field(None, ge=18, le=100)

class BacktestRequest(BaseModel):
    """Request schema for strategy backtesting"""
    ticker: str
    strategy: str = Field(..., pattern="^(buy_hold|ma_crossover|rsi|custom)$")
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    commission_pct: Optional[float] = Field(0.001, ge=0, lt=0.1, description="Commission rate per side (e.g. 0.001 = 0.1%)")
    slippage_pct: Optional[float] = Field(0.0005, ge=0, lt=0.1, description="Slippage rate per side (e.g. 0.0005 = 0.05%)")
    params: Optional[Dict] = Field(default_factory=dict, description="Strategy-specific parameters")