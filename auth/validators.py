"""
Input validation schemas with enhanced security
"""
from pydantic import BaseModel, Field, validator
from typing import Optional, List
from datetime import datetime, date
import re

# Supports US tickers (AAPL) and Indian NSE/BSE tickers (RELIANCE.NS, M&M.NS, BAJAJ-AUTO.NS, 3MINDIA.NS)
TICKER_PATTERN = r'^(?=.*[A-Z])[A-Z0-9][A-Z0-9&-]{0,19}(\.[A-Z]{1,2})?$'

class TickerValidator(BaseModel):
    """Validator for stock ticker symbols"""
    ticker: str = Field(..., description="Stock ticker symbol")
    
    @validator('ticker')
    def validate_ticker_format(cls, v):
        """
        Validate ticker format: 1-20 uppercase alphanumeric/&- chars with at least
        one letter, optional .XX exchange suffix (e.g., AAPL, RELIANCE.NS, TCS.BO)
        """
        v = v.strip().upper()
        if not re.match(TICKER_PATTERN, v):
            raise ValueError(
                'Invalid ticker format. Must be 1-20 uppercase alphanumeric characters '
                '(& and - allowed, at least one letter), optionally followed by .XX '
                '(e.g., AAPL, RELIANCE.NS)'
            )
        return v

class DateRangeValidator(BaseModel):
    """Validator for date ranges"""
    start_date: date = Field(..., description="Start date")
    end_date: date = Field(..., description="End date")
    
    @validator('end_date')
    def validate_date_range(cls, v, values):
        """Ensure end_date is after start_date"""
        if 'start_date' in values and v <= values['start_date']:
            raise ValueError('end_date must be after start_date')
        return v
    
    @validator('start_date')
    def validate_start_date(cls, v):
        """Ensure start_date is not in the future"""
        if v > datetime.now().date():
            raise ValueError('start_date cannot be in the future')
        return v

class FileUploadValidator(BaseModel):
    """Validator for file uploads"""
    filename: str
    content_type: str
    size: int
    
    @validator('size')
    def validate_file_size(cls, v):
        """Max file size: 5MB"""
        MAX_SIZE = 5 * 1024 * 1024  # 5MB in bytes
        if v > MAX_SIZE:
            raise ValueError(f'File size exceeds maximum allowed size of 5MB')
        return v
    
    @validator('content_type')
    def validate_file_type(cls, v):
        """Only allow .xlsx, .xls, .csv, .pdf files (or generic octet-stream paired with valid extension)"""
        allowed_types = [
            'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',  # .xlsx
            'application/vnd.ms-excel',  # .xls
            'text/csv',  # .csv
            'application/csv',  # .csv variant
            'application/pdf',  # .pdf
            'application/octet-stream',  # browser/CLI generic binary; extension still strictly checked
        ]
        if (v or '').split(';')[0].strip().lower() not in allowed_types:
            raise ValueError(
                'Invalid file type. Only .xlsx, .xls, .csv, and .pdf files are allowed'
            )
        return v
    
    @validator('filename')
    def validate_filename(cls, v):
        """Validate filename extension"""
        allowed_extensions = ['.xlsx', '.xls', '.csv', '.pdf']
        if not any(v.lower().endswith(ext) for ext in allowed_extensions):
            raise ValueError(
                'Invalid file extension. Only .xlsx, .csv, and .pdf files are allowed'
            )
        return v

class StockAnalysisRequest(BaseModel):
    """Enhanced stock analysis request with validation"""
    ticker: str = Field(..., description="Stock ticker symbol")
    buy_price: Optional[float] = Field(0.0, ge=0.0, description="Purchase price")
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    
    @validator('ticker')
    def validate_ticker(cls, v):
        """Validate ticker format"""
        v = v.strip().upper()
        if not re.match(TICKER_PATTERN, v):
            raise ValueError('Invalid ticker format')
        return v
    
    @validator('end_date')
    def validate_dates(cls, v, values):
        """Validate date range if both dates provided"""
        if v and 'start_date' in values and values['start_date']:
            if v <= values['start_date']:
                raise ValueError('end_date must be after start_date')
        return v

class PortfolioOptimizationRequestValidated(BaseModel):
    """Enhanced portfolio optimization request with validation"""
    tickers: List[str] = Field(
        ..., 
        min_length=2, 
        max_length=10, 
        description="List of 2-10 stock symbols"
    )
    capital: float = Field(..., gt=0, le=1000000000, description="Total investment capital")
    risk_tolerance: str = Field(
        ..., 
        pattern="^(low|medium|high)$", 
        description="Risk tolerance level"
    )
    
    @validator('tickers')
    def validate_tickers(cls, v):
        """Validate each ticker in the list"""
        validated_tickers = []
        for ticker in v:
            ticker = ticker.strip().upper()
            if not re.match(TICKER_PATTERN, ticker):
                raise ValueError(f'Invalid ticker format: {ticker}')
            validated_tickers.append(ticker)
        
        # Check for duplicates
        if len(validated_tickers) != len(set(validated_tickers)):
            raise ValueError('Duplicate tickers are not allowed')
        
        return validated_tickers

class BacktestRequestValidated(BaseModel):
    """Enhanced backtest request with validation"""
    ticker: str = Field(..., description="Stock ticker symbol")
    strategy_type: str = Field(
        ..., 
        pattern="^(moving_average|rsi|macd|bollinger)$",
        description="Strategy type"
    )
    start_date: date = Field(..., description="Backtest start date")
    end_date: date = Field(..., description="Backtest end date")
    initial_capital: float = Field(
        default=100000.0, 
        gt=0, 
        le=10000000,
        description="Initial capital"
    )
    
    @validator('ticker')
    def validate_ticker(cls, v):
        """Validate ticker format"""
        v = v.strip().upper()
        if not re.match(TICKER_PATTERN, v):
            raise ValueError('Invalid ticker format')
        return v
    
    @validator('end_date')
    def validate_dates(cls, v, values):
        """Validate date range"""
        if 'start_date' in values:
            if v <= values['start_date']:
                raise ValueError('end_date must be after start_date')
            # Ensure minimum 30 days for backtesting
            days_diff = (v - values['start_date']).days
            if days_diff < 30:
                raise ValueError('Backtest period must be at least 30 days')
        return v
