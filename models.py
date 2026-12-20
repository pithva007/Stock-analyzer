from sqlalchemy import Column, Integer, String, Float, ForeignKey, DateTime, Text, UniqueConstraint
from sqlalchemy.orm import relationship
from database import Base
from datetime import datetime, timezone

def _utcnow():
    return datetime.now(timezone.utc)

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True, default="Guest User") 
    email = Column(String, unique=True, index=True)
    source_file = Column(String, default="No File") 
    portfolios = relationship("Portfolio", back_populates="owner")

class Stock(Base):
    __tablename__ = "stocks"
    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, unique=True, index=True)
    company_name = Column(String)
    sector = Column(String)

class Portfolio(Base):
    __tablename__ = "portfolio"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    stock_symbol = Column(String, index=True)
    quantity = Column(Float)
    avg_price = Column(Float)
    owner = relationship("User", back_populates="portfolios")

class Fundamental(Base):
    __tablename__ = "fundamentals"
    id = Column(Integer, primary_key=True, index=True)
    stock_symbol = Column(String, unique=True, index=True)
    current_price = Column(Float, default=0.0)
    previous_close = Column(Float, default=0.0)

# New models for analytics features

class TradingSignal(Base):
    """Store trading signals with confidence and explanations"""
    __tablename__ = "trading_signals"
    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, index=True)
    signal = Column(String)  # BUY, HOLD, SELL
    confidence = Column(Float)
    rsi = Column(Float)
    macd = Column(Float)
    forecast_price = Column(Float)
    explanation = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)

class RiskMetric(Base):
    """Store risk analysis metrics"""
    __tablename__ = "risk_metrics"
    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, index=True)
    volatility = Column(Float)
    risk_class = Column(String)  # Low, Medium, High
    max_drawdown = Column(Float)
    sharpe_ratio = Column(Float)
    stability_score = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)

class PortfolioOptimization(Base):
    """Store portfolio optimization results"""
    __tablename__ = "portfolio_optimizations"
    id = Column(Integer, primary_key=True, index=True)
    portfolio_id = Column(String, index=True)
    symbols = Column(Text)  # JSON string of stock symbols
    allocation_weights = Column(Text)  # JSON string of weights
    expected_return = Column(Float)
    portfolio_volatility = Column(Float)
    sharpe_ratio = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)

class SentimentData(Base):
    """Store sentiment analysis results"""
    __tablename__ = "sentiment_data"
    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String, index=True)
    sentiment_score = Column(Float)  # -1 to 1
    impact_probability = Column(Float)  # 0 to 100
    news_count = Column(Integer)
    sentiment_label = Column(String)  # Positive, Neutral, Negative
    created_at = Column(DateTime, default=datetime.utcnow)

class BacktestResult(Base):
    """Store backtesting results"""
    __tablename__ = "backtest_results"
    id = Column(Integer, primary_key=True, index=True)
    strategy_name = Column(String, index=True)
    symbol = Column(String, index=True)
    total_return = Column(Float)
    cagr = Column(Float)
    sharpe_ratio = Column(Float)
    max_drawdown = Column(Float)
    win_rate = Column(Float)
    total_trades = Column(Integer)
    performance_rating = Column(String)
    created_at = Column(DateTime, default=_utcnow)


class UserPortfolioHolding(Base):
    """Per-user saved portfolio holdings linked to auth_users."""
    __tablename__ = "user_portfolios"
    __table_args__ = (
        UniqueConstraint("auth_user_id", "stock_symbol", name="uq_user_portfolio_symbol"),
    )

    id = Column(Integer, primary_key=True, index=True)
    auth_user_id = Column(Integer, ForeignKey("auth_users.id", ondelete="CASCADE"), index=True, nullable=False)
    stock_symbol = Column(String, index=True, nullable=False)
    quantity = Column(Float, nullable=False)
    avg_price = Column(Float, nullable=False, default=0.0)
    updated_at = Column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)