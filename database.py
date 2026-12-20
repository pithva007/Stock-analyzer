from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from dotenv import load_dotenv
import os

load_dotenv()

# Get DATABASE_URL from environment, fallback to SQLite for development
SQLALCHEMY_DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./portfolio.db")

# Create engine with appropriate configuration
if SQLALCHEMY_DATABASE_URL.startswith("sqlite"):
    engine = create_engine(
        SQLALCHEMY_DATABASE_URL, 
        connect_args={"check_same_thread": False}
    )
else:
    # PostgreSQL configuration
    engine = create_engine(
        SQLALCHEMY_DATABASE_URL,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def init_db():
    """Initialize database with all tables"""
    # Import all models to ensure they are registered with Base
    from models import (
        User,
        Stock,
        Portfolio,
        Fundamental,
        TradingSignal,
        RiskMetric,
        PortfolioOptimization,
        SentimentData,
        BacktestResult,
        UserPortfolioHolding,
    )
    from auth.models import AuthUser

    Base.metadata.create_all(bind=engine)
