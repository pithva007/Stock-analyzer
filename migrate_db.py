"""
Database Migration Script
Creates new tables for analytics features
"""

from database import engine, Base
from models import (
    User, Stock, Portfolio, Fundamental,
    TradingSignal, RiskMetric, PortfolioOptimization,
    SentimentData, BacktestResult
)
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def migrate_database():
    """Create all new tables"""
    try:
        logger.info("Starting database migration...")
        
        # Create all tables (will only create new ones, won't affect existing)
        Base.metadata.create_all(bind=engine)
        
        logger.info("✅ Database migration completed successfully!")
        logger.info("New tables created:")
        logger.info("  - trading_signals")
        logger.info("  - risk_metrics")
        logger.info("  - port folio_optimizations")
        logger.info("  - sentiment_data")
        logger.info("  - backtest_results")
        
    except Exception as e:
        logger.error(f"❌ Migration failed: {e}")
        raise

if __name__ == "__main__":
    migrate_database()
