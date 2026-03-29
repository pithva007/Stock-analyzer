#!/usr/bin/env python3
"""
Initialize the database with all required tables
Run this script before starting the application
"""
import logging
from database import init_db, engine, Base
from sqlalchemy import inspect

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """Initialize database tables"""
    try:
        # Import all models to register them
        import models
        import auth.models
        
        logger.info("Creating all database tables...")
        Base.metadata.create_all(bind=engine)
        
        # Verify tables were created
        inspector = inspect(engine)
        tables = inspector.get_table_names()
        
        logger.info(f"✅ Database initialized successfully!")
        logger.info(f"📊 Created tables: {', '.join(tables)}")
        
        # List all tables for verification
        logger.info("\nTable details:")
        for table_name in tables:
            columns = inspector.get_columns(table_name)
            logger.info(f"  - {table_name}: {len(columns)} columns")
        
    except Exception as e:
        logger.error(f"❌ Database initialization failed: {e}")
        raise

if __name__ == "__main__":
    main()
