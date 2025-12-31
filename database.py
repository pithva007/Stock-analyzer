from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

# 🟢 CONFIGURATION
SQLALCHEMY_DATABASE_URL = "sqlite:///./stock_portfolio.db"

# Create the connection engine
engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)

# Create the session maker
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base class for models
Base = declarative_base()

# Dependency helper
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()