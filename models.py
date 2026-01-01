from sqlalchemy import Column, Integer, String, Float, ForeignKey
from sqlalchemy.orm import relationship
from database import Base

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