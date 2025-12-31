from database import engine, Base
import models

print("⏳ Connecting to PostgreSQL...")

try:
    # This line creates the tables in the database
    Base.metadata.create_all(bind=engine)
    print("✅ Successfully created tables in PostgreSQL!")
    print("   (Tables: Users, Stocks, Portfolio, Fundamentals, QuarterlyResults)")
except Exception as e:
    print(f"❌ Error: {e}")
    print("Try checking if your database 'stock_analysis' exists.")
    