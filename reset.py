from sqlalchemy.orm import Session
from database import SessionLocal
from models import Portfolio, Fundamental

def full_reset():
    db = SessionLocal()
    print("🧨 STARTING FACTORY RESET...")

    # Delete EVERYTHING in the Portfolio table
    rows_deleted = db.query(Portfolio).delete()
    print(f"   🗑️ Deleted {rows_deleted} portfolio entries.")

    # Delete Market Data (Optional, but cleaner)
    fund_deleted = db.query(Fundamental).delete()
    print(f"   🗑️ Deleted {fund_deleted} market data records.")

    db.commit()
    db.close()
    print("✨ System is completely clean. You can upload fresh files now.")

if __name__ == "__main__":
    full_reset()