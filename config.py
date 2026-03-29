"""
Configuration management using environment variables
"""
import os
from dotenv import load_dotenv
from typing import List

load_dotenv()

class Settings:
    """Application settings from environment variables"""
    
    # Database
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./portfolio.db")
    
    # Security
    SECRET_KEY: str = os.getenv("SECRET_KEY", "your-secret-key-please-change-in-production-09876543210")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))
    
    # Redis
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379")
    CACHE_TTL: int = int(os.getenv("CACHE_TTL", "300"))
    
    # API
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    
    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    
    # CORS
    ALLOWED_ORIGINS: List[str] = os.getenv(
        "ALLOWED_ORIGINS", 
        "http://localhost:3000,http://localhost:8000"
    ).split(",")
    
    # Rate Limiting
    GENERAL_RATE_LIMIT: str = os.getenv("GENERAL_RATE_LIMIT", "60/minute")
    ML_RATE_LIMIT: str = os.getenv("ML_RATE_LIMIT", "10/minute")
    CHATBOT_RATE_LIMIT: str = os.getenv("CHATBOT_RATE_LIMIT", "10/minute")
    
    # Environment
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
    DEBUG: bool = os.getenv("DEBUG", "True").lower() in ("true", "1", "yes")
    
    # Financial Disclaimer
    FINANCIAL_DISCLAIMER: str = (
        "This platform provides general financial information and analysis for educational purposes only. "
        "The content, data, and tools are not intended as financial, investment, tax, or legal advice. "
        "Past performance does not guarantee future results. All investments carry risk, including potential loss of principal. "
        "Users should conduct their own research and consult with qualified financial advisors before making investment decisions. "
        "The platform providers are not liable for any financial losses or damages resulting from use of this service."
    )

settings = Settings()
