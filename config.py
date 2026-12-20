"""
Configuration management using environment variables
"""
import logging
import os
import secrets
from dotenv import load_dotenv
from typing import List

load_dotenv()

logger = logging.getLogger(__name__)

INSECURE_DEFAULT_SECRET_KEY = "your-secret-key-please-change-in-production-09876543210"


def _load_secret_key() -> str:
    env_key = os.getenv("SECRET_KEY", "").strip()
    if not env_key or env_key == INSECURE_DEFAULT_SECRET_KEY:
        if os.getenv("ENVIRONMENT", "development").lower() == "production":
            return env_key
        logger.warning(
            "SECRET_KEY is unset or uses the default placeholder; generating an ephemeral dev key. "
            "Set a persistent SECRET_KEY (32+ chars) in .env."
        )
        return secrets.token_urlsafe(48)
    return env_key


class Settings:
    """Application settings from environment variables"""

    # Database
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./portfolio.db")

    # Security
    SECRET_KEY: str = _load_secret_key()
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
    ALLOWED_ORIGINS: List[str] = [
        origin.strip()
        for origin in os.getenv(
            "ALLOWED_ORIGINS",
            "http://localhost:3000,http://localhost:8000,http://127.0.0.1:8000",
        ).split(",")
        if origin.strip()
    ]

    # Rate Limiting
    GENERAL_RATE_LIMIT: str = os.getenv("GENERAL_RATE_LIMIT", "60/minute")
    AUTH_RATE_LIMIT: str = os.getenv("AUTH_RATE_LIMIT", "10/minute")
    ML_RATE_LIMIT: str = os.getenv("ML_RATE_LIMIT", "10/minute")
    CHATBOT_RATE_LIMIT: str = os.getenv("CHATBOT_RATE_LIMIT", "10/minute")

    # Environment
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development").lower()
    DEBUG: bool = os.getenv("DEBUG", "True").lower() in ("true", "1", "yes")

    # Financial Disclaimer
    FINANCIAL_DISCLAIMER: str = (
        "This platform provides general financial information and analysis for educational purposes only. "
        "The content, data, and tools are not intended as financial, investment, tax, or legal advice. "
        "Past performance does not guarantee future results. All investments carry risk, including potential loss of principal. "
        "Users should conduct their own research and consult with qualified financial advisors before making investment decisions. "
        "The platform providers are not liable for any financial losses or damages resulting from use of this service."
    )

    def validate_security(self) -> None:
        """Fail fast on insecure security settings in production."""
        if self.ENVIRONMENT == "production":
            if (
                not self.SECRET_KEY
                or self.SECRET_KEY == INSECURE_DEFAULT_SECRET_KEY
                or len(self.SECRET_KEY) < 32
            ):
                raise RuntimeError(
                    "Production startup blocked: SECRET_KEY must be set to a random value of at least 32 characters."
                )
            if "*" in self.ALLOWED_ORIGINS:
                raise RuntimeError(
                    "Production startup blocked: ALLOWED_ORIGINS must not contain '*' when credentials are enabled."
                )
        elif not self.SECRET_KEY or len(self.SECRET_KEY) < 32:
            logger.warning("SECRET_KEY is shorter than 32 characters; rotate it before production deployment.")


settings = Settings()
