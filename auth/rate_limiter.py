"""
Rate limiting configuration using slowapi
"""
import logging
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from fastapi import Request, Response
import os
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Initialize limiter
limiter = Limiter(key_func=get_remote_address)

# Rate limit configurations
GENERAL_RATE_LIMIT = os.getenv("GENERAL_RATE_LIMIT", "60/minute")
AUTH_RATE_LIMIT = os.getenv("AUTH_RATE_LIMIT", "10/minute")
ML_RATE_LIMIT = os.getenv("ML_RATE_LIMIT", "10/minute")
CHATBOT_RATE_LIMIT = os.getenv("CHATBOT_RATE_LIMIT", "10/minute")

def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> Response:
    """
    Custom handler for rate limit exceeded errors
    Returns 429 with Retry-After header
    """
    response = Response(
        content='{"detail": "Rate limit exceeded. Please try again later."}',
        status_code=429,
        media_type="application/json"
    )
    response.headers["Retry-After"] = str(exc.detail)
    client_host = request.client.host if request.client else "unknown"
    logger.warning(f"Rate limit exceeded for {client_host}")
    return response
