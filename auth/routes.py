"""
Authentication routes for user registration and login
"""
import logging
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from auth.models import AuthUser
from auth.rate_limiter import limiter, AUTH_RATE_LIMIT
from auth.schemas import (
    UserRegister,
    UserLogin,
    Token,
    UserResponse,
    UserUpdateResponse,
    PasswordChange,
    UserUpdate,
)
from auth.security import (
    get_password_hash,
    verify_password,
    create_user_token,
    get_current_user,
    get_db,
    ACCESS_TOKEN_EXPIRE_MINUTES,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _authenticate_user(db: Session, email: str, password: str) -> AuthUser:
    """Authenticate an active user by email and password, using a generic error to prevent enumeration."""
    normalized_email = email.strip().lower()
    user = db.query(AuthUser).filter(AuthUser.email == normalized_email).first()
    if not user or not user.is_active or not verify_password(password, user.hashed_password):
        logger.warning(f"Login failed for email: {normalized_email}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def _build_token_response(user: AuthUser) -> dict:
    return {
        "access_token": create_user_token(user),
        "token_type": "bearer",
        "expires_in": ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        "user": {
            "id": user.id,
            "name": user.name,
            "email": user.email,
        },
    }


@router.post("/register", response_model=Token, status_code=status.HTTP_201_CREATED)
@limiter.limit(AUTH_RATE_LIMIT)
async def register(request: Request, user_data: UserRegister, db: Session = Depends(get_db)):
    """
    Register a new user

    - **name**: Full name of the user
    - **email**: Valid email address (must be unique)
    - **password**: Strong password (min 8 chars, must include uppercase, lowercase, and digit)
    """
    logger.info(f"Registration attempt for email: {user_data.email}")

    existing_user = db.query(AuthUser).filter(AuthUser.email == user_data.email).first()
    if existing_user:
        logger.warning(f"Registration failed: Email already exists - {user_data.email}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered",
        )

    try:
        new_user = AuthUser(
            name=user_data.name,
            email=user_data.email,
            hashed_password=get_password_hash(user_data.password),
        )
        db.add(new_user)
        db.commit()
        db.refresh(new_user)

        logger.info(f"User registered successfully: {new_user.email}")
        return _build_token_response(new_user)
    except IntegrityError as e:
        db.rollback()
        logger.error(f"Database integrity error during registration: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered",
        )
    except Exception as e:
        db.rollback()
        logger.error(f"Unexpected error during registration: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Registration failed",
        )


@router.post("/login", response_model=Token)
@limiter.limit(AUTH_RATE_LIMIT)
async def login(request: Request, credentials: UserLogin, db: Session = Depends(get_db)):
    """
    Login with JSON email and password.

    Returns a JWT access token.
    """
    user = _authenticate_user(db, credentials.email, credentials.password)
    logger.info(f"User logged in successfully: {user.email}")
    return _build_token_response(user)


@router.post("/token", response_model=Token)
@limiter.limit(AUTH_RATE_LIMIT)
async def login_for_access_token(
    request: Request,
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    """
    OAuth2 password-flow login (form-encoded `username` = email, `password`).
    Used by Swagger UI /api/docs Authorize button.
    """
    user = _authenticate_user(db, form_data.username, form_data.password)
    logger.info(f"User logged in via OAuth2 form: {user.email}")
    return _build_token_response(user)


@router.post("/logout")
async def logout(
    current_user: AuthUser = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Log out the current user and revoke previously issued tokens server-side.
    """
    try:
        current_user.token_version += 1
        db.commit()
        logger.info(f"User logged out (tokens revoked): {current_user.email}")
        return {"message": "Logged out successfully"}
    except Exception as e:
        db.rollback()
        logger.error(f"Error during logout: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Logout failed",
        )


@router.get("/me", response_model=UserResponse)
async def get_current_user_info(current_user: AuthUser = Depends(get_current_user)):
    """
    Get current authenticated user information.

    Requires: Bearer token in Authorization header
    """
    return current_user


@router.put("/me", response_model=UserUpdateResponse)
async def update_user_profile(
    user_update: UserUpdate,
    current_user: AuthUser = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Update current user's profile. Reissues a fresh JWT when email changes.

    Requires: Bearer token in Authorization header
    """
    email_changed = False
    try:
        if user_update.name is not None:
            current_user.name = user_update.name

        if user_update.email is not None and user_update.email != current_user.email:
            existing_user = db.query(AuthUser).filter(AuthUser.email == user_update.email).first()
            if existing_user:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Email already in use",
                )
            current_user.email = user_update.email
            email_changed = True

        db.commit()
        db.refresh(current_user)

        response_data = {
            "id": current_user.id,
            "name": current_user.name,
            "email": current_user.email,
            "is_active": current_user.is_active,
            "created_at": current_user.created_at,
        }
        if email_changed:
            response_data["access_token"] = create_user_token(current_user)
            response_data["token_type"] = "bearer"
            response_data["expires_in"] = ACCESS_TOKEN_EXPIRE_MINUTES * 60

        logger.info(f"User profile updated: {current_user.email}")
        return response_data

    except HTTPException:
        raise
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already in use",
        )
    except Exception as e:
        db.rollback()
        logger.error(f"Error updating user profile: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update profile",
        )


@router.post("/change-password")
@limiter.limit(AUTH_RATE_LIMIT)
async def change_password(
    request: Request,
    password_data: PasswordChange,
    current_user: AuthUser = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Change password for current user. Revokes old tokens and returns a fresh JWT.

    Requires: Bearer token in Authorization header
    """
    if not verify_password(password_data.old_password, current_user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Incorrect current password",
        )

    if password_data.new_password == password_data.old_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="New password must be different from current password",
        )

    try:
        current_user.hashed_password = get_password_hash(password_data.new_password)
        current_user.token_version += 1
        db.commit()
        db.refresh(current_user)

        logger.info(f"Password changed (old tokens revoked) for user: {current_user.email}")
        return {
            "message": "Password updated successfully",
            "access_token": create_user_token(current_user),
            "token_type": "bearer",
            "expires_in": ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        }

    except Exception as e:
        db.rollback()
        logger.error(f"Error changing password: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to change password",
        )
