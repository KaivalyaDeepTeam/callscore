"""
FastAPI dependencies for authentication and database.
"""

from typing import Optional

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.database import get_db
from api.db.models import APIKey
from api.services.auth_service import auth_service


async def get_api_key(
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    db: AsyncSession = Depends(get_db),
) -> APIKey:
    """
    Dependency to validate API key from header.

    Raises:
        HTTPException: If API key is missing or invalid.
    """
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide X-API-Key header.",
        )

    api_key_record = await auth_service.validate_api_key(db, x_api_key)

    if not api_key_record:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired API key.",
        )

    return api_key_record


async def get_optional_api_key(
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    db: AsyncSession = Depends(get_db),
) -> Optional[APIKey]:
    """
    Dependency to optionally validate API key.
    Returns None if no key provided instead of raising an error.
    """
    if not x_api_key:
        return None

    return await auth_service.validate_api_key(db, x_api_key)
