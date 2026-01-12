"""
API Key authentication service.
"""

import hashlib
import secrets
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from api.config import get_settings
from api.db.models import APIKey

settings = get_settings()


class AuthService:
    """Service for API key management and validation."""

    @staticmethod
    def generate_api_key() -> tuple[str, str, str]:
        """
        Generate a new API key.

        Returns:
            Tuple of (full_key, key_hash, key_prefix)
        """
        random_part = secrets.token_urlsafe(32)
        full_key = f"{settings.api_key_prefix}{random_part}"
        key_hash = hashlib.sha256(full_key.encode()).hexdigest()
        key_prefix = full_key[:16]
        return full_key, key_hash, key_prefix

    @staticmethod
    def hash_key(api_key: str) -> str:
        """Hash an API key for comparison."""
        return hashlib.sha256(api_key.encode()).hexdigest()

    async def create_api_key(
        self,
        db: AsyncSession,
        name: Optional[str] = None,
        created_by: Optional[str] = None,
        rate_limit_per_minute: int = 10,
        rate_limit_per_day: int = 1000,
    ) -> tuple[str, APIKey]:
        """
        Create a new API key in the database.

        Returns:
            Tuple of (plain_text_key, api_key_record)
        """
        full_key, key_hash, key_prefix = self.generate_api_key()

        api_key = APIKey(
            key_hash=key_hash,
            key_prefix=key_prefix,
            name=name,
            created_by=created_by,
            rate_limit_per_minute=rate_limit_per_minute,
            rate_limit_per_day=rate_limit_per_day,
        )

        db.add(api_key)
        await db.commit()
        await db.refresh(api_key)

        return full_key, api_key

    async def validate_api_key(
        self,
        db: AsyncSession,
        api_key: str,
    ) -> Optional[APIKey]:
        """
        Validate an API key and return the record if valid.

        Returns:
            APIKey record if valid, None otherwise.
        """
        if not api_key or not api_key.startswith(settings.api_key_prefix):
            return None

        key_hash = self.hash_key(api_key)

        result = await db.execute(
            select(APIKey).where(
                APIKey.key_hash == key_hash,
                APIKey.is_active == True,
            )
        )
        api_key_record = result.scalar_one_or_none()

        if not api_key_record:
            return None

        # Check expiration
        if api_key_record.expires_at and api_key_record.expires_at < datetime.now(timezone.utc):
            return None

        # Update usage stats
        await db.execute(
            update(APIKey)
            .where(APIKey.id == api_key_record.id)
            .values(
                total_requests=APIKey.total_requests + 1,
                last_used_at=datetime.now(timezone.utc),
            )
        )
        await db.commit()

        return api_key_record

    async def deactivate_api_key(
        self,
        db: AsyncSession,
        key_id: str,
    ) -> bool:
        """Deactivate an API key."""
        result = await db.execute(
            update(APIKey)
            .where(APIKey.id == key_id)
            .values(is_active=False)
        )
        await db.commit()
        return result.rowcount > 0

    async def get_api_key_by_prefix(
        self,
        db: AsyncSession,
        prefix: str,
    ) -> Optional[APIKey]:
        """Get an API key by its prefix."""
        result = await db.execute(
            select(APIKey).where(APIKey.key_prefix == prefix)
        )
        return result.scalar_one_or_none()


# Singleton instance
auth_service = AuthService()
