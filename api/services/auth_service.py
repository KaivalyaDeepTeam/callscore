"""
API Key authentication service.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from api.config import get_settings
from api.db.models import APIKey
from api.middleware.metrics import record_api_key_validation

settings = get_settings()
audit_logger = logging.getLogger("api.audit")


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

        # Audit log: API key created
        audit_logger.info(
            "API key created",
            extra={
                "event": "api_key_created",
                "key_id": str(api_key.id),
                "key_prefix": key_prefix,
                "key_name": name,  # Renamed from 'name' to avoid LogRecord conflict
                "created_by": created_by,
            }
        )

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
            record_api_key_validation("invalid")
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
            record_api_key_validation("invalid")
            return None

        # Check expiration
        if api_key_record.expires_at and api_key_record.expires_at < datetime.now(timezone.utc):
            record_api_key_validation("expired")
            audit_logger.warning(
                "Expired API key used",
                extra={
                    "event": "api_key_expired",
                    "key_id": str(api_key_record.id),
                    "key_prefix": api_key_record.key_prefix,
                    "expired_at": api_key_record.expires_at.isoformat(),
                }
            )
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

        record_api_key_validation("valid")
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

        if result.rowcount > 0:
            audit_logger.info(
                "API key deactivated",
                extra={
                    "event": "api_key_deactivated",
                    "key_id": str(key_id),
                }
            )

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

    async def rotate_api_key(
        self,
        db: AsyncSession,
        old_key: str,
        grace_period_hours: int = 24,
    ) -> tuple[str, APIKey]:
        """
        Rotate an API key while maintaining a grace period.

        Creates a new key and schedules the old key for deactivation
        after the grace period. This allows clients to transition smoothly.

        Args:
            db: Database session
            old_key: The current API key to rotate
            grace_period_hours: Hours to keep old key active (default 24)

        Returns:
            Tuple of (new_plain_text_key, new_api_key_record)

        Raises:
            ValueError: If old key is invalid or already inactive
        """
        from datetime import timedelta

        # Validate the old key
        old_key_hash = self.hash_key(old_key)
        result = await db.execute(
            select(APIKey).where(
                APIKey.key_hash == old_key_hash,
                APIKey.is_active == True,
            )
        )
        old_key_record = result.scalar_one_or_none()

        if not old_key_record:
            raise ValueError("Invalid or inactive API key")

        # Create new key with same settings
        new_full_key, new_key_hash, new_key_prefix = self.generate_api_key()

        new_api_key = APIKey(
            key_hash=new_key_hash,
            key_prefix=new_key_prefix,
            name=f"{old_key_record.name} (rotated)" if old_key_record.name else None,
            created_by=old_key_record.created_by,
            rate_limit_per_minute=old_key_record.rate_limit_per_minute,
            rate_limit_per_day=old_key_record.rate_limit_per_day,
            # Copy metadata reference to new key
        )

        db.add(new_api_key)

        # Set old key to expire after grace period
        expiry_time = datetime.now(timezone.utc) + timedelta(hours=grace_period_hours)
        await db.execute(
            update(APIKey)
            .where(APIKey.id == old_key_record.id)
            .values(expires_at=expiry_time)
        )

        await db.commit()
        await db.refresh(new_api_key)

        # Audit log
        audit_logger.info(
            "API key rotated",
            extra={
                "event": "api_key_rotated",
                "old_key_id": str(old_key_record.id),
                "old_key_prefix": old_key_record.key_prefix,
                "new_key_id": str(new_api_key.id),
                "new_key_prefix": new_key_prefix,
                "grace_period_hours": grace_period_hours,
                "old_key_expires_at": expiry_time.isoformat(),
            }
        )

        return new_full_key, new_api_key

    async def list_api_keys(
        self,
        db: AsyncSession,
        include_inactive: bool = False,
    ) -> list[APIKey]:
        """
        List all API keys.

        Args:
            db: Database session
            include_inactive: Include deactivated keys

        Returns:
            List of APIKey records
        """
        query = select(APIKey)
        if not include_inactive:
            query = query.where(APIKey.is_active == True)

        query = query.order_by(APIKey.created_at.desc())

        result = await db.execute(query)
        return list(result.scalars().all())

    async def update_api_key_limits(
        self,
        db: AsyncSession,
        key_id: str,
        rate_limit_per_minute: Optional[int] = None,
        rate_limit_per_day: Optional[int] = None,
    ) -> bool:
        """
        Update rate limits for an API key.

        Args:
            db: Database session
            key_id: API key ID
            rate_limit_per_minute: New per-minute limit (None = no change)
            rate_limit_per_day: New per-day limit (None = no change)

        Returns:
            True if key was updated
        """
        values = {}
        if rate_limit_per_minute is not None:
            values["rate_limit_per_minute"] = rate_limit_per_minute
        if rate_limit_per_day is not None:
            values["rate_limit_per_day"] = rate_limit_per_day

        if not values:
            return False

        result = await db.execute(
            update(APIKey)
            .where(APIKey.id == key_id)
            .values(**values)
        )
        await db.commit()

        if result.rowcount > 0:
            audit_logger.info(
                "API key limits updated",
                extra={
                    "event": "api_key_limits_updated",
                    "key_id": str(key_id),
                    **values,
                }
            )

        return result.rowcount > 0

    async def extend_api_key_expiry(
        self,
        db: AsyncSession,
        key_id: str,
        extend_hours: int = 24,
    ) -> Optional[datetime]:
        """
        Extend an API key's expiration time.

        Args:
            db: Database session
            key_id: API key ID
            extend_hours: Hours to extend by

        Returns:
            New expiration time, or None if key not found
        """
        from datetime import timedelta

        result = await db.execute(
            select(APIKey).where(APIKey.id == key_id)
        )
        api_key = result.scalar_one_or_none()

        if not api_key:
            return None

        # Calculate new expiry
        current_expiry = api_key.expires_at or datetime.now(timezone.utc)
        new_expiry = current_expiry + timedelta(hours=extend_hours)

        await db.execute(
            update(APIKey)
            .where(APIKey.id == key_id)
            .values(expires_at=new_expiry)
        )
        await db.commit()

        audit_logger.info(
            "API key expiry extended",
            extra={
                "event": "api_key_expiry_extended",
                "key_id": str(key_id),
                "old_expiry": current_expiry.isoformat() if api_key.expires_at else None,
                "new_expiry": new_expiry.isoformat(),
            }
        )

        return new_expiry


# Singleton instance
auth_service = AuthService()
