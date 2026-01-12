"""
Pydantic schemas for authentication.
"""

from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field


class APIKeyCreate(BaseModel):
    """Schema for creating a new API key."""

    name: Optional[str] = Field(None, max_length=100, description="Friendly name for the API key")
    rate_limit_per_minute: int = Field(10, ge=1, le=1000, description="Max requests per minute")
    rate_limit_per_day: int = Field(1000, ge=1, le=100000, description="Max requests per day")


class APIKeyResponse(BaseModel):
    """Schema for API key response (without the actual key)."""

    id: UUID
    key_prefix: str
    name: Optional[str]
    is_active: bool
    rate_limit_per_minute: int
    rate_limit_per_day: int
    total_requests: int
    last_used_at: Optional[datetime]
    created_at: datetime

    class Config:
        from_attributes = True


class APIKeyCreated(BaseModel):
    """Schema for newly created API key (includes the actual key)."""

    api_key: str = Field(..., description="The API key (only shown once)")
    key_prefix: str = Field(..., description="Key prefix for identification")
    id: UUID
    name: Optional[str]
    message: str = "Store this API key securely. It will not be shown again."
