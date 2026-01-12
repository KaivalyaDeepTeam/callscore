#!/usr/bin/env python3
"""
API Key Management Script.

Usage:
    python scripts/create_api_key.py create --name "My API Key"
    python scripts/create_api_key.py list
    python scripts/create_api_key.py deactivate --prefix "sk-sales-abc123"
"""

import argparse
import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from api.config import get_settings
from api.db.database import async_session_maker, init_db
from api.services.auth_service import auth_service


async def create_api_key(
    name: str = None,
    rate_limit_per_minute: int = 10,
    rate_limit_per_day: int = 1000,
):
    """Create a new API key."""
    await init_db()

    async with async_session_maker() as db:
        plain_key, api_key = await auth_service.create_api_key(
            db=db,
            name=name,
            rate_limit_per_minute=rate_limit_per_minute,
            rate_limit_per_day=rate_limit_per_day,
        )

    print("\n" + "=" * 60)
    print("API KEY CREATED SUCCESSFULLY")
    print("=" * 60)
    print(f"\nAPI Key: {plain_key}")
    print(f"\nPrefix:  {api_key.key_prefix}")
    print(f"Name:    {api_key.name or 'N/A'}")
    print(f"ID:      {api_key.id}")
    print(f"\nRate Limits:")
    print(f"  Per Minute: {api_key.rate_limit_per_minute}")
    print(f"  Per Day:    {api_key.rate_limit_per_day}")
    print("\n" + "-" * 60)
    print("IMPORTANT: Store this API key securely.")
    print("It will NOT be shown again!")
    print("-" * 60 + "\n")

    return plain_key


async def list_api_keys():
    """List all API keys."""
    from sqlalchemy import select

    from api.db.models import APIKey

    await init_db()

    async with async_session_maker() as db:
        result = await db.execute(select(APIKey).order_by(APIKey.created_at.desc()))
        keys = result.scalars().all()

    if not keys:
        print("\nNo API keys found.\n")
        return

    print("\n" + "=" * 80)
    print("API KEYS")
    print("=" * 80)
    print(f"\n{'Prefix':<20} {'Name':<20} {'Active':<8} {'Requests':<10} {'Created'}")
    print("-" * 80)

    for key in keys:
        created = key.created_at.strftime("%Y-%m-%d %H:%M")
        print(
            f"{key.key_prefix:<20} {(key.name or 'N/A'):<20} "
            f"{'Yes' if key.is_active else 'No':<8} {key.total_requests:<10} {created}"
        )

    print("\n")


async def deactivate_api_key(prefix: str):
    """Deactivate an API key by prefix."""
    from sqlalchemy import select, update

    from api.db.models import APIKey

    await init_db()

    async with async_session_maker() as db:
        # Find the key
        result = await db.execute(select(APIKey).where(APIKey.key_prefix == prefix))
        key = result.scalar_one_or_none()

        if not key:
            print(f"\nAPI key with prefix '{prefix}' not found.\n")
            return False

        # Deactivate
        await db.execute(
            update(APIKey).where(APIKey.id == key.id).values(is_active=False)
        )
        await db.commit()

    print(f"\nAPI key '{prefix}' has been deactivated.\n")
    return True


def main():
    parser = argparse.ArgumentParser(description="API Key Management")
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Create command
    create_parser = subparsers.add_parser("create", help="Create a new API key")
    create_parser.add_argument("--name", "-n", help="Friendly name for the key")
    create_parser.add_argument(
        "--rate-minute",
        type=int,
        default=10,
        help="Rate limit per minute (default: 10)",
    )
    create_parser.add_argument(
        "--rate-day",
        type=int,
        default=1000,
        help="Rate limit per day (default: 1000)",
    )

    # List command
    subparsers.add_parser("list", help="List all API keys")

    # Deactivate command
    deactivate_parser = subparsers.add_parser("deactivate", help="Deactivate an API key")
    deactivate_parser.add_argument(
        "--prefix", "-p", required=True, help="Key prefix to deactivate"
    )

    args = parser.parse_args()

    if args.command == "create":
        asyncio.run(
            create_api_key(
                name=args.name,
                rate_limit_per_minute=args.rate_minute,
                rate_limit_per_day=args.rate_day,
            )
        )
    elif args.command == "list":
        asyncio.run(list_api_keys())
    elif args.command == "deactivate":
        asyncio.run(deactivate_api_key(args.prefix))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
