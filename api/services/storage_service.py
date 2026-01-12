"""
File storage service for handling audio uploads.
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import BinaryIO

import aiofiles

logger = logging.getLogger(__name__)

from api.config import get_settings

settings = get_settings()

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}


class StorageService:
    """Service for handling file uploads and storage."""

    ALLOWED_EXTENSIONS = ALLOWED_EXTENSIONS  # Expose as class attribute

    def __init__(self):
        # Always use absolute path for uploads directory
        self.upload_dir = Path(settings.upload_dir).resolve()
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.max_file_size = settings.max_file_size_mb * 1024 * 1024

    def validate_file_extension(self, filename: str) -> bool:
        """Check if file has an allowed extension."""
        ext = Path(filename).suffix.lower()
        return ext in ALLOWED_EXTENSIONS

    def get_file_extension(self, filename: str) -> str:
        """Get the file extension."""
        return Path(filename).suffix.lower()

    async def save_upload(
        self,
        file: BinaryIO,
        original_filename: str,
        job_id: uuid.UUID,
    ) -> tuple[str, int]:
        """
        Save an uploaded file.

        Returns:
            Tuple of (file_path, file_size_bytes)
        """
        ext = self.get_file_extension(original_filename)
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported file format: {ext}")

        # Generate unique filename
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename = f"{job_id}_{timestamp}{ext}"
        filepath = self.upload_dir / filename

        # Save file with size check
        size = 0
        async with aiofiles.open(filepath, "wb") as f:
            while chunk := file.read(1024 * 1024):  # 1MB chunks
                size += len(chunk)
                if size > self.max_file_size:
                    await f.close()
                    os.remove(filepath)
                    raise ValueError(
                        f"File too large. Maximum size is {settings.max_file_size_mb}MB"
                    )
                await f.write(chunk)

        return str(filepath), size

    async def save_upload_async(
        self,
        file,
        original_filename: str,
        job_id: uuid.UUID,
    ) -> tuple[str, int]:
        """
        Save an uploaded file from async file object (FastAPI UploadFile).

        Returns:
            Tuple of (file_path, file_size_bytes)
        """
        ext = self.get_file_extension(original_filename)
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported file format: {ext}")

        # Generate unique filename
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename = f"{job_id}_{timestamp}{ext}"
        filepath = self.upload_dir / filename

        # Save file with size check
        size = 0
        async with aiofiles.open(filepath, "wb") as f:
            while True:
                # Handle both sync and async file objects
                if hasattr(file, 'read'):
                    chunk = file.read(1024 * 1024)
                    # If it's a coroutine, await it
                    if hasattr(chunk, '__await__'):
                        chunk = await chunk
                else:
                    break

                if not chunk:
                    break

                size += len(chunk)
                if size > self.max_file_size:
                    await f.close()
                    os.remove(filepath)
                    raise ValueError(
                        f"File too large. Maximum size is {settings.max_file_size_mb}MB"
                    )
                await f.write(chunk)

        return str(filepath), size

    async def delete_file(self, filepath: str) -> bool:
        """Delete a file."""
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
                return True
        except Exception as e:
            logger.warning(f"Failed to delete file {filepath}: {e}")
        return False

    async def cleanup_old_files(self) -> int:
        """
        Remove files older than retention period.

        Returns:
            Number of files deleted.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(hours=settings.file_retention_hours)
        deleted_count = 0

        for filepath in self.upload_dir.iterdir():
            if filepath.is_file():
                mtime = datetime.fromtimestamp(filepath.stat().st_mtime, tz=timezone.utc)
                if mtime < cutoff:
                    try:
                        filepath.unlink()
                        deleted_count += 1
                    except Exception as e:
                        logger.warning(f"Failed to cleanup file {filepath}: {e}")

        return deleted_count

    def get_file_path(self, job_id: uuid.UUID, extension: str) -> str:
        """
        Get the expected file path for a job.

        Uses exact UUID prefix match to prevent path traversal.
        """
        job_id_str = str(job_id)
        for filepath in self.upload_dir.iterdir():
            if filepath.is_file() and filepath.name.startswith(job_id_str):
                return str(filepath)
        return ""


# Singleton instance
storage_service = StorageService()
