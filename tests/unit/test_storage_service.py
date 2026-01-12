"""Unit tests for storage service."""

import pytest
import uuid
from pathlib import Path
from unittest.mock import patch, MagicMock

# Import with mocked settings
with patch("api.config.get_settings") as mock_settings:
    mock_settings.return_value = MagicMock(
        upload_dir="./test_uploads",
        max_file_size_mb=10,
        file_retention_hours=24,
    )
    from api.services.storage_service import StorageService, ALLOWED_EXTENSIONS


class TestStorageService:
    """Tests for StorageService class."""

    def test_allowed_extensions(self):
        """Test that allowed extensions are defined."""
        assert ".wav" in ALLOWED_EXTENSIONS
        assert ".mp3" in ALLOWED_EXTENSIONS
        assert ".m4a" in ALLOWED_EXTENSIONS
        assert ".ogg" in ALLOWED_EXTENSIONS
        assert ".flac" in ALLOWED_EXTENSIONS
        assert ".webm" in ALLOWED_EXTENSIONS

    def test_validate_file_extension_valid(self):
        """Test validation of allowed extensions."""
        with patch("api.config.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                upload_dir="./test_uploads",
                max_file_size_mb=10,
            )
            service = StorageService()

            assert service.validate_file_extension("test.wav") is True
            assert service.validate_file_extension("test.mp3") is True
            assert service.validate_file_extension("TEST.WAV") is True  # Case insensitive

    def test_validate_file_extension_invalid(self):
        """Test rejection of invalid extensions."""
        with patch("api.config.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                upload_dir="./test_uploads",
                max_file_size_mb=10,
            )
            service = StorageService()

            assert service.validate_file_extension("test.exe") is False
            assert service.validate_file_extension("test.txt") is False
            assert service.validate_file_extension("test.py") is False

    def test_get_file_extension(self):
        """Test file extension extraction."""
        with patch("api.config.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                upload_dir="./test_uploads",
                max_file_size_mb=10,
            )
            service = StorageService()

            assert service.get_file_extension("test.wav") == ".wav"
            assert service.get_file_extension("test.MP3") == ".mp3"
            assert service.get_file_extension("my.file.name.flac") == ".flac"

    def test_get_file_path_exact_match(self, tmp_path):
        """Test that get_file_path uses exact prefix matching."""
        with patch("api.config.get_settings") as mock_settings:
            mock_settings.return_value = MagicMock(
                upload_dir=str(tmp_path),
                max_file_size_mb=10,
            )
            service = StorageService()
            service.upload_dir = tmp_path

            # Create test files
            job_id = uuid.uuid4()
            correct_file = tmp_path / f"{job_id}_20250108_120000.wav"
            wrong_file = tmp_path / f"other_{job_id}_file.wav"

            correct_file.touch()
            wrong_file.touch()

            # Should find the file starting with the job_id
            result = service.get_file_path(job_id, ".wav")
            assert str(job_id) in result
            assert result == str(correct_file)
