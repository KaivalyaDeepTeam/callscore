"""Unit tests for authentication service."""

import pytest
from api.services.auth_service import AuthService


class TestAuthService:
    """Tests for AuthService class."""

    def test_generate_api_key_format(self):
        """Test that generated API key has correct format."""
        full_key, key_hash, key_prefix = AuthService.generate_api_key()

        # Check key starts with expected prefix
        assert full_key.startswith("sk-sales-")

        # Check key is long enough (prefix + 32 chars of base64)
        assert len(full_key) > 40

        # Check hash is SHA256 (64 hex chars)
        assert len(key_hash) == 64

        # Check prefix is stored
        assert len(key_prefix) == 16
        assert full_key.startswith(key_prefix)

    def test_generate_api_key_uniqueness(self):
        """Test that generated API keys are unique."""
        keys = [AuthService.generate_api_key()[0] for _ in range(10)]

        # All keys should be unique
        assert len(set(keys)) == 10

    def test_hash_key_consistency(self):
        """Test that hash_key is deterministic."""
        key = "sk-sales-test-key-12345"

        hash1 = AuthService.hash_key(key)
        hash2 = AuthService.hash_key(key)

        assert hash1 == hash2

    def test_hash_key_different_inputs(self):
        """Test that different keys produce different hashes."""
        hash1 = AuthService.hash_key("sk-sales-key1")
        hash2 = AuthService.hash_key("sk-sales-key2")

        assert hash1 != hash2
