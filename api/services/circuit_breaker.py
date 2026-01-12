"""
Circuit breaker implementation for external service calls.

Prevents cascade failures by temporarily blocking calls to failing services.
Implements the circuit breaker pattern with configurable thresholds.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from functools import wraps
from typing import Callable, Optional, TypeVar, Any, Dict

from api.exceptions import CircuitBreakerOpenError

logger = logging.getLogger(__name__)

T = TypeVar('T')


class CircuitState(Enum):
    """Circuit breaker states."""
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Blocking all requests
    HALF_OPEN = "half_open"  # Testing if service recovered


@dataclass
class CircuitBreakerConfig:
    """Configuration for circuit breaker."""
    failure_threshold: int = 5        # Failures before opening
    success_threshold: int = 3        # Successes in half-open to close
    timeout: float = 60.0             # Seconds before trying half-open
    excluded_exceptions: tuple = ()   # Exceptions that don't count as failures


@dataclass
class CircuitBreakerStats:
    """Statistics for circuit breaker."""
    state: CircuitState = CircuitState.CLOSED
    failures: int = 0
    successes: int = 0
    last_failure_time: Optional[float] = None
    last_success_time: Optional[float] = None
    total_calls: int = 0
    total_failures: int = 0
    total_blocked: int = 0


class CircuitBreaker:
    """
    Circuit breaker for protecting external service calls.

    States:
    - CLOSED: Normal operation, requests pass through
    - OPEN: Service is failing, requests are blocked
    - HALF_OPEN: Testing if service recovered

    Example:
        breaker = CircuitBreaker("openai", failure_threshold=5)

        @breaker
        async def call_openai():
            return await openai_client.chat.completions.create(...)

        # Or use context manager
        async with breaker:
            await openai_client.chat.completions.create(...)
    """

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        success_threshold: int = 3,
        timeout: float = 60.0,
        excluded_exceptions: tuple = ()
    ):
        """
        Initialize circuit breaker.

        Args:
            name: Service name for logging
            failure_threshold: Number of failures before opening circuit
            success_threshold: Number of successes in half-open to close circuit
            timeout: Seconds to wait before trying half-open
            excluded_exceptions: Exceptions that don't count as failures
        """
        self.name = name
        self.config = CircuitBreakerConfig(
            failure_threshold=failure_threshold,
            success_threshold=success_threshold,
            timeout=timeout,
            excluded_exceptions=excluded_exceptions
        )
        self._stats = CircuitBreakerStats()
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        """Get current circuit state."""
        return self._stats.state

    @property
    def stats(self) -> CircuitBreakerStats:
        """Get circuit breaker statistics."""
        return self._stats

    def _should_allow_request(self) -> bool:
        """Check if request should be allowed based on current state."""
        if self._stats.state == CircuitState.CLOSED:
            return True

        if self._stats.state == CircuitState.OPEN:
            # Check if timeout has passed
            if self._stats.last_failure_time:
                elapsed = time.time() - self._stats.last_failure_time
                if elapsed >= self.config.timeout:
                    self._stats.state = CircuitState.HALF_OPEN
                    self._stats.successes = 0
                    logger.info(f"Circuit breaker '{self.name}' entering HALF_OPEN state")
                    return True
            return False

        # HALF_OPEN state - allow requests
        return True

    def _record_success(self):
        """Record a successful call."""
        self._stats.successes += 1
        self._stats.total_calls += 1
        self._stats.last_success_time = time.time()

        if self._stats.state == CircuitState.HALF_OPEN:
            if self._stats.successes >= self.config.success_threshold:
                self._stats.state = CircuitState.CLOSED
                self._stats.failures = 0
                logger.info(f"Circuit breaker '{self.name}' CLOSED (recovered)")
        elif self._stats.state == CircuitState.CLOSED:
            # Reset failure count on success
            self._stats.failures = 0

    def _record_failure(self, exception: Exception):
        """Record a failed call."""
        # Check if exception should be excluded
        if isinstance(exception, self.config.excluded_exceptions):
            return

        self._stats.failures += 1
        self._stats.total_failures += 1
        self._stats.total_calls += 1
        self._stats.last_failure_time = time.time()

        if self._stats.state == CircuitState.HALF_OPEN:
            # Any failure in half-open opens the circuit
            self._stats.state = CircuitState.OPEN
            self._stats.successes = 0
            logger.warning(f"Circuit breaker '{self.name}' OPENED (half-open failure)")

        elif self._stats.state == CircuitState.CLOSED:
            if self._stats.failures >= self.config.failure_threshold:
                self._stats.state = CircuitState.OPEN
                logger.warning(
                    f"Circuit breaker '{self.name}' OPENED "
                    f"(failures: {self._stats.failures})"
                )

    def get_reset_time(self) -> float:
        """Get time until circuit breaker resets."""
        if self._stats.state != CircuitState.OPEN:
            return 0.0

        if self._stats.last_failure_time:
            elapsed = time.time() - self._stats.last_failure_time
            return max(0.0, self.config.timeout - elapsed)
        return self.config.timeout

    async def __aenter__(self):
        """Async context manager entry."""
        async with self._lock:
            if not self._should_allow_request():
                self._stats.total_blocked += 1
                reset_time = self.get_reset_time()
                raise CircuitBreakerOpenError(self.name, reset_time)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        async with self._lock:
            if exc_type is None:
                self._record_success()
            elif exc_val is not None:
                self._record_failure(exc_val)
        return False

    def __call__(self, func: Callable[..., T]) -> Callable[..., T]:
        """Decorator for wrapping functions with circuit breaker."""

        @wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            async with self:
                return await func(*args, **kwargs)

        @wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            # For sync functions, check without async lock
            if not self._should_allow_request():
                self._stats.total_blocked += 1
                reset_time = self.get_reset_time()
                raise CircuitBreakerOpenError(self.name, reset_time)

            try:
                result = func(*args, **kwargs)
                self._record_success()
                return result
            except Exception as e:
                self._record_failure(e)
                raise

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    def reset(self):
        """Reset circuit breaker to closed state."""
        self._stats = CircuitBreakerStats()
        logger.info(f"Circuit breaker '{self.name}' manually reset")


class CircuitBreakerRegistry:
    """
    Registry for managing multiple circuit breakers.

    Provides a central place to create and access circuit breakers.
    """

    def __init__(self):
        self._breakers: Dict[str, CircuitBreaker] = {}

    def get_or_create(
        self,
        name: str,
        failure_threshold: int = 5,
        success_threshold: int = 3,
        timeout: float = 60.0,
        excluded_exceptions: tuple = ()
    ) -> CircuitBreaker:
        """Get existing or create new circuit breaker."""
        if name not in self._breakers:
            self._breakers[name] = CircuitBreaker(
                name=name,
                failure_threshold=failure_threshold,
                success_threshold=success_threshold,
                timeout=timeout,
                excluded_exceptions=excluded_exceptions
            )
        return self._breakers[name]

    def get(self, name: str) -> Optional[CircuitBreaker]:
        """Get circuit breaker by name."""
        return self._breakers.get(name)

    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics for all circuit breakers."""
        return {
            name: {
                "state": breaker.state.value,
                "failures": breaker.stats.failures,
                "total_calls": breaker.stats.total_calls,
                "total_failures": breaker.stats.total_failures,
                "total_blocked": breaker.stats.total_blocked,
                "reset_time": breaker.get_reset_time()
            }
            for name, breaker in self._breakers.items()
        }

    def reset_all(self):
        """Reset all circuit breakers."""
        for breaker in self._breakers.values():
            breaker.reset()


# Global registry instance
circuit_breaker_registry = CircuitBreakerRegistry()


# Pre-configured circuit breakers for common services
def get_openai_circuit_breaker() -> CircuitBreaker:
    """Get circuit breaker for OpenAI API."""
    return circuit_breaker_registry.get_or_create(
        name="openai",
        failure_threshold=5,
        success_threshold=2,
        timeout=60.0,
        # Don't count validation errors as failures
        excluded_exceptions=(ValueError, TypeError)
    )


def get_redis_circuit_breaker() -> CircuitBreaker:
    """Get circuit breaker for Redis."""
    return circuit_breaker_registry.get_or_create(
        name="redis",
        failure_threshold=3,
        success_threshold=1,
        timeout=30.0
    )
