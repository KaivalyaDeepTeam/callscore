"""
Tests for circuit breaker implementation.
"""

import asyncio
import pytest

from api.services.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerRegistry,
    CircuitState,
    get_openai_circuit_breaker,
)
from api.exceptions import CircuitBreakerOpenError


class TestCircuitBreaker:
    """Tests for CircuitBreaker class."""

    def test_initial_state_is_closed(self):
        """Circuit breaker starts in closed state."""
        breaker = CircuitBreaker("test", failure_threshold=3)
        assert breaker.state == CircuitState.CLOSED
        assert breaker.stats.failures == 0

    def test_stays_closed_below_threshold(self):
        """Circuit stays closed when failures are below threshold."""
        breaker = CircuitBreaker("test", failure_threshold=3)

        # Record 2 failures (below threshold of 3)
        breaker._record_failure(ValueError("error 1"))
        breaker._record_failure(ValueError("error 2"))

        assert breaker.state == CircuitState.CLOSED
        assert breaker.stats.failures == 2

    def test_opens_at_threshold(self):
        """Circuit opens when failures reach threshold."""
        breaker = CircuitBreaker("test", failure_threshold=3)

        # Record 3 failures (at threshold)
        for i in range(3):
            breaker._record_failure(ValueError(f"error {i}"))

        assert breaker.state == CircuitState.OPEN
        assert breaker.stats.failures == 3

    def test_success_resets_failures(self):
        """Success in closed state resets failure count."""
        breaker = CircuitBreaker("test", failure_threshold=3)

        breaker._record_failure(ValueError("error"))
        assert breaker.stats.failures == 1

        breaker._record_success()
        assert breaker.stats.failures == 0

    def test_open_circuit_blocks_requests(self):
        """Open circuit prevents request execution."""
        breaker = CircuitBreaker("test", failure_threshold=1, timeout=60.0)

        # Trip the circuit
        breaker._record_failure(ValueError("error"))
        assert breaker.state == CircuitState.OPEN

        # Should not allow request
        assert not breaker._should_allow_request()

    def test_half_open_after_timeout(self):
        """Circuit transitions to half-open after timeout."""
        breaker = CircuitBreaker("test", failure_threshold=1, timeout=0.1)

        # Trip the circuit
        breaker._record_failure(ValueError("error"))
        assert breaker.state == CircuitState.OPEN

        # Wait for timeout
        import time
        time.sleep(0.15)

        # Should allow request (transitions to half-open)
        assert breaker._should_allow_request()
        assert breaker.state == CircuitState.HALF_OPEN

    def test_half_open_closes_on_success(self):
        """Circuit closes after success threshold in half-open."""
        breaker = CircuitBreaker(
            "test",
            failure_threshold=1,
            success_threshold=2,
            timeout=0.1
        )

        # Trip and wait for half-open
        breaker._record_failure(ValueError("error"))
        import time
        time.sleep(0.15)
        breaker._should_allow_request()  # Transition to half-open

        # Record successes
        breaker._record_success()
        assert breaker.state == CircuitState.HALF_OPEN

        breaker._record_success()
        assert breaker.state == CircuitState.CLOSED

    def test_half_open_reopens_on_failure(self):
        """Circuit reopens on failure in half-open state."""
        breaker = CircuitBreaker("test", failure_threshold=1, timeout=0.1)

        # Trip and wait for half-open
        breaker._record_failure(ValueError("error"))
        import time
        time.sleep(0.15)
        breaker._should_allow_request()

        # Record failure in half-open
        breaker._record_failure(ValueError("another error"))
        assert breaker.state == CircuitState.OPEN

    def test_excluded_exceptions_not_counted(self):
        """Excluded exceptions don't count as failures."""
        breaker = CircuitBreaker(
            "test",
            failure_threshold=2,
            excluded_exceptions=(ValueError,)
        )

        # ValueError is excluded, shouldn't count
        breaker._record_failure(ValueError("excluded"))
        assert breaker.stats.failures == 0

        # TypeError is not excluded, should count
        breaker._record_failure(TypeError("not excluded"))
        assert breaker.stats.failures == 1

    def test_reset_clears_state(self):
        """Reset returns circuit to initial state."""
        breaker = CircuitBreaker("test", failure_threshold=1)

        breaker._record_failure(ValueError("error"))
        assert breaker.state == CircuitState.OPEN

        breaker.reset()
        assert breaker.state == CircuitState.CLOSED
        assert breaker.stats.failures == 0

    def test_get_reset_time(self):
        """Get reset time returns correct value."""
        breaker = CircuitBreaker("test", failure_threshold=1, timeout=60.0)

        # Closed state returns 0
        assert breaker.get_reset_time() == 0.0

        # Open state returns remaining time
        breaker._record_failure(ValueError("error"))
        reset_time = breaker.get_reset_time()
        assert 0 < reset_time <= 60.0


class TestCircuitBreakerAsync:
    """Async tests for circuit breaker."""

    @pytest.mark.asyncio
    async def test_context_manager_success(self):
        """Context manager records success."""
        breaker = CircuitBreaker("test", failure_threshold=3)

        async with breaker:
            pass  # Simulate successful operation

        assert breaker.stats.successes == 1
        assert breaker.stats.total_calls == 1

    @pytest.mark.asyncio
    async def test_context_manager_failure(self):
        """Context manager records failure."""
        breaker = CircuitBreaker("test", failure_threshold=3)

        with pytest.raises(ValueError):
            async with breaker:
                raise ValueError("test error")

        assert breaker.stats.failures == 1
        assert breaker.stats.total_failures == 1

    @pytest.mark.asyncio
    async def test_context_manager_blocks_when_open(self):
        """Context manager raises when circuit is open."""
        breaker = CircuitBreaker("test", failure_threshold=1, timeout=60.0)

        # Trip the circuit
        breaker._record_failure(ValueError("error"))

        with pytest.raises(CircuitBreakerOpenError) as exc_info:
            async with breaker:
                pass

        assert "openai" not in str(exc_info.value) or "test" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_decorator_success(self):
        """Decorator records success."""
        breaker = CircuitBreaker("test", failure_threshold=3)

        @breaker
        async def successful_operation():
            return "success"

        result = await successful_operation()
        assert result == "success"
        assert breaker.stats.successes == 1

    @pytest.mark.asyncio
    async def test_decorator_failure(self):
        """Decorator records failure and re-raises."""
        breaker = CircuitBreaker("test", failure_threshold=3)

        @breaker
        async def failing_operation():
            raise ValueError("test error")

        with pytest.raises(ValueError):
            await failing_operation()

        assert breaker.stats.failures == 1


class TestCircuitBreakerRegistry:
    """Tests for CircuitBreakerRegistry."""

    def test_get_or_create_creates_new(self):
        """get_or_create creates new breaker if not exists."""
        registry = CircuitBreakerRegistry()

        breaker = registry.get_or_create("test_service")
        assert breaker is not None
        assert breaker.name == "test_service"

    def test_get_or_create_returns_existing(self):
        """get_or_create returns existing breaker."""
        registry = CircuitBreakerRegistry()

        breaker1 = registry.get_or_create("test_service")
        breaker2 = registry.get_or_create("test_service")

        assert breaker1 is breaker2

    def test_get_returns_none_for_nonexistent(self):
        """get returns None for non-existent breaker."""
        registry = CircuitBreakerRegistry()

        assert registry.get("nonexistent") is None

    def test_get_all_stats(self):
        """get_all_stats returns stats for all breakers."""
        registry = CircuitBreakerRegistry()

        registry.get_or_create("service1")
        registry.get_or_create("service2")

        stats = registry.get_all_stats()
        assert "service1" in stats
        assert "service2" in stats

    def test_reset_all(self):
        """reset_all resets all breakers."""
        registry = CircuitBreakerRegistry()

        breaker = registry.get_or_create("test", failure_threshold=1)
        breaker._record_failure(ValueError("error"))
        assert breaker.state == CircuitState.OPEN

        registry.reset_all()
        assert breaker.state == CircuitState.CLOSED


class TestOpenAICircuitBreaker:
    """Tests for OpenAI-specific circuit breaker."""

    def test_get_openai_circuit_breaker(self):
        """get_openai_circuit_breaker returns configured breaker."""
        breaker = get_openai_circuit_breaker()

        assert breaker is not None
        assert breaker.name == "openai"
        assert breaker.config.failure_threshold == 5
        assert breaker.config.success_threshold == 2
        assert breaker.config.timeout == 60.0

    def test_openai_breaker_excludes_value_errors(self):
        """OpenAI breaker excludes ValueError and TypeError."""
        breaker = get_openai_circuit_breaker()

        # These shouldn't count as failures
        breaker._record_failure(ValueError("validation error"))
        breaker._record_failure(TypeError("type error"))

        assert breaker.stats.failures == 0

    def test_singleton_behavior(self):
        """get_openai_circuit_breaker returns same instance."""
        breaker1 = get_openai_circuit_breaker()
        breaker2 = get_openai_circuit_breaker()

        assert breaker1 is breaker2
