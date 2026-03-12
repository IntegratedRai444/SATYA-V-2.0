"""
Circuit Breaker Pattern Implementation
Provides fault tolerance for external service calls
"""

import asyncio
import logging
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Optional, Union
from functools import wraps

logger = logging.getLogger(__name__)

class CircuitState(Enum):
    """Circuit breaker states"""
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Circuit is open, calls fail fast
    HALF_OPEN = "half_open"  # Testing if service has recovered

class CircuitBreaker:
    """
    Circuit breaker implementation for fault tolerance
    
    Prevents cascading failures by detecting when a service is failing
    and temporarily rejecting calls to that service.
    """
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: int = 60,
        expected_exception: type = Exception,
        name: str = "CircuitBreaker"
    ):
        """
        Initialize circuit breaker
        
        Args:
            failure_threshold: Number of failures before opening circuit
            recovery_timeout: Seconds to wait before trying again
            expected_exception: Exception type that counts as failure
            name: Circuit breaker name for logging
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        self.name = name
        
        # State tracking
        self.failure_count = 0
        self.last_failure_time = None
        self.state = CircuitState.CLOSED
        
        # Statistics
        self.total_calls = 0
        self.successful_calls = 0
        self.failed_calls = 0
        
    def __call__(self, func: Callable) -> Callable:
        """Decorator for protecting functions with circuit breaker"""
        
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            if asyncio.iscoroutinefunction(func):
                return await self._call_async(func, *args, **kwargs)
            else:
                return self._call_sync(func, *args, **kwargs)
        
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            return self._call_sync(func, *args, **kwargs)
        
        return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper
    
    async def _call_async(self, func: Callable, *args, **kwargs):
        """Handle async function calls"""
        if not self.can_execute():
            raise CircuitBreakerOpenException(
                f"Circuit breaker '{self.name}' is OPEN"
            )
        
        self.total_calls += 1
        
        try:
            result = await func(*args, **kwargs)
            self.on_success()
            return result
        except self.expected_exception as e:
            self.on_failure()
            raise
        except Exception as e:
            self.on_failure()
            raise
    
    def _call_sync(self, func: Callable, *args, **kwargs):
        """Handle sync function calls"""
        if not self.can_execute():
            raise CircuitBreakerOpenException(
                f"Circuit breaker '{self.name}' is OPEN"
            )
        
        self.total_calls += 1
        
        try:
            result = func(*args, **kwargs)
            self.on_success()
            return result
        except self.expected_exception as e:
            self.on_failure()
            raise
        except Exception as e:
            self.on_failure()
            raise
    
    def can_execute(self) -> bool:
        """Check if the circuit allows execution"""
        if self.state == CircuitState.CLOSED:
            return True
        
        if self.state == CircuitState.OPEN:
            if self._should_attempt_reset():
                self.state = CircuitState.HALF_OPEN
                logger.info(f"Circuit breaker '{self.name}' entering HALF_OPEN state")
                return True
            return False
        
        # HALF_OPEN state - allow limited calls
        return True
    
    def on_success(self):
        """Called when a protected call succeeds"""
        self.successful_calls += 1
        
        if self.state == CircuitState.HALF_OPEN:
            # Reset to closed on first success in half-open state
            self.reset()
            logger.info(f"Circuit breaker '{self.name}' reset to CLOSED")
    
    def on_failure(self):
        """Called when a protected call fails"""
        self.failed_calls += 1
        self.failure_count += 1
        self.last_failure_time = datetime.utcnow()
        
        if self.state == CircuitState.HALF_OPEN:
            # Immediately reopen on failure in half-open state
            self.state = CircuitState.OPEN
            logger.warning(f"Circuit breaker '{self.name}' reopened from HALF_OPEN")
        elif self.failure_count >= self.failure_threshold:
            # Open circuit if threshold reached
            self.state = CircuitState.OPEN
            logger.warning(f"Circuit breaker '{self.name}' opened after {self.failure_count} failures")
    
    def reset(self):
        """Reset circuit breaker to closed state"""
        self.failure_count = 0
        self.last_failure_time = None
        self.state = CircuitState.CLOSED
    
    def _should_attempt_reset(self) -> bool:
        """Check if enough time has passed to attempt reset"""
        if self.last_failure_time is None:
            return True
        
        elapsed = datetime.utcnow() - self.last_failure_time
        return elapsed.total_seconds() >= self.recovery_timeout
    
    def get_stats(self) -> dict:
        """Get circuit breaker statistics"""
        success_rate = 0
        if self.total_calls > 0:
            success_rate = (self.successful_calls / self.total_calls) * 100
        
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self.failure_count,
            "failure_threshold": self.failure_threshold,
            "total_calls": self.total_calls,
            "successful_calls": self.successful_calls,
            "failed_calls": self.failed_calls,
            "success_rate": round(success_rate, 2),
            "last_failure_time": self.last_failure_time.isoformat() if self.last_failure_time else None,
            "recovery_timeout": self.recovery_timeout
        }

class CircuitBreakerOpenException(Exception):
    """Exception raised when circuit breaker is open"""
    pass

# Pre-configured circuit breakers for different services
ML_SERVICE_BREAKER = CircuitBreaker(
    failure_threshold=3,
    recovery_timeout=30,
    expected_exception=Exception,
    name="ML_Service"
)

DATABASE_BREAKER = CircuitBreaker(
    failure_threshold=5,
    recovery_timeout=60,
    expected_exception=Exception,
    name="Database"
)

EXTERNAL_API_BREAKER = CircuitBreaker(
    failure_threshold=3,
    recovery_timeout=120,
    expected_exception=Exception,
    name="External_API"
)

# Decorator shortcuts
def ml_service_circuit_breaker(func: Callable) -> Callable:
    """Circuit breaker for ML service calls"""
    return ML_SERVICE_BREAKER(func)

def database_circuit_breaker(func: Callable) -> Callable:
    """Circuit breaker for database calls"""
    return DATABASE_BREAKER(func)

def external_api_circuit_breaker(func: Callable) -> Callable:
    """Circuit breaker for external API calls"""
    return EXTERNAL_API_BREAKER(func)

# Circuit breaker manager for monitoring
class CircuitBreakerManager:
    """Manages multiple circuit breakers"""
    
    def __init__(self):
        self.breakers = {}
    
    def register(self, breaker: CircuitBreaker):
        """Register a circuit breaker"""
        self.breakers[breaker.name] = breaker
    
    def get_breaker(self, name: str) -> Optional[CircuitBreaker]:
        """Get a circuit breaker by name"""
        return self.breakers.get(name)
    
    def get_all_stats(self) -> dict:
        """Get statistics for all registered circuit breakers"""
        return {
            name: breaker.get_stats()
            for name, breaker in self.breakers.items()
        }
    
    def reset_all(self):
        """Reset all circuit breakers"""
        for breaker in self.breakers.values():
            breaker.reset()
        logger.info("All circuit breakers have been reset")

# Global circuit breaker manager
circuit_breaker_manager = CircuitBreakerManager()
circuit_breaker_manager.register(ML_SERVICE_BREAKER)
circuit_breaker_manager.register(DATABASE_BREAKER)
circuit_breaker_manager.register(EXTERNAL_API_BREAKER)
