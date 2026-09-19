import hashlib
import json
import logging
import time
from datetime import datetime, timedelta
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from fastapi import HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.middleware.base import (BaseHTTPMiddleware,
                                       RequestResponseEndpoint)
from starlette.requests import Request as StarletteRequest
from starlette.responses import Response

logger = logging.getLogger(__name__)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    In-memory rate limiting middleware with per-IP and per-route tracking.
    """

    def __init__(
        self,
        app,
        default_rate_limit: str = "100/minute",
        rate_limits: Optional[Dict[str, str]] = None,
        block_duration: int = 300,
        enabled: bool = True,
        **kwargs
    ):
        super().__init__(app)
        self.enabled = enabled
        self.block_duration = block_duration
        self.rate_limits = rate_limits or {}
        self.default_limit, self.default_period = self._parse_rate_limit(
            default_rate_limit
        )
        self._request_timestamps: Dict[str, List[float]] = {}
        logger.info("✅ In-memory rate limiting initialized")

    async def dispatch(
        self, request: StarletteRequest, call_next: RequestResponseEndpoint
    ) -> Response:
        if not self.enabled:
            return await call_next(request)

        # Skip rate limiting for certain paths
        path = request.url.path
        if any(
            path.startswith(p)
            for p in [
                "/health",
                "/metrics",
                "/api/v2/health",
                "/api/v2/docs",
                "/api/v2/redoc",
                "/api/v2/openapi.json",
            ]
        ):
            return await call_next(request)

        # Get client identifier (IP + user agent for better accuracy)
        client_ip = self._get_client_ip(request)
        user_agent = request.headers.get("user-agent", "")
        client_id = self._generate_fingerprint(
            client_ip, user_agent, path, request.method
        )

        # Get rate limit for this endpoint or use default
        rate_limit = self._get_rate_limit_for_path(path, request.method)
        limit, period = self._parse_rate_limit(rate_limit)

        # Check rate limit
        is_blocked, retry_after = await self._check_rate_limit(
            client_id=client_id, limit=limit, period=period
        )

        if is_blocked:
            response = JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "status": "error",
                    "code": "rate_limit_exceeded",
                    "message": "Too many requests. Please try again later.",
                    "retry_after": retry_after,
                },
            )
            response.headers["Retry-After"] = str(retry_after)
            return response

        # Process the request
        response = await call_next(request)

        # Add rate limit headers
        remaining, reset = await self._get_rate_limit_info(client_id, limit, period)

        response.headers["X-RateLimit-Limit"] = str(limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Reset"] = str(reset)

        return response

    def _get_client_ip(self, request: StarletteRequest) -> str:
        """Get client IP address from request headers"""
        x_forwarded_for = request.headers.get("X-Forwarded-For")
        if x_forwarded_for:
            return x_forwarded_for.split(",")[0].strip()

        x_real_ip = request.headers.get("X-Real-IP")
        if x_real_ip:
            return x_real_ip

        if request.client and request.client.host:
            return request.client.host

        return "unknown"

    def _generate_fingerprint(
        self, ip: str, user_agent: str, path: str, method: str
    ) -> str:
        """Generate a unique fingerprint for rate limiting"""
        key = f"{ip}:{user_agent}:{path}:{method}"
        return hashlib.sha256(key.encode()).hexdigest()

    def _get_rate_limit_for_path(self, path: str, method: str) -> str:
        """Get rate limit for a specific path and method"""
        if path in self.rate_limits:
            return self.rate_limits[path]

        method_limit = f"{method}:{path}"
        if method_limit in self.rate_limits:
            return self.rate_limits[method_limit]

        for prefix, limit in self.rate_limits.items():
            if path.startswith(prefix):
                return limit

        return f"{self.default_limit}/{self.default_period}second"

    async def _check_rate_limit(
        self, client_id: str, limit: int, period: int
    ) -> Tuple[bool, int]:
        """Check if the request exceeds the rate limit in memory"""
        current_time = time.time()
        window_start = current_time - period

        if client_id not in self._request_timestamps:
            self._request_timestamps[client_id] = []

        # Clean timestamps outside current window
        self._request_timestamps[client_id] = [
            ts for ts in self._request_timestamps[client_id] if ts > window_start
        ]

        if len(self._request_timestamps[client_id]) >= limit:
            oldest_ts = self._request_timestamps[client_id][0]
            retry_after = int(max(1, (oldest_ts + period) - current_time))
            return True, retry_after

        self._request_timestamps[client_id].append(current_time)
        return False, 0

    async def _get_rate_limit_info(
        self, client_id: str, limit: int, period: int
    ) -> Tuple[int, int]:
        """Get remaining requests and reset time"""
        current_time = time.time()
        window_start = current_time - period

        if client_id not in self._request_timestamps:
            return limit, int(current_time + period)

        timestamps = [
            ts for ts in self._request_timestamps[client_id] if ts > window_start
        ]

        count = len(timestamps)
        reset_at = (timestamps[0] + period) if timestamps else (current_time + period)
        return max(0, limit - count), int(reset_at)

    def _parse_rate_limit(self, rate_limit: str) -> Tuple[int, int]:
        """Parse rate limit string (e.g., '100/minute' -> (100, 60))"""
        try:
            limit, period = rate_limit.split("/")
            limit = int(limit)

            if period.startswith("second"):
                period_seconds = 1
            elif period.startswith("minute"):
                period_seconds = 60
            elif period.startswith("hour"):
                period_seconds = 3600
            elif period.startswith("day"):
                period_seconds = 86400
            else:
                period_seconds = int(period) if period.isdigit() else 60

            return limit, period_seconds

        except Exception as e:
            logger.warning(f"Invalid rate limit format: {rate_limit}. Using default.")
            return self.default_limit, self.default_period


class RateLimiter:
    """Simple in-memory rate limiter."""
    def __init__(self, requests=100, window=60):
        self.requests = requests
        self.window = window
        self.history: Dict[str, List[float]] = {}

    def is_allowed(self, key: str = "default") -> bool:
        now = time.time()
        window_start = now - self.window
        if key not in self.history:
            self.history[key] = []
        self.history[key] = [ts for ts in self.history[key] if ts > window_start]
        if len(self.history[key]) >= self.requests:
            return False
        self.history[key].append(now)
        return True


# Global rate limiter instance
rate_limiter = RateLimitMiddleware(
    app=None,
    default_rate_limit="100/minute",
    rate_limits={"/api/v2/upload": "5/minute", "/api/v2/retrieve": "60/minute"}
)

AUDIO_UPLOAD_LIMITER = RateLimiter(requests=5, window=60)
AUDIO_RETRIEVE_LIMITER = RateLimiter(requests=60, window=60)

# Backward compatibility alias
RateLimiterMiddleware = RateLimitMiddleware
