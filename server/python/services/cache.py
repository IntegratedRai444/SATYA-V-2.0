"""
Cache Manager Service
In-Memory caching with TTL support for analysis results and sessions
"""

import fnmatch
import logging
import time
from datetime import timedelta
from typing import Any, Dict, Optional, Tuple, Union

logger = logging.getLogger(__name__)


class CacheManager:
    """
    High-performance in-memory cache manager with TTL support.
    """

    def __init__(self, default_ttl: int = 3600, **kwargs):
        """Initialize in-memory cache manager"""
        self.default_ttl = default_ttl
        self._store: Dict[str, Tuple[Any, float]] = {}  # key -> (value, expire_timestamp)
        self.enabled = True
        logger.info("✅ In-memory cache manager initialized")

    def _is_expired(self, key: str) -> bool:
        """Check if a key is expired and clean it up if so"""
        if key not in self._store:
            return True
        _, expire_at = self._store[key]
        if expire_at > 0 and time.time() > expire_at:
            del self._store[key]
            return True
        return False

    def get(self, key: str) -> Optional[Any]:
        """Get value from cache"""
        if not self.enabled:
            return None

        try:
            if self._is_expired(key):
                return None
            value, _ = self._store[key]
            return value
        except Exception as e:
            logger.error(f"Cache get error: {e}")
            return None

    def set(self, key: str, value: Any, expire: Union[int, timedelta] = 3600) -> bool:
        """Set value in cache with TTL"""
        if not self.enabled:
            return False

        try:
            if isinstance(expire, timedelta):
                ttl_seconds = int(expire.total_seconds())
            else:
                ttl_seconds = int(expire)

            expire_at = time.time() + ttl_seconds if ttl_seconds > 0 else 0
            self._store[key] = (value, expire_at)
            return True
        except Exception as e:
            logger.error(f"Cache set error: {e}")
            return False

    def delete(self, key: str) -> bool:
        """Delete value from cache"""
        if not self.enabled:
            return False

        try:
            if key in self._store:
                del self._store[key]
                return True
            return False
        except Exception as e:
            logger.error(f"Cache delete error: {e}")
            return False

    def exists(self, key: str) -> bool:
        """Check if key exists and is not expired"""
        if not self.enabled:
            return False

        try:
            return not self._is_expired(key)
        except Exception as e:
            logger.error(f"Cache exists error: {e}")
            return False

    def clear_pattern(self, pattern: str) -> int:
        """Clear keys matching glob pattern"""
        if not self.enabled:
            return 0

        try:
            matched_keys = [k for k in self._store.keys() if fnmatch.fnmatch(k, pattern)]
            count = 0
            for k in matched_keys:
                if k in self._store:
                    del self._store[k]
                    count += 1
            return count
        except Exception as e:
            logger.error(f"Cache clear error: {e}")
            return 0

    def clear_all(self) -> None:
        """Clear all entries in the cache"""
        self._store.clear()


# Singleton instance
_cache_manager = None


def get_cache_manager() -> CacheManager:
    """Get or create cache manager instance"""
    global _cache_manager
    if _cache_manager is None:
        _cache_manager = CacheManager()
    return _cache_manager
