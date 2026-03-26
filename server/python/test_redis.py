#!/usr/bin/env python
"""
Test Redis connection with TLS
"""
import sys
import os

# Add the parent directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from config import settings
    import redis
    
    print(f"Testing Redis connection...")
    print(f"REDIS_URL: {settings.REDIS_URL}")
    
    if not settings.REDIS_URL:
        print("❌ REDIS_URL not configured")
        sys.exit(1)
    
    # Configure TLS for Upstash Redis
    redis_client = redis.Redis.from_url(
        settings.REDIS_URL, 
        decode_responses=True,
        ssl_cert_reqs=None  # Disable cert verification for Upstash
    )
    
    # Test connection
    result = redis_client.ping()
    print(f"✅ Redis connected: {result}")
    
    # Test set/get
    redis_client.set("test_key", "test_value")
    value = redis_client.get("test_key")
    print(f"✅ Redis set/get test: {value}")
    
    # Clean up
    redis_client.delete("test_key")
    print("✅ Redis connection test successful")
    
except Exception as e:
    print(f"❌ Redis connection failed: {e}")
    sys.exit(1)
