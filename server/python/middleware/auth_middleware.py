"""
Authentication Middleware - Validates Bearer token from Node gateway
Python service validates internal API key for security
"""

import os
import logging
from fastapi import HTTPException, Header
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

# Expected API key from environment - REQUIRED, no default
INTERNAL_API_KEY = os.getenv('INTERNAL_API_KEY')

if not INTERNAL_API_KEY:
    raise RuntimeError(
        'INTERNAL_API_KEY environment variable is required for Python service authentication. '
        'Set it to a strong random value matching the Node.js gateway configuration.'
    )

def get_current_user(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    """Validate Bearer token from Node gateway"""
    if not authorization:
        logger.error("❌ No authorization header provided")
        raise HTTPException(
            status_code=401, 
            detail="Authorization header required"
        )
    
    # Expected format: "Bearer <token>"
    if not authorization.startswith("Bearer "):
        logger.error("❌ Invalid authorization format")
        raise HTTPException(
            status_code=401, 
            detail="Invalid authorization format. Expected: 'Bearer <token>'"
        )
    
    token = authorization.split(" ")[1]
    
    # Validate token
    if token != INTERNAL_API_KEY:
        logger.error(f"❌ Invalid token provided: {token[:10]}...")
        raise HTTPException(
            status_code=401, 
            detail="Invalid authentication token"
        )
    
    logger.debug("✅ Authentication validated successfully")
    return {"id": "authenticated", "email": "node-gateway@ml.service"}

# Export for compatibility
__all__ = ['get_current_user']
