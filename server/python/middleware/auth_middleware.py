"""
Authentication Middleware - DISABLED
Python service is now stateless - auth handled by Node gateway only.
"""

import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

# Python service is stateless - no auth validation
# All authentication handled by Node gateway for security and consistency

def get_current_user() -> Dict[str, Any]:
    """No auth validation - Python is stateless"""
    logger.warning("Auth validation disabled - Python service is stateless")
    return {"id": "stateless", "email": "stateless@ml.service"}

# Export placeholder for compatibility
__all__ = ['get_current_user']
