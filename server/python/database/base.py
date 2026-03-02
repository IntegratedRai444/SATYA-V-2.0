"""
Database Access - DISABLED FOR PRODUCTION
Python service is now stateless - all DB operations handled by Node gateway
"""

import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

# Python service is stateless - no database access
# All database operations are handled by Node gateway for security and consistency

def get_supabase():
    """No database access - Python is stateless"""
    logger.warning("Database access disabled - Python service is stateless")
    raise NotImplementedError("Python service is stateless - use Node gateway for database operations")

def validate_supabase_connection() -> Dict[str, Any]:
    """No database validation - Python is stateless"""
    return {
        "status": "disabled",
        "message": "Database access disabled - Python service is stateless",
        "note": "All database operations handled by Node gateway"
    }

# Export placeholder for compatibility
__all__ = ['get_supabase', 'validate_supabase_connection']
