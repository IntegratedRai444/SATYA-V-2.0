import logging
import os
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

try:
    import asyncpg
    from sqlalchemy import create_engine, text
    from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
    from sqlalchemy.orm import sessionmaker
    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False
    logger.warning("⚠️ SQLAlchemy or asyncpg not installed - running database service in mock/memory mode")

class DatabaseManager:
    """Database connection manager for Python service"""
    
    def __init__(self):
        self.database_url = os.getenv('SUPABASE_URL') or os.getenv('DATABASE_URL')
        if not self.database_url:
            logger.warning('ℹ️ DATABASE_URL / SUPABASE_URL not configured - running in local detached mode')
        self.engine = None
        self.async_engine = None
        self.session_factory = None
        
    async def initialize(self):
        """Initialize database connections with enhanced timeout settings"""
        if not SQLALCHEMY_AVAILABLE:
            logger.info("ℹ️ Database manager skipped - SQLAlchemy not installed")
            return False
        if not self.database_url:
            logger.info("ℹ️ Database manager skipped - No database URL configured")
            return False
        try:
            # Create async engine with optimized settings
            self.async_engine = create_async_engine(
                self.database_url.replace('postgresql://', 'postgresql+asyncpg://'),
                echo=False,
                pool_pre_ping=True,
                pool_recycle=300,
                pool_size=10,
                max_overflow=20,
                pool_timeout=60,  # Increased from 30 to 60 seconds for better reliability
                connect_args={
                    "command_timeout": 60,  # Command timeout increased to 60 seconds
                    "server_settings": {
                        "application_name": "satyai_ml_service",
                        "jit": "off"  # Disable JIT for faster simple queries
                    }
                }
            )
            
            # Create session factory
            self.session_factory = sessionmaker(
                self.async_engine, class_=AsyncSession, expire_on_commit=False
            )
            
            # Test connection with timeout
            async with self.async_engine.begin() as conn:
                await conn.execute(text("SELECT 1"))
                
            logger.info("✅ Database service initialized successfully with enhanced timeout settings")
            return True
            
        except Exception as e:
            logger.error(f"❌ Database service initialization failed: {e}")
            return False
    
    async def health_check(self) -> Dict[str, Any]:
        """Check database health"""
        try:
            async with self.async_engine.begin() as conn:
                result = await conn.execute(text("SELECT 1 as health"))
                row = result.fetchone()
                return {
                    "healthy": True,
                    "database_connected": True,
                    "test_query": row[0] if row else None
                }
        except Exception as e:
            return {
                "healthy": False,
                "database_connected": False,
                "error": str(e)
            }
    
    async def test_connection(self):
        """Test database connection"""
        try:
            if self.async_engine:
                async with self.async_engine.begin() as conn:
                    await conn.execute(text("SELECT 1"))
                return {"healthy": True, "database_connected": True}
            else:
                return {"healthy": False, "database_connected": False, "error": "Database not initialized"}
        except Exception as e:
            return {
                "healthy": False,
                "database_connected": False,
                "error": str(e)
            }
    
    async def close(self):
        """Close database connections"""
        if self.async_engine:
            await self.async_engine.dispose()
            logger.info("Database connections closed")

# Global instance
database_manager = DatabaseManager()

def get_db_manager():
    """Get the global database manager instance"""
    return database_manager
