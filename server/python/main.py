#!/usr/bin/env python3
"""
Main entry point for Python ML Service
This file serves as the main application launcher that imports and runs main_api.py
"""

import uvicorn
import sys
import os

def main() -> None:
    """Main entry point for the application"""
    try:
        # Add current directory to Python path
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        
        # Import the main application from main_api.py
        from main_api import app
        
        # Configuration
        host = os.getenv("PYTHON_HOST", "0.0.0.0")
        port = int(os.getenv("PYTHON_PORT", 8000))
        reload = os.getenv("PYTHON_RELOAD", "true").lower() == "true"
        log_level = os.getenv("PYTHON_LOG_LEVEL", "info")
        
        print(f"Starting Python ML Service on {host}:{port}")
        print(f"Reload: {reload}, Log Level: {log_level}")
        print(f"Using main_api.py application")
        
        # Run the application using the imported app from main_api.py
        uvicorn.run(
            app,
            host=host,
            port=port,
            reload=reload,
            log_level=log_level
        )
        
    except Exception as e:
        print(f"Failed to start Python ML Service: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
