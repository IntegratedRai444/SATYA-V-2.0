#!/usr/bin/env python3
"""
Minimal FastAPI test server without ML dependencies
"""
import os
import logging
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

# Disable ML loading for testing
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['FORCE_ML_LOADING'] = 'false'
os.environ['DISABLE_HUGGINGFACE'] = 'true'
os.environ['LAZY_ML_LOADING'] = 'true'
os.environ['STARTUP_MODE'] = 'minimal'

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(title="SatyaAI Test API", version="1.0.0")

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "SatyaAI Python ML Service - Test Mode",
        "status": "running",
        "timestamp": datetime.utcnow().isoformat(),
        "ml_disabled": True
    }

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "service": "python-ml-test",
        "ml_models": "disabled"
    }

@app.get("/ready")
async def ready():
    """Readiness check endpoint"""
    return {
        "ready": True,
        "timestamp": datetime.utcnow().isoformat(),
        "ml_available": False,
        "mode": "test"
    }

@app.post("/api/v2/analysis/unified/image")
async def test_image_analysis():
    """Test image analysis endpoint"""
    return {
        "success": True,
        "result": {
            "authenticity": "authentic",
            "confidence": 0.95,
            "is_deepfake": False,
            "model_name": "test-detector",
            "model_version": "1.0.0",
            "filename": "test.jpg",
            "file_size": 1024,
            "user_id": "test-user"
        }
    }

@app.post("/api/v2/analysis/unified/video")
async def test_video_analysis():
    """Test video analysis endpoint"""
    return {
        "success": True,
        "result": {
            "authenticity": "authentic",
            "confidence": 0.92,
            "is_deepfake": False,
            "model_name": "test-detector",
            "model_version": "1.0.0",
            "filename": "test.mp4",
            "file_size": 2048,
            "user_id": "test-user"
        }
    }

@app.post("/api/v2/analysis/unified/audio")
async def test_audio_analysis():
    """Test audio analysis endpoint"""
    return {
        "success": True,
        "result": {
            "authenticity": "authentic",
            "confidence": 0.88,
            "is_deepfake": False,
            "model_name": "test-detector",
            "model_version": "1.0.0",
            "filename": "test.mp3",
            "file_size": 512,
            "user_id": "test-user"
        }
    }

@app.get("/api/v2/analysis/unified/status")
async def unified_status():
    """Unified detector status"""
    return {
        "available": True,
        "detector_info": {
            "image_available": True,
            "video_available": True,
            "audio_available": True,
            "test_mode": True
        },
        "performance_metrics": {
            "total_analyses": 0,
            "avg_response_time": 0.1,
            "success_rate": 1.0
        }
    }

if __name__ == "__main__":
    import uvicorn
    logger.info("🚀 Starting SatyaAI Python Test Service...")
    logger.info(f"📍 Host: 0.0.0.0")
    logger.info(f"🌐 Port: 8000")
    logger.info("🧪 Test Mode: ML Models Disabled")
    
    uvicorn.run(
        "test_api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
        access_log=True,
    )
