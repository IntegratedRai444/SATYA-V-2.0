"""
Analysis Routes - REAL ML MODELS ONLY
Direct integration with real detectors - no abstraction layers
"""

import logging
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter()

# Response models
class AnalysisResponse(BaseModel):
    success: bool
    authenticity: str
    confidence: float
    key_findings: list
    detailed_analysis: dict
    error: str = None
    processing_time: float = 0.0


# Import real detectors
image_detector = None
video_detector = None
audio_detector = None

def initialize_detectors():
    """Initialize real ML detectors."""
    global image_detector, video_detector, audio_detector
    
    try:
        # Import and initialize image detector
        from detector import EnhancedDeepfakeDetector
        image_detector = EnhancedDeepfakeDetector()
        logger.info("✅ Real image detector initialized")
    except Exception as e:
        logger.error(f"❌ Failed to initialize image detector: {e}")
        raise Exception(f"❌ CRITICAL: Cannot initialize image detector: {e}")
    
    try:
        # Import and initialize video detector
        from detectors.video_detector import VideoDetector
        video_detector = VideoDetector()
        logger.info("✅ Real video detector initialized")
    except Exception as e:
        logger.error(f"❌ Failed to initialize video detector: {e}")
        raise Exception(f"❌ CRITICAL: Cannot initialize video detector: {e}")
    
    try:
        # Import and initialize audio detector
        from detectors.audio_detector import AudioDetector
        audio_detector = AudioDetector()
        logger.info("✅ Real audio detector initialized")
    except Exception as e:
        logger.error(f"❌ Failed to initialize audio detector: {e}")
        raise Exception(f"❌ CRITICAL: Cannot initialize audio detector: {e}")


@router.post("/unified/image")
async def analyze_image_real(
    file: UploadFile = File(...),
    job_id: str = Form(...),
    user_id: str = Form(None)
):
    """
    Analyze image using ONLY real ML models.
    """
    start_time = time.time()
    
    try:
        # Validate file
        if not file.content_type.startswith('image/'):
            raise HTTPException(
                status_code=400,
                detail="Invalid file type. Expected image file."
            )
        
        # Validate detector is available
        if image_detector is None:
            raise HTTPException(
                status_code=503,
                detail="❌ CRITICAL: Image detector not initialized"
            )
        
        # Read file content
        content = await file.read()
        
        if not content:
            raise HTTPException(
                status_code=400,
                detail="Empty file provided"
            )
        
        logger.info(f"🔍 [IMAGE ANALYSIS] Starting real ML analysis for job: {job_id}")
        
        # Analyze with real ML models
        result = image_detector.analyze_image(content)
        
        if not result.get("success"):
            raise HTTPException(
                status_code=500,
                detail=f"❌ ML analysis failed: {result.get('error', 'Unknown error')}"
            )
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Standard response format
        response = {
            "success": True,
            "authenticity": result.get("authenticity"),
            "confidence": result.get("confidence"),
            "key_findings": result.get("key_findings", []),
            "detailed_analysis": result.get("detailed_analysis", {}),
            "processing_time": processing_time,
            "job_id": job_id,
            "model_info": {
                "detector_version": result.get("technical_details", {}).get("detector_version"),
                "analysis_method": result.get("technical_details", {}).get("analysis_type"),
                "device": result.get("detailed_analysis", {}).get("ai_model_analysis", {}).get("device"),
            }
        }
        
        logger.info(f"✅ [IMAGE ANALYSIS] Completed in {processing_time:.2f}s for job: {job_id}")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ [IMAGE ANALYSIS] Failed for job {job_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"❌ CRITICAL: Image analysis failed: {str(e)}"
        )


@router.post("/unified/video")
async def analyze_video_real(
    file: UploadFile = File(...),
    job_id: str = Form(...),
    user_id: str = Form(None)
):
    """
    Analyze video using ONLY real ML models.
    """
    start_time = time.time()
    
    try:
        # Validate file
        if not file.content_type.startswith('video/'):
            raise HTTPException(
                status_code=400,
                detail="Invalid file type. Expected video file."
            )
        
        # Validate detector is available
        if video_detector is None:
            raise HTTPException(
                status_code=503,
                detail="❌ CRITICAL: Video detector not initialized"
            )
        
        # Read file content
        content = await file.read()
        
        if not content:
            raise HTTPException(
                status_code=400,
                detail="Empty file provided"
            )
        
        logger.info(f"🔍 [VIDEO ANALYSIS] Starting real ML analysis for job: {job_id}")
        
        # Analyze with real ML models
        result = video_detector.analyze_video(content)
        
        if not result.get("success"):
            raise HTTPException(
                status_code=500,
                detail=f"❌ ML analysis failed: {result.get('error', 'Unknown error')}"
            )
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Standard response format
        response = {
            "success": True,
            "authenticity": result.get("authenticity"),
            "confidence": result.get("confidence"),
            "key_findings": result.get("key_findings", []),
            "detailed_analysis": result.get("detailed_analysis", {}),
            "processing_time": processing_time,
            "job_id": job_id,
            "model_info": {
                "detector_version": result.get("technical_details", {}).get("detector_version"),
                "analysis_method": result.get("technical_details", {}).get("analysis_type"),
                "frames_analyzed": result.get("technical_details", {}).get("frames_analyzed"),
            }
        }
        
        logger.info(f"✅ [VIDEO ANALYSIS] Completed in {processing_time:.2f}s for job: {job_id}")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ [VIDEO ANALYSIS] Failed for job {job_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"❌ CRITICAL: Video analysis failed: {str(e)}"
        )


@router.post("/unified/audio")
async def analyze_audio_real(
    file: UploadFile = File(...),
    job_id: str = Form(...),
    user_id: str = Form(None)
):
    """
    Analyze audio using ONLY real ML models.
    """
    start_time = time.time()
    
    try:
        # Validate file
        if not file.content_type.startswith('audio/'):
            raise HTTPException(
                status_code=400,
                detail="Invalid file type. Expected audio file."
            )
        
        # Validate detector is available
        if audio_detector is None:
            raise HTTPException(
                status_code=503,
                detail="❌ CRITICAL: Audio detector not initialized"
            )
        
        # Read file content
        content = await file.read()
        
        if not content:
            raise HTTPException(
                status_code=400,
                detail="Empty file provided"
            )
        
        logger.info(f"🔍 [AUDIO ANALYSIS] Starting real ML analysis for job: {job_id}")
        
        # Analyze with real ML models
        result = audio_detector.analyze_audio(content)
        
        if not result.get("success"):
            raise HTTPException(
                status_code=500,
                detail=f"❌ ML analysis failed: {result.get('error', 'Unknown error')}"
            )
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Standard response format
        response = {
            "success": True,
            "authenticity": result.get("authenticity"),
            "confidence": result.get("confidence"),
            "key_findings": result.get("key_findings", []),
            "detailed_analysis": result.get("detailed_analysis", {}),
            "processing_time": processing_time,
            "job_id": job_id,
            "model_info": {
                "detector_version": result.get("technical_details", {}).get("detector_version"),
                "analysis_method": result.get("technical_details", {}).get("analysis_type"),
                "model_used": result.get("technical_details", {}).get("model_used"),
                "device": result.get("technical_details", {}).get("device"),
            }
        }
        
        logger.info(f"✅ [AUDIO ANALYSIS] Completed in {processing_time:.2f}s for job: {job_id}")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ [AUDIO ANALYSIS] Failed for job {job_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"❌ CRITICAL: Audio analysis failed: {str(e)}"
        )


@router.get("/health/detectors")
async def get_detector_health():
    """Get health status of all detectors."""
    try:
        health_status = {
            "service": "SatyaAI ML Detectors",
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "detectors": {}
        }
        
        # Image detector status
        if image_detector:
            try:
                image_status = image_detector.get_model_status()
                health_status["detectors"]["image"] = {
                    "status": "healthy" if image_status.get("total_models_found", 0) > 0 else "unhealthy",
                    "models_found": image_status.get("total_models_found", 0),
                    "face_detection": image_status.get("face_detection_available", False),
                    "device": image_status.get("device"),
                }
            except Exception as e:
                health_status["detectors"]["image"] = {
                    "status": "error",
                    "error": str(e)
                }
        else:
            health_status["detectors"]["image"] = {
                "status": "not_initialized"
            }
        
        # Video detector status
        if video_detector:
            try:
                video_status = video_detector.get_model_status()
                health_status["detectors"]["video"] = {
                    "status": "healthy" if video_status.get("opencv_available") else "unhealthy",
                    "opencv_available": video_status.get("opencv_available"),
                    "frame_extraction": video_status.get("frame_extraction_capable"),
                }
            except Exception as e:
                health_status["detectors"]["video"] = {
                    "status": "error",
                    "error": str(e)
                }
        else:
            health_status["detectors"]["video"] = {
                "status": "not_initialized"
            }
        
        # Audio detector status
        if audio_detector:
            try:
                audio_status = audio_detector.get_model_status()
                health_status["detectors"]["audio"] = {
                    "status": "healthy" if audio_status.get("model_loaded") else "unhealthy",
                    "model_loaded": audio_status.get("model_loaded"),
                    "processor_loaded": audio_status.get("processor_loaded"),
                    "device": audio_status.get("device"),
                }
            except Exception as e:
                health_status["detectors"]["audio"] = {
                    "status": "error",
                    "error": str(e)
                }
        else:
            health_status["detectors"]["audio"] = {
                "status": "not_initialized"
            }
        
        # Overall status
        all_healthy = all(
            d.get("status") == "healthy" 
            for d in health_status["detectors"].values()
        )
        health_status["status"] = "healthy" if all_healthy else "degraded"
        
        return health_status
        
    except Exception as e:
        logger.error(f"❌ Health check failed: {e}")
        return {
            "service": "SatyaAI ML Detectors",
            "status": "error",
            "timestamp": datetime.utcnow().isoformat(),
            "error": str(e)
        }


# Initialize detectors on module import
try:
    initialize_detectors()
    logger.info("✅ All real ML detectors initialized successfully")
except Exception as e:
    logger.error(f"❌ Failed to initialize detectors: {e}")
    # Don't raise here - let the service start but mark as unhealthy
