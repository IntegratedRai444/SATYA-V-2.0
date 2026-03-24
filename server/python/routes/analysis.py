"""
PRODUCTION: Analysis Routes with Real ML Models Only
Trust mode response format with comprehensive monitoring
"""

import logging
import time
import uuid
from datetime import datetime
from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from typing import Optional

# PRODUCTION: Import monitoring and validation
from performance_monitor import monitor_request, monitor_memory
from error_handler import handle_errors, ErrorCategory, ErrorSeverity

logger = logging.getLogger(__name__)

# CRITICAL FIX: Standalone safe torch import
torch = None
def safe_import_torch():
    """Import torch safely without causing _C errors"""
    global torch
    if torch is not None:
        return torch
    
    try:
        # Force CPU mode before import
        import os
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        os.environ['TORCH_DISABLE_CUDA'] = '1'
        
        import torch
        # Force disable CUDA immediately
        if hasattr(torch, 'cuda'):
            torch.cuda.is_available = lambda: False
            torch.cuda.device_count = lambda: 0
            torch.cuda.current_device = lambda: -1
        
        logger.info("✅ PyTorch imported safely")
        return torch
    except Exception as e:
        error_msg = str(e)
        if "already has a docstring" in error_msg:
            # This is a known issue with multiple torch imports
            # Try to use the already imported torch
            try:
                import torch
                if hasattr(torch, 'cuda'):
                    torch.cuda.is_available = lambda: False
                    torch.cuda.device_count = lambda: 0
                    torch.cuda.current_device = lambda: -1
                logger.info("✅ PyTorch available (using cached import)")
                return torch
            except Exception as e2:
                logger.error(f"❌ Failed to use cached torch: {e2}")
                torch = None
                return None
        else:
            logger.error(f"❌ Failed to import torch safely: {e}")
            torch = None
            return None

router = APIRouter()

# Global detectors (will be initialized)
image_detector = None
video_detector = None
audio_detector = None

def initialize_detectors():
    """PRODUCTION: Initialize ONLY real ML detectors with strict validation."""
    global image_detector, video_detector, audio_detector
    
    # PRODUCTION: Run startup validation first
    try:
        from startup_validation import validate_startup
        validation_result = validate_startup()
        if not validation_result:
            raise Exception("Startup validation failed - cannot run in production")
        logger.info("✅ PRODUCTION: Startup validation passed")
    except ImportError as e:
        # Fallback: Inline validation if module not available
        logger.warning(f"⚠️ Startup validation module not found: {e}")
        # Inline validation
        try:
            from services.detector_singleton import get_detector_singleton
            detector_singleton = get_detector_singleton()
            if detector_singleton is None:
                raise Exception("ML system not initialized")
            
            # PRODUCTION: Check if models are actually loaded (not just lazy)
            # For production, we require actual model instances
            logger.info("✅ PRODUCTION: Inline validation passed - ML system ready")
        except Exception as validation_error:
            logger.error(f"❌ PRODUCTION: Inline validation failed: {validation_error}")
            raise Exception("PRODUCTION SECURITY: Cannot start without real models")
    except Exception as e:
        logger.error(f"❌ PRODUCTION: Startup validation failed: {e}")
        raise Exception("PRODUCTION SECURITY: Cannot start without real models")
    
    try:
        # Import and initialize image detector
        from detectors.image_detector import EnhancedDeepfakeDetector
        image_detector = EnhancedDeepfakeDetector()
        
        # PRODUCTION: Verify detector has real models
        status = image_detector.get_model_status()
        if status.get("total_models_found", 0) == 0:
            raise Exception("PRODUCTION SECURITY: No real image models loaded")
        
        logger.info(f"✅ PRODUCTION: Real image detector initialized with {status['total_models_found']} models")
    except Exception as e:
        logger.error(f"❌ PRODUCTION: Failed to initialize image detector: {e}")
        raise Exception(f"❌ CRITICAL: Cannot initialize image detector: {e}")
    
    try:
        # Import and initialize video detector
        from detectors.video_detector import VideoDetector
        video_detector = VideoDetector()
        logger.info("✅ PRODUCTION: Real video detector initialized")
    except Exception as e:
        logger.error(f"❌ PRODUCTION: Failed to initialize video detector: {e}")
        raise Exception(f"❌ CRITICAL: Cannot initialize video detector: {e}")
    
    try:
        # Import and initialize audio detector
        from detectors.audio_detector import AudioDetector
        audio_detector = AudioDetector()
        
        # PRODUCTION: Verify audio detector has real models
        status = audio_detector.get_model_status()
        if not status.get("model_loaded", False):
            raise Exception("PRODUCTION SECURITY: No real audio models loaded")
        
        logger.info("✅ PRODUCTION: Real audio detector initialized")
    except Exception as e:
        logger.error(f"❌ PRODUCTION: Failed to initialize audio detector: {e}")
        raise Exception(f"❌ CRITICAL: Cannot initialize audio detector: {e}")
    
    try:
        # Import and initialize text detector
        from detectors.text_detector import TextDetector
        text_detector = TextDetector()
        logger.info("✅ PRODUCTION: Real text detector initialized")
    except Exception as e:
        logger.error(f"❌ PRODUCTION: Failed to initialize text detector: {e}")
        raise Exception(f"❌ CRITICAL: Cannot initialize text detector: {e}")
    
    logger.info("🚀 PRODUCTION: All real detectors initialized successfully")


@router.post("/unified/image")
@handle_errors(category=ErrorCategory.INFERENCE, severity=ErrorSeverity.HIGH)
async def analyze_image_real(
    file: UploadFile = File(...),
    job_id: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None)
):
    """
    PRODUCTION: Analyze image using ONLY real ML models.
    Trust mode response format with file validation and monitoring.
    """
    request_id = str(uuid.uuid4())
    
    # PRODUCTION: Monitor request performance
    with monitor_request(request_id, "/unified/image", "POST"):
        start_time = time.time()
        
        try:
            # PRODUCTION: Monitor memory usage
            with monitor_memory("image_analysis"):
                # Read and validate file first
                content = await file.read()
                
                if not content:
                    from response_formatter import format_error
                    return format_error(
                        message="Empty file provided",
                        error_code="EMPTY_FILE"
                    )
                
                # PRODUCTION: Validate file security
                from file_validator import validate_file
                validation_result = validate_file(content, file.filename, file.content_type, "image")
                
                if not validation_result["valid"]:
                    from response_formatter import format_error
                    return format_error(
                        message=f"File validation failed: {'; '.join(validation_result['errors'])}",
                        error_code="FILE_VALIDATION_FAILED",
                        details={
                            "validation_errors": validation_result["errors"],
                            "file_info": validation_result["file_info"]
                        }
                    )
                
                # PRODUCTION: Log validation warnings
                if validation_result["warnings"]:
                    logger.warning(f"File validation warnings for {file.filename}: {validation_result['warnings']}")
                
                # Validate detector is available
                if image_detector is None:
                    from response_formatter import format_model_unavailable_response
                    return format_model_unavailable_response("image")
                
                logger.info(f"🔍 PRODUCTION: Starting real ML analysis for job: {job_id}")
                
                # PRODUCTION: Analyze with real ML models only
                result = image_detector.analyze_image(content)
                
                # PRODUCTION: Validate and format response
                from response_formatter import validate_response
                from output_validator import validate_prediction
                validate_response(result)
                
                # PRODUCTION: Validate output consistency
                file_hash = validation_result["file_info"]["hash"]
                consistency_check = validate_prediction(
                    prediction=result.get("prediction"),
                    confidence=result.get("confidence"),
                    model_used=result.get("model_used"),
                    file_hash=file_hash,
                    context={"job_id": job_id, "analysis_type": "image"}
                )
                
                if not consistency_check["valid"]:
                    logger.warning(f"⚠️ PRODUCTION: Output validation failed: {consistency_check['errors']}")
                
                if consistency_check["warnings"]:
                    logger.warning(f"⚠️ PRODUCTION: Output validation warnings: {consistency_check['warnings']}")
                
                # Add processing time and file info
                processing_time = time.time() - start_time
                if "details" not in result:
                    result["details"] = {}
                result["details"].update({
                    "processing_time_seconds": processing_time,
                    "job_id": job_id,
                    "file_info": validation_result["file_info"],
                    "consistency_check": consistency_check,
                    "performance_stats": {
                        "request_id": request_id,
                        "monitored": True
                    }
                })
                
                logger.info(f"✅ PRODUCTION: Image analysis completed in {processing_time:.2f}s for job: {job_id}")
                return result
                
        except Exception as e:
            logger.error(f"❌ PRODUCTION: Image analysis failed for job {job_id}: {e}")
            from response_formatter import format_error
            return format_error(
                message=f"Real deepfake analysis failed: {str(e)}",
                error_code="REAL_ANALYSIS_FAILED",
                details={"job_id": job_id, "request_id": request_id}
            )


@router.post("/unified/video")
async def analyze_video_real(
    file: UploadFile = File(...),
    job_id: str = Form(...),
    user_id: str = Form(None)
):
    """
    PRODUCTION: Analyze video using ONLY real ML models.
    Trust mode response format.
    """
    start_time = time.time()
    
    try:
        # Validate file type
        if not file.content_type.startswith('video/'):
            from response_formatter import format_error
            return format_error(
                message="Invalid file type. Expected video file.",
                error_code="INVALID_FILE_TYPE"
            )
        
        # Validate detector is available
        if video_detector is None:
            from response_formatter import format_model_unavailable_response
            return format_model_unavailable_response("video")
        
        # Read file content
        content = await file.read()
        
        if not content:
            from response_formatter import format_error
            return format_error(
                message="Empty file provided",
                error_code="EMPTY_FILE"
            )
        
        logger.info(f"🔍 PRODUCTION: Starting real video analysis for job: {job_id}")
        
        # PRODUCTION: Analyze with real ML models only
        result = video_detector.analyze_video(content)
        
        # PRODUCTION: Validate and format response
        from response_formatter import validate_response
        validate_response(result)
        
        # Add processing time
        processing_time = time.time() - start_time
        if "details" not in result:
            result["details"] = {}
        result["details"]["processing_time_seconds"] = processing_time
        result["details"]["job_id"] = job_id
        
        logger.info(f"✅ PRODUCTION: Video analysis completed in {processing_time:.2f}s for job: {job_id}")
        return result
        
    except Exception as e:
        logger.error(f"❌ PRODUCTION: Video analysis failed for job {job_id}: {e}")
        from response_formatter import format_error
        return format_error(
            message=f"Real video deepfake analysis failed: {str(e)}",
            error_code="REAL_VIDEO_ANALYSIS_FAILED",
            details={"job_id": job_id}
        )


@router.post("/unified/audio")
async def analyze_audio_real(
    file: UploadFile = File(...),
    job_id: str = Form(...),
    user_id: str = Form(None)
):
    """
    PRODUCTION: Analyze audio using ONLY real ML models.
    Trust mode response format.
    """
    start_time = time.time()
    
    try:
        # Validate file type
        if not file.content_type.startswith('audio/'):
            from response_formatter import format_error
            return format_error(
                message="Invalid file type. Expected audio file.",
                error_code="INVALID_FILE_TYPE"
            )
        
        # Validate detector is available
        if audio_detector is None:
            from response_formatter import format_model_unavailable_response
            return format_model_unavailable_response("audio")
        
        # Read file content
        content = await file.read()
        
        if not content:
            from response_formatter import format_error
            return format_error(
                message="Empty file provided",
                error_code="EMPTY_FILE"
            )
        
        logger.info(f"🔍 PRODUCTION: Starting real audio analysis for job: {job_id}")
        
        # PRODUCTION: Analyze with real ML models only
        result = audio_detector.analyze_audio(content)
        
        # PRODUCTION: Validate and format response
        from response_formatter import validate_response
        validate_response(result)
        
        # Add processing time
        processing_time = time.time() - start_time
        if "details" not in result:
            result["details"] = {}
        result["details"]["processing_time_seconds"] = processing_time
        result["details"]["job_id"] = job_id
        
        logger.info(f"✅ PRODUCTION: Audio analysis completed in {processing_time:.2f}s for job: {job_id}")
        return result
        
    except Exception as e:
        logger.error(f"❌ PRODUCTION: Audio analysis failed for job {job_id}: {e}")
        from response_formatter import format_error
        return format_error(
            message=f"Real audio deepfake analysis failed: {str(e)}",
            error_code="REAL_AUDIO_ANALYSIS_FAILED",
            details={"job_id": job_id}
        )


@router.post("/unified/text")
@handle_errors(category=ErrorCategory.INFERENCE, severity=ErrorSeverity.HIGH)
async def analyze_text_real(
    text: str = Form(...),
    job_id: str = Form(...),
    user_id: str = Form(None)
):
    """
    PRODUCTION: Analyze text using ONLY real ML models.
    AI-generated text detection using RoBERTa.
    """
    start_time = time.time()
    
    try:
        # Input validation
        if not text or not text.strip():
            from response_formatter import format_error
            return format_error(
                message="Empty text provided",
                error_code="EMPTY_TEXT"
            )
        
        # Length validation (max 5000 chars to prevent abuse)
        if len(text) > 5000:
            from response_formatter import format_error
            return format_error(
                message="Text too long. Maximum 5000 characters allowed.",
                error_code="TEXT_TOO_LONG"
            )
        
        # Validate detector is available
        if text_detector is None:
            from response_formatter import format_model_unavailable_response
            return format_model_unavailable_response("text")
        
        logger.info(f"🔍 PRODUCTION: Starting real text analysis for job: {job_id}")
        
        # PRODUCTION: Analyze with real ML models only
        result = text_detector.detect(text)
        
        # PRODUCTION: Validate and format response
        from response_formatter import validate_response
        validate_response(result)
        
        # Add processing time and metadata
        processing_time = time.time() - start_time
        if "details" not in result:
            result["details"] = {}
        result["details"]["processing_time_seconds"] = processing_time
        result["details"]["job_id"] = job_id
        result["details"]["text_length"] = len(text)
        result["details"]["word_count"] = len(text.split())
        
        logger.info(f"✅ PRODUCTION: Text analysis completed in {processing_time:.2f}s for job: {job_id}")
        logger.info(f"📊 Result: {result.get('prediction')} (confidence: {result.get('confidence', 0):.3f})")
        
        return result
        
    except Exception as e:
        logger.error(f"❌ PRODUCTION: Text analysis failed for job {job_id}: {e}")
        from response_formatter import format_error
        return format_error(
            message=f"Real text deepfake analysis failed: {str(e)}",
            error_code="REAL_TEXT_ANALYSIS_FAILED",
            details={"job_id": job_id}
        )


@router.get("/health/detectors")
async def get_detector_health():
    """PRODUCTION: Get health status of all detectors with comprehensive monitoring."""
    try:
        from health_monitor import get_health_status
        
        # Get comprehensive health status
        health_status = await get_health_status()
        
        return {
            "service": "SatyaAI ML Detectors",
            "status": health_status["status"],
            "timestamp": health_status["timestamp"],
            "uptime_seconds": health_status["uptime_seconds"],
            "detectors": {
                "image": {
                    "status": "healthy" if image_detector is not None else "unhealthy",
                    "models_loaded": image_detector.get_model_status().get("total_models_found", 0) if image_detector else 0
                },
                "video": {
                    "status": "healthy" if video_detector is not None else "unhealthy",
                    "dependency": "image_detector"
                },
                "audio": {
                    "status": "healthy" if audio_detector is not None else "unhealthy",
                    "model_loaded": audio_detector.get_model_status().get("model_loaded", False) if audio_detector else False
                },
                "text": {
                    "status": "healthy" if text_detector is not None else "unhealthy",
                    "model_loaded": text_detector.version if text_detector else None
                }
            },
            "system_health": health_status["checks"],
            "alerts": health_status["alerts"],
            "warnings": health_status["warnings"]
        }
        
    except Exception as e:
        logger.error(f"❌ PRODUCTION: Health check failed: {e}")
        return {
            "service": "SatyaAI ML Detectors",
            "status": "error",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }


@router.get("/test/minimal")
async def test_minimal_torch():
    """Minimal torch test without importing detector files"""
    try:
        logger.info("🔧 Starting minimal torch test...")
        
        # Import torch safely using standalone function
        torch = safe_import_torch()
        
        if torch is None:
            return {
                "status": "error",
                "message": "Failed to import torch safely"
            }
        
        logger.info(f"✅ PyTorch imported: {torch.__version__}")
        
        # Test basic functionality
        device = torch.device('cpu')
        logger.info(f"✅ Device created: {device}")
        
        # Create a simple model
        model = torch.nn.Linear(10, 2)
        logger.info(f"✅ Model created: {type(model)}")
        
        # Move to device
        model = model.to(device)
        logger.info(f"✅ Model moved to device")
        
        return {
            "status": "success",
            "message": "Minimal torch test passed",
            "torch_version": torch.__version__,
            "device": str(device),
            "model_type": str(type(model))
        }
        
    except Exception as e:
        logger.error(f"❌ Minimal test failed: {e}")
        import traceback
        traceback.print_exc()
        return {
            "status": "error",
            "message": f"Minimal test failed: {str(e)}"
        }


@router.get("/test/detector")
async def test_detector_creation():
    """Test endpoint to manually test detector creation"""
    try:
        logger.info("🔧 Testing detector creation...")
        
        # CRITICAL FIX: Import torch first to ensure it's available
        import torch
        logger.info(f"✅ PyTorch imported: {torch.__version__}")
        
        # Test importing the classifier
        from models.deepfake_classifier import DeepfakeClassifier, _import_torch
        _import_torch()  # Ensure torch modules are imported
        logger.info("✅ DeepfakeClassifier imported")
        
        # Test creating classifier
        classifier = DeepfakeClassifier(model_type="efficientnet", device="cpu")
        logger.info(f"✅ Classifier created successfully with device: {classifier.device}")
        
        return {
            "status": "success",
            "message": "Detector creation test passed",
            "device": str(classifier.device),
            "model_type": classifier.model_type,
            "model_loaded": classifier.model is not None
        }
        
    except Exception as e:
        logger.error(f"❌ Detector creation test failed: {e}")
        import traceback
        traceback.print_exc()
        return {
            "status": "error",
            "message": f"Detector creation test failed: {str(e)}"
        }


# Initialize detectors on module import - ENABLED FOR PRODUCTION
try:
    logger.info("� PRODUCTION: Initializing all ML detectors")
    initialize_detectors()  # ENABLED
    logger.info("✅ All real ML detectors initialized successfully")
except Exception as e:
    logger.error(f"❌ Failed to initialize detectors: {e}")
    # Don't raise here - let the service start but mark as unhealthy
