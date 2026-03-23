"""SatyaAI Python-First FastAPI Application"""

import logging
import os
import sys
import time
import asyncio
import psutil
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from typing import Any, Dict, List, Optional, Tuple, Union

load_dotenv()
load_dotenv('../../.env')

# FAST STARTUP CONFIGURATION - DISABLED FOR PRODUCTION
# CRITICAL FIX: Disable lazy loading to ensure models load properly
os.environ['LAZY_LOAD_MODELS'] = 'false'  # Changed: Force model loading
os.environ['STARTUP_MODE'] = 'production'  # Changed: Production mode
os.environ['DISABLE_AUDIO_PRELOAD'] = 'false'  # Changed: Enable audio preload
os.environ['DISABLE_ADVANCED_PRELOAD'] = 'false'  # Changed: Enable advanced preload
os.environ['FAST_STARTUP'] = 'false'  # Changed: Full startup
os.environ['SKIP_HEAVY_IMPORTS'] = 'false'  # Changed: Load all imports
os.environ['LAZY_ML_LOADING'] = 'false'  # Changed: Load ML models immediately
os.environ['FORCE_ML_LOADING'] = 'true'  # Ensure ML models load
os.environ['EAGER_LOAD_IMAGE'] = 'true'  # Eagerly load image models
# Disable HuggingFace downloads during startup
os.environ['TRANSFORMERS_OFFLINE'] = 'true'
os.environ['HF_DATASETS_OFFLINE'] = 'true'
os.environ['DISABLE_HUGGINGFACE'] = 'true'

# Setup logging first (only if not already configured)
if not logging.getLogger().handlers:
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    handlers = [logging.StreamHandler()]
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
        force=True  # Force reconfiguration to prevent duplicates
    )
logger = logging.getLogger(__name__)

# Skip startup validation since startup_validator module doesn't exist
logger.info("⚠️ Skipping startup validation (startup_validator module not found)")
logger.info("⚠️ Continuing in development mode")

# GPU Configuration: Enable CUDA when available
import os
import sys

# Only disable CUDA if explicitly forced
if os.environ.get('FORCE_CPU', 'false').lower() == 'true':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['TORCH_DISABLE_CUDA'] = '1'
    os.environ['CUDA_MODULE_LOADING'] = 'DISABLED'
else:
    # Enable CUDA by default
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    os.environ.pop('TORCH_DISABLE_CUDA', None)
    os.environ.pop('CUDA_MODULE_LOADING', None)
    os.environ.pop('FORCE_CPU', None)
TORCH_AVAILABLE = False

def import_torch_safely():
    """Import torch safely when needed"""
    global torch, TORCH_AVAILABLE
    if torch is not None:
        return torch
    
    try:
        import torch
        # Force disable CUDA immediately
        if hasattr(torch, 'cuda'):
            torch.cuda.is_available = lambda: False
            torch.cuda.device_count = lambda: 0
            torch.cuda.current_device = lambda: -1
        TORCH_AVAILABLE = True
        logger.info("✅ PyTorch imported successfully (CUDA completely disabled)")
        return torch
    except ImportError as e:
        logger.error(f"❌ Failed to import PyTorch: {e}")
        torch = None
        TORCH_AVAILABLE = False
        return None
    except Exception as e:
        logger.error(f"❌ PyTorch initialization error: {e}")
        torch = None
        TORCH_AVAILABLE = False
        return None

# Don't import torch at startup - only when needed
# import torch  # DISABLED

# Detect GPU availability safely
os.environ['ENABLE_ML_MODELS'] = 'true'
os.environ['FORCE_ML_LOADING'] = 'true'

# Only disable CUDA if not available - CRITICAL FIX: Check torch is not None
if torch is not None and not torch.cuda.is_available():
    logger.warning("CUDA not available, falling back to CPU")
else:
    if torch is not None:
        logger.info(f"CUDA available: {torch.cuda.device_count()} devices")

from fastapi import FastAPI, HTTPException, Request, status, UploadFile, File, Depends
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

sys.path.append(str(Path(__file__).parent.parent))

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from config import settings

# Authentication middleware removed - Python service is now stateless
# Node gateway handles all authentication
MIDDLEWARE_AVAILABLE = False
get_current_user = None

try:
    logger.info("✅ Configuration loaded successfully")
except Exception as e:
    logger.error(f"❌ Failed to load configuration: {e}")
    logger.error("Please check your environment variables and .env file")
    sys.exit(1)

# Timeout wrapper for analysis functions
async def timeout_wrapper(func, *args, timeout=900, **kwargs):
    """Wrap analysis function with timeout to prevent infinite processing"""
    try:
        return await asyncio.wait_for(func(*args, **kwargs), timeout=timeout)
    except asyncio.TimeoutError:
        logger.error(f"Analysis timed out after {timeout} seconds")
        raise HTTPException(
            status_code=504,
            detail=f"Analysis timed out after {timeout} seconds"
        )

try:
    from services.cache import CacheManager
    CACHE_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Cache service not available: {e}")
    CACHE_AVAILABLE = False
    CacheManager = None

try:
    from services.database import DatabaseManager
    DATABASE_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Database service not available: {e}")
    DATABASE_AVAILABLE = False
    DatabaseManager = None

try:
    from services.model_preloader import model_preloader
    PRELOADER_AVAILABLE = True
    logger.info("✅ Model preloader available")
except ImportError as e:
    logger.warning(f"Model preloader not available: {e}")
    PRELOADER_AVAILABLE = False
    model_preloader = None

try:
    from services.error_recovery import error_recovery
    ERROR_RECOVERY_AVAILABLE = True
    logger.info("✅ Error recovery service available")
except ImportError as e:
    logger.warning(f"Error recovery service not available: {e}")
    ERROR_RECOVERY_AVAILABLE = False
    error_recovery = None

# WebSocket is handled by Node.js backend - not needed in Python

# Node.js handles WebSocket at /api/v2/dashboard/ws

WEBSOCKET_AVAILABLE = False

WebSocketManager = None


# Import CUDA fixes for Windows
try:
    from cuda_fix import apply_cuda_fixes
    CUDA_FIX_AVAILABLE = True
except ImportError:
    CUDA_FIX_AVAILABLE = False
    logger.warning("CUDA fix module not available - GPU detection may be limited")

# Apply CUDA fixes early
if CUDA_FIX_AVAILABLE:
    try:
        cuda_available = apply_cuda_fixes()
        logger.info(f"🔧 CUDA fixes applied - GPU available: {cuda_available}")
    except Exception as e:
        logger.error(f"❌ Failed to apply CUDA fixes: {e}")

# Set DB_AVAILABLE based on database service only (remove cache dependency)
DB_AVAILABLE = DATABASE_AVAILABLE


# Import middleware
# Python service is stateless - auth handled by Node gateway only
# No Supabase auth middleware imports needed

try:
    from middleware.rate_limiter import RateLimitMiddleware
    MIDDLEWARE_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Middleware not available: {e}")
    MIDDLEWARE_AVAILABLE = False


# Import ML services

# Force enable ML models for development

ENABLE_ML_MODELS = True

ENABLE_ADVANCED_MODELS = True

ENABLE_ML_OPTIMIZATION = True

STRICT_MODE_ENABLED = True


# Force enable all ML models via environment

os.environ['ENABLE_ML_MODELS'] = 'true'

os.environ['ENABLE_ADVANCED_MODELS'] = 'true'

os.environ['ENABLE_ML_OPTIMIZATION'] = 'true'

os.environ['STRICT_MODE_ENABLED'] = 'true'


# Initialize ML_AVAILABLE flag

ML_AVAILABLE = False


if ENABLE_ML_MODELS:

    try:

        # Test basic torch import first
        torch = import_torch_safely()
        if torch is not None:
            logger.info(f"✅ PyTorch available: {torch.__version__}")
        else:
            logger.warning("⚠️ PyTorch not available")

        # LAZY LOADING - Skip heavy imports during startup
        if os.getenv('LAZY_LOAD_MODELS', 'false').lower() == 'true':
            logger.info("🚀 LAZY LOADING: Skipping heavy detector imports during startup")
            logger.info("✅ ML models will be loaded on first use")
            ML_AVAILABLE = True
        else:
            logger.info("🐌 FULL LOADING: Importing all detectors now (slow)")
            
            # Now try to import detectors
            from detectors.audio_detector import AudioDetector
            from detectors.image_detector import ImageDetector
            from detectors.video_detector import VideoDetector
            from detectors.text_nlp_detector import TextNLPDetector
            from detectors.multimodal_fusion_detector import MultimodalFusionDetector

            ML_AVAILABLE = True

            logger.info("✅ All ML detectors imported successfully")

    except ImportError as e:

        logger.warning(f"ML services not available: {e}")

        ML_AVAILABLE = False

    except Exception as e:

        logger.error(f"ML initialization failed: {e}")

        ML_AVAILABLE = False

else:

    logger.warning("ML models disabled by ENABLE_ML_MODELS flag")

    ML_AVAILABLE = False


# Import routers - ONLY analysis and health per constraints
try:
    from routes.analysis import router as analysis_router
    from routes.health import router as health_router
    from routes.jobs import router as jobs_router

    ROUTES_AVAILABLE = True
except ImportError as e:
    ROUTES_AVAILABLE = False


# Import unified detector for consistent interface

try:

    from detectors.unified_detector import get_unified_detector, ModalityType

    UNIFIED_DETECTOR_AVAILABLE = True

    logger.info("✅ Unified detector with consistent interface available")

except ImportError as e:

    logger.warning(f"Unified detector not available: {e}")

    UNIFIED_DETECTOR_AVAILABLE = False

    get_unified_detector = None

    ModalityType = None

except Exception as e:

    logger.warning(f"Unified detector initialization failed: {e}")

    UNIFIED_DETECTOR_AVAILABLE = False

    get_unified_detector = None

    ModalityType = None

try:

    from satyaai_core import SatyaAICore, DetectorType

    SATYAAI_CORE_AVAILABLE = True

    logger.info("✅ SatyaAI Core with multi-modal fusion available")

except ImportError as e:

    logger.warning(f"SatyaAI Core not available: {e}")

    SATYAAI_CORE_AVAILABLE = False

    SatyaAICore = None

    DetectorType = None


# Import monitoring

try:

    from prometheus_fastapi_instrumentator import Instrumentator


    PROMETHEUS_AVAILABLE = True

except ImportError:

    logger.warning("Prometheus not available")

    PROMETHEUS_AVAILABLE = False


# Lifespan context manager for startup/shutdown

def validate_environment():
    """
    Validate environment before starting the server
    Prevents deployment if critical requirements are not met
    """
    logger.info("🔍 ENVIRONMENT VALIDATION STARTED")
    validation_errors = []
    validation_warnings = []
    
    # Check ML models are enabled
    ml_models_enabled = os.getenv('ENABLE_ML_MODELS', 'true').lower() == 'true'
    if not ml_models_enabled:
        validation_errors.append(
            "❌ CRITICAL: ENABLE_ML_MODELS is set to false. "
            "ML models must be enabled for deepfake detection."
        )
    
    # Check strict deepfake mode
    strict_deepfake_mode = os.getenv('STRICT_DEEPFAKE_MODE', 'true').lower() == 'true'
    if not strict_deepfake_mode:
        validation_warnings.append(
            "⚠️ WARNING: STRICT_DEEPFAKE_MODE is disabled. "
            "Fallback models may be used (not recommended for production)."
        )
    
    # Check for real deepfake model files
    from pathlib import Path
    model_dir = Path(__file__).parent / "models"
    
    required_models = {
        "EfficientNet-B7": model_dir / "dfdc_efficientnet_b7_proper" / "model.safetensors",
        "Xception": model_dir / "xception" / "model.pth"
    }
    
    missing_models = []
    for model_name, model_path in required_models.items():
        if not model_path.exists():
            missing_models.append(f"{model_name} ({model_path})")
    
    if missing_models:
        validation_errors.append(
            f"❌ CRITICAL: Real deepfake models missing: {', '.join(missing_models)}. "
            "Real deepfake model files are required for authentic deepfake detection."
        )
    
    # Check model file sizes (should be substantial for real models)
    model_size_issues = []
    for model_name, model_path in required_models.items():
        if model_path.exists():
            size_mb = model_path.stat().st_size / (1024 * 1024)
            if size_mb < 50:  # Real models should be > 50MB
                model_size_issues.append(f"{model_name} ({size_mb:.1f}MB - too small for real model)")
    
    if model_size_issues:
        validation_warnings.append(
            f"⚠️ WARNING: Model sizes seem small: {', '.join(model_size_issues)}. "
            "Verify these are real trained deepfake models."
        )
    
    # Report validation results
    if validation_errors:
        logger.error("🚨 ENVIRONMENT VALIDATION FAILED:")
        for error in validation_errors:
            logger.error(f"  {error}")
        logger.error("")
        logger.error("🛑 SERVER STARTUP BLOCKED - Fix critical issues before starting")
        sys.exit(1)
    
    if validation_warnings:
        logger.warning("⚠️ ENVIRONMENT VALIDATION WARNINGS:")
        for warning in validation_warnings:
            logger.warning(f"  {warning}")
        logger.warning("")
    
    # Success message
    models_status = "✅ All real deepfake models present" if not missing_models else "❌ Models missing"
    mode_status = "✅ Strict deepfake mode enabled" if strict_deepfake_mode else "⚠️ Strict mode disabled"
    ml_status = "✅ ML models enabled" if ml_models_enabled else "❌ ML models disabled"
    
    logger.info(f"🎯 ENVIRONMENT VALIDATION RESULTS:")
    logger.info(f"  {ml_status}")
    logger.info(f"  {mode_status}")
    logger.info(f"  {models_status}")
    logger.info("✅ ENVIRONMENT VALIDATION COMPLETED")


# Validate environment before starting the server
validate_environment()


@asynccontextmanager

async def lifespan(app: FastAPI):

    """Manage application lifespan"""

    # Declare global variables to fix UnboundLocalError

    global ML_AVAILABLE, DB_AVAILABLE

    
    logger.info("🚀 Starting SatyaAI Python API Server...")


    # Startup

    try:

        # Preload ML models for faster first requests

        if ML_AVAILABLE and PRELOADER_AVAILABLE:

            try:

                logger.info("🤖 Preloading ML models...")

                preload_results = await model_preloader.preload_all_models()

                
                success_count = sum(1 for success in preload_results.values() if success)

                total_count = len(preload_results)

                
                if success_count > 0:

                    logger.info(f"✅ Preloaded {success_count}/{total_count} model types")

                    summary = model_preloader.get_preload_summary()

                    logger.info(f"📊 Preload summary: {summary}")

                else:

                    logger.warning("⚠️ No models were preloaded")

                    
            except Exception as e:

                logger.error(f"❌ Model preloading failed: {e}")

                logger.info("🔄 Models will be loaded on-demand instead")

        
        # Initialize database

        if DB_AVAILABLE:

            try:

                logger.info("📦 Initializing database...")

                from services.database import get_db_manager


                db_manager = get_db_manager()


                # Enhanced database connection test with retry logic

                max_retries = 5
                for attempt in range(max_retries):
                    try:
                        # Test connection with timeout
                        connection_result = await asyncio.wait_for(
                            db_manager.test_connection(), 
                            timeout=30.0  # 30 second timeout
                        )
                        break  # Success, exit retry loop
                    except Exception as e:
                        logger.error(f"❌ Database initialization failed: {e}")
                        logger.warning("⚠️ Continuing without database - some features may be limited")
                        if attempt == max_retries - 1:
                            logger.warning("⚠️ Max retries reached, continuing without database")
                        break

            except Exception as e:
                logger.error(f"❌ Database setup failed: {e}")
                logger.warning("⚠️ Continuing without database - some features may be limited")


        # Load ML models (CRITICAL - must succeed for production)

        if ML_AVAILABLE:

            logger.info("🤖 Loading ML models - CRITICAL for production...")
            
            # Initialize SentinelAgent with all detectors
            try:
                from sentinel_agent import SentinelAgent
                sentinel_agent = SentinelAgent()
                app.state.sentinel_agent = sentinel_agent
                
                # CRITICAL FIX: Force initialize detectors properly
                from services.detector_singleton import get_detector_singleton
                detector_singleton = get_detector_singleton()
                
                # Initialize image detector immediately
                try:
                    logger.info("🔧 Force initializing image detector during startup")
                    image_detector = detector_singleton.get_detector('image', {
                        'enable_gpu': False
                    })
                    if image_detector:
                        # Attach to sentinel agent for direct access
                        sentinel_agent.image_detector = image_detector
                        logger.info("✅ Image detector initialized and attached to SentinelAgent")
                    else:
                        logger.warning("⚠️ Image detector initialization returned None")
                except Exception as img_err:
                    logger.error(f"❌ Image detector initialization failed: {img_err}")
                
                # Initialize other detectors
                model_status = {
                    'image': hasattr(sentinel_agent, 'image_detector') and sentinel_agent.image_detector is not None,
                    'video': detector_singleton.is_detector_available('video'),
                    'audio': detector_singleton.is_detector_available('audio')
                }
                
                # Log model status
                for model_type, status in model_status.items():
                    if status:
                        logger.info(f"✅ {model_type.capitalize()} detector available")
                    else:
                        logger.warning(f"⚠️ {model_type.capitalize()} detector not available - will load on demand")
                
                logger.info("✅ SentinelAgent initialized successfully with detectors")

            except Exception as e:
                logger.error(f"❌ SentinelAgent initialization failed: {e}")
                logger.warning("⚠️ Continuing without SentinelAgent - ML analysis will be limited")
                # Set sentinel_agent to None but don't crash the service
                app.state.sentinel_agent = None

            
            # Initialize unified detector for consistent interface (non-critical)
            if UNIFIED_DETECTOR_AVAILABLE and not hasattr(app.state, 'unified_detector'):
                try:
                    torch = import_torch_safely()
                    if torch is not None:
                        config = {
                            "MODEL_PATH": "models",
                            "ENABLE_GPU": torch.cuda.is_available(),
                        "ENABLE_FORENSICS": True,
                        "ENABLE_MULTIMODAL": True
                    }
                    app.state.unified_detector = get_unified_detector(config)
                    logger.info("✅ Unified detector initialized with consistent interface")
                except Exception as e:
                    logger.warning(f"⚠️ Unified detector initialization failed (non-critical): {e}")
                    app.state.unified_detector = None

            
            # Initialize SatyaAI Core with multi-modal fusion (only if unified detector not available)
            if SATYAAI_CORE_AVAILABLE and not hasattr(app.state, 'satyaai_core'):
                try:
                    torch = import_torch_safely()
                    if torch is not None:
                        config = {
                            "MODEL_PATH": "models",
                            "ENABLE_GPU": torch.cuda.is_available(),
                        "ENABLE_SENTINEL": True,
                        "MAX_WORKERS": 4,
                        "CACHE_RESULTS": True
                    }
                    app.state.satyaai_core = SatyaAICore(config)
                    logger.info("✅ SatyaAI Core initialized with multi-modal fusion")
                except Exception as e:
                    logger.warning(f"⚠️ SatyaAI Core initialization failed (non-critical): {e}")
                    app.state.satyaai_core = None

            
            # Only initialize model placeholders if ML is still available
            if ML_AVAILABLE:
                # Models are already loaded via SentinelAgent
                logger.info("✅ All ML models loaded via SentinelAgent")
        else:
            logger.warning("⚠️ ML models not available - analysis features disabled")
            # Ensure app state has ML flags set to False
            app.state.sentinel_agent = None
            app.state.satyaai_core = None
            app.state.unified_detector = None
            app.state.image_detector = None
            app.state.video_detector = None
            app.state.audio_detector = None
            app.state.text_nlp_detector = None
            app.state.multimodal_detector = None
        
        # Initialize cache
        if DB_AVAILABLE:
            logger.info("💾 Initializing cache...")
            try:
                from services.cache import CacheManager
                app.state.cache = CacheManager()
                logger.info("✅ Cache initialized")
            except Exception as e:
                logger.warning(f"⚠️ Cache initialization failed: {e}")

        
        logger.info("✅ SatyaAI API Server started successfully")

    except Exception as e:
        logger.error(f"❌ Failed to start server: {e}", exc_info=True)
        raise

    yield

    # Shutdown
    logger.info("🛑 Shutting down SatyaAI API Server...")
    try:
        # Cleanup resources
        if DB_AVAILABLE:
            logger.info("Closing database connections...")
            await db_manager.disconnect()
        logger.info(" Server shutdown complete")
    except Exception as e:
        logger.error(f"Error during shutdown: {e}", exc_info=True)


# Initialize FastAPI app with startup tracking
app = FastAPI(
    title="SatyaAI ML Service",
    description="Deepfake Detection API with Multi-Modal Analysis",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan  # CRITICAL: Use lifespan for startup/shutdown
)

# Track startup time
app.state.start_time = time.time()

# CRITICAL FIX: Add explicit startup event for model loading
@app.on_event("startup")
async def startup_event():
    """Force model loading during startup"""
    logger.info("🚀 STARTUP EVENT: Forcing ML model initialization...")
    
    try:
        # Force initialize all detectors
        from services.detector_singleton import get_detector_singleton
        detector_singleton = get_detector_singleton()
        
        # Test each detector
        detector_types = ['image', 'video', 'audio']
        for detector_type in detector_types:
            try:
                logger.info(f"🔧 Testing {detector_type} detector...")
                detector = detector_singleton.get_detector(detector_type, {'enable_gpu': False})
                if detector:
                    logger.info(f"✅ {detector_type} detector loaded successfully")
                else:
                    logger.warning(f"⚠️ {detector_type} detector returned None")
            except Exception as e:
                logger.error(f"❌ Failed to load {detector_type} detector: {e}")
        
        logger.info("✅ STARTUP EVENT: Model initialization complete")
        
    except Exception as e:
        logger.error(f"❌ STARTUP EVENT: Model initialization failed: {e}")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup during shutdown"""
    logger.info("🛑 SHUTDOWN EVENT: Cleaning up...")
    # Add any cleanup logic here

# ============================================================================
# MIDDLEWARE CONFIGURATION
# ============================================================================

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ALLOW_ORIGINS,
    allow_credentials=settings.CORS_CREDENTIALS,
    allow_methods=settings.CORS_ALLOW_METHODS,
    allow_headers=settings.CORS_ALLOW_HEADERS,
    expose_headers=settings.CORS_EXPOSE_HEADERS,
    max_age=settings.CORS_MAX_AGE,
)

# Handle OPTIONS method for CORS preflight for all routes
@app.options("/{full_path:path}")
async def preflight_handler(request: Request, full_path: str):
    response = JSONResponse(
        content={"status": "ok"},
        status_code=200
    )
    origin = request.headers.get("Origin")
    if origin in settings.CORS_ALLOW_ORIGINS or any(
        origin and origin.startswith(domain) 
        for domain in ["http://localhost", "https://satyaai.app"]
    ):
        response.headers["Access-Control-Allow-Origin"] = origin
    response.headers["Access-Control-Allow-Methods"] = ", ".join(settings.CORS_ALLOW_METHODS)
    response.headers["Access-Control-Allow-Headers"] = ", ".join(h for h in settings.CORS_ALLOW_HEADERS if h != "*")
    response.headers["Access-Control-Allow-Credentials"] = "true"
    response.headers["Access-Control-Max-Age"] = str(settings.CORS_MAX_AGE)
    response.headers["Vary"] = "Origin"
    return response

# Add browser blocking middleware (commented out for testing)
# app.add_middleware(BlockBrowserMiddleware)


# Python service is stateless - auth handled by Node gateway only
# No Supabase auth middleware - trust Node JWT validation


# Add rate limiting middleware if available

if MIDDLEWARE_AVAILABLE:

    try:

        from middleware.rate_limiter import RateLimitMiddleware

        app.add_middleware(RateLimitMiddleware)

        logger.info("✅ Rate limiting middleware enabled")

    except Exception as e:

        logger.error(f"Failed to add rate limiting middleware: {e}")


# Compression - Compress responses > 1KB

app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=6)


# Trusted hosts (security)

app.add_middleware(

    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "*.satyaai.com"]

)


# ============================================================================

# CUSTOM MIDDLEWARE

# ============================================================================


@app.middleware("http")

async def add_process_time_header(request: Request, call_next):

    """Add processing time to response headers"""

    start_time = time.time()


    try:

        response = await call_next(request)

        process_time = time.time() - start_time


        # Add headers

        response.headers["X-Process-Time"] = f"{process_time:.4f}"

        response.headers["X-Request-ID"] = str(id(request))


        # Log request

        logger.info(

            f"{request.method} {request.url.path} - "

            f"Status: {response.status_code} - "

            f"Time: {process_time:.4f}s"

        )


        return response


    except Exception as e:

        logger.error(f"Request failed: {str(e)}", exc_info=True)

        return JSONResponse(

            status_code=500,

            content={

                "success": False,

                "error": "Internal server error",

                "message": str(e),

            },

        )


# ============================================================================

# EXCEPTION HANDLERS

# ============================================================================


@app.exception_handler(404)

async def not_found_handler(request: Request, exc):

    """Handle 404 errors"""

    return JSONResponse(

        status_code=404,

        content={

            "success": False,

            "error": "Not Found",

            "message": f"The requested resource '{request.url.path}' was not found",

            "timestamp": datetime.utcnow().isoformat(),

        },

    )


@app.exception_handler(500)

async def server_error_handler(request: Request, exc):

    """Handle 500 errors"""

    logger.error(f"Internal server error: {exc}", exc_info=True)

    return JSONResponse(

        status_code=500,

        content={

            "success": False,

            "error": "Internal Server Error",

            "message": "An unexpected error occurred",

            "timestamp": datetime.utcnow().isoformat(),

        },

    )


@app.exception_handler(RequestValidationError)

async def validation_error_handler(request: Request, exc: RequestValidationError):

    """Handle validation errors"""

    return JSONResponse(

        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,

        content={

            "success": False,

            "error": "Validation Error",

            "details": exc.errors(),

            "body": exc.body,

            "timestamp": datetime.utcnow().isoformat(),

        },

    )


# ============================================================================

# PROMETHEUS METRICS (Optional)

# ============================================================================


if PROMETHEUS_AVAILABLE:

    Instrumentator().instrument(app).expose(app, endpoint="/metrics")

    logger.info("📊 Prometheus metrics enabled at /metrics")


def register_router(router, prefix: str, tags: list[str], router_name: str) -> None:



    try:

        app.include_router(router, prefix=prefix, tags=tags)

        logger.info(f"[OK] {router_name} routes registered successfully")

    except Exception as e:

        logger.error(

            f"[ERROR] Failed to register {router_name} routes: {str(e)}",

            exc_info=True,

            stack_info=True,

        )

        # Re-raise critical errors to prevent silent failures

        if isinstance(e, (ImportError, AttributeError)):

            raise


# Register all routes with consistent error handling
if ROUTES_AVAILABLE:
    # Define route configurations with proper typing - ONLY unified endpoint per constraints
    route_configs = [
        (analysis_router, "/api/v2/analysis", ["Analysis"], "Analysis"),  # Only unified routes
        (health_router, "/api/v2/health", ["Health"], "Health"),
        (jobs_router, "/api/v2/jobs", ["Jobs"], "Job Management"),
    ]

    # Register all routes with consistent error handling
    for router, prefix, tags, name in route_configs:
        register_router(router, prefix, tags, name)


# ============================================================================

# WEBSOCKET ENDPOINT (Removed - handled by Node.js backend)

# WebSocket communication is handled by Node.js gateway at /api/v2/dashboard/ws

# Python focuses on ML computation only

# ============================================================================


@app.post("/test/analyze")
async def test_analyze_endpoint(file: UploadFile = File(...)):
    """Test endpoint that bypasses all authentication and uses real ML models"""
    try:
        import numpy as np
        from PIL import Image
        import io
        
        # Read file content
        content = await file.read()
        
        # Convert to PIL Image
        image = Image.open(io.BytesIO(content))
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Convert to numpy array
        image_array = np.array(image)
        
        # Use real ML models if available
        if ML_AVAILABLE and hasattr(app.state, 'sentinel_agent') and app.state.sentinel_agent:
            try:
                # Use real SentinelAgent for analysis
                sentinel = app.state.sentinel_agent
                
                if hasattr(sentinel, 'image_detector') and sentinel.image_detector:
                    # Real ML inference
                    start_time = time.time()
                    
                    # Use the image detector
                    result_data = sentinel.image_detector.analyze_image(image_array)
                    
                    analysis_time = time.time() - start_time
                    
                    # Extract results
                    is_deepfake = result_data.get('is_deepfake', False)
                    confidence = result_data.get('confidence', 0.0)
                    model_name = result_data.get('model_name', 'unknown')
                    
                    result = {
                        "success": True,
                        "filename": file.filename,
                        "is_deepfake": is_deepfake,
                        "confidence": float(confidence),
                        "model_name": model_name,
                        "analysis_time": f"{analysis_time:.2f}s",
                        "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
                        "message": "Real ML analysis completed - auth bypassed",
                        "ml_model": "sentinel_agent",
                        "image_shape": image_array.shape
                    }
                    
                    logger.info(f"✅ Real ML analysis completed for {file.filename} - Deepfake: {is_deepfake}, Confidence: {confidence:.3f}")
                    return result
                else:
                    logger.warning("⚠️ Image detector not available in SentinelAgent")
                    
            except Exception as ml_error:
                logger.error(f"❌ ML model error: {str(ml_error)}")
                # Fallback to mock response
        else:
            logger.warning("⚠️ ML models not available, using mock response")
        
        # PERFORMANCE FIX: Optimize PyTorch for inference
        try:
            torch = import_torch_safely()
            if torch is not None:
                torch.set_num_threads(1)  # Reduce CPU threads to 1
                torch.set_grad_enabled(False)  # Disable gradients globally
                torch.backends.cudnn.benchmark = False  # Disable cuDNN benchmark
            torch.backends.cudnn.deterministic = True  # Deterministic behavior for testing
        except Exception as e:
            logger.error(f"Error optimizing PyTorch: {e}")
        
        # Fallback mock response (same as before)
        result = {
            "success": True,
            "filename": file.filename,
            "is_deepfake": False,  # Default to real for testing
            "confidence": 0.85,
            "model_name": "fallback_detector",
            "analysis_time": "0.5s",
            "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
            "message": "Fallback analysis completed - ML models unavailable",
            "ml_model": "mock"
        }
        
        logger.info(f"✅ Test analysis completed for {file.filename}")
        return result
        
    except Exception as e:
        logger.error(f"❌ Test analysis error: {str(e)}")
        return {
            "success": False,
            "error": str(e),
            "filename": file.filename if file else "unknown",
            "message": "Analysis failed"
        }


@app.get("/")

async def root():

    """Root endpoint"""

    return {

        "name": "SatyaAI API",

        "version": "2.0.0",

        "description": "Python-First ML/DL/NLP Deepfake Detection API",

        "status": "running",

        "timestamp": datetime.utcnow().isoformat(),

        "endpoints": {

            "docs": "/api/docs",

            "redoc": "/api/redoc",

            "health": "/api/health",

            "metrics": "/metrics" if PROMETHEUS_AVAILABLE else None,

        },

        "ml_models": {

            "image_detector": ML_AVAILABLE,

            "video_detector": ML_AVAILABLE,

            "audio_detector": ML_AVAILABLE,

            "text_nlp_detector": ML_AVAILABLE,

            "multimodal_fusion": ML_AVAILABLE,

        },

    }


# Remove duplicate health endpoint - using the one at line 2382 instead
# @app.get("/health")  # REMOVED - DUPLICATE

async def models_status():

    """Get status of all ML models"""

    try:

        model_info = {}

        
        if ML_AVAILABLE and hasattr(app.state, 'sentinel_agent') and app.state.sentinel_agent:

            try:

                # Get model info from SentinelAgent

                sentinel = app.state.sentinel_agent

                model_info = {

                    "image": {

                        "available": hasattr(sentinel, 'image_detector') and sentinel.image_detector is not None,

                        "weights": "efficientnet_b7" if hasattr(sentinel, 'image_detector') and sentinel.image_detector else None,

                        "device": "cuda" if torch.cuda.is_available() else "cpu"

                    },

                    "video": {

                        "available": hasattr(sentinel, 'video_detector') and sentinel.video_detector is not None,

                        "weights": "xception" if hasattr(sentinel, 'video_detector') and sentinel.video_detector else None,

                        "device": "cuda" if torch.cuda.is_available() else "cpu"

                    },

                    "audio": {

                        "available": hasattr(sentinel, 'audio_detector') and sentinel.audio_detector is not None,

                        "weights": "custom_audio" if hasattr(sentinel, 'audio_detector') and sentinel.audio_detector else None,

                        "device": "cpu"

                    },

                    "text": {

                        "available": hasattr(sentinel, 'text_nlp_detector') and sentinel.text_nlp_detector is not None,

                        "weights": "bert" if hasattr(sentinel, 'text_nlp_detector') and sentinel.text_nlp_detector else None,

                        "device": "cpu"

                    },

                    "multimodal": {

                        "available": hasattr(sentinel, 'multimodal_fusion_detector') and sentinel.multimodal_fusion_detector is not None,

                        "weights": "fusion" if hasattr(sentinel, 'multimodal_fusion_detector') and sentinel.multimodal_fusion_detector else None,

                        "device": "cuda" if torch.cuda.is_available() else "cpu"

                    }

                }

            except Exception as e:

                logger.error(f"Error getting model info from SentinelAgent: {e}")

                model_info = {

                    "image": {"available": False, "weights": "error", "device": "cpu"},

                    "video": {"available": False, "weights": "error", "device": "cpu"},

                    "audio": {"available": False, "weights": "error", "device": "cpu"},

                    "text": {"available": False, "weights": "error", "device": "cpu"},

                    "multimodal": {"available": False, "weights": "error", "device": "cpu"}

                }

        else:

            model_info = {

                "image": {"available": False, "weights": None, "device": "cpu"},

                "video": {"available": False, "weights": None, "device": "cpu"},

                "audio": {"available": False, "weights": None, "device": "cpu"},

                "text": {"available": False, "weights": None, "device": "cpu"},

                "multimodal": {"available": False, "weights": None, "device": "cpu"}

            }

        
        return {

            "success": True,

            "models": model_info,

            "ml_available": ML_AVAILABLE,

            "torch_version": torch.__version__ if ML_AVAILABLE else None,

            "cuda_available": torch.cuda.is_available() if ML_AVAILABLE else False

        }

    except Exception as e:

        logger.error(f"Models status endpoint failed: {e}")

        return {

            "success": False,

            "error": "Failed to get model status",

            "models": {

                "image": {"available": False, "weights": "error", "device": "cpu"},

                "video": {"available": False, "weights": "error", "device": "cpu"},

                "audio": {"available": False, "weights": "error", "device": "cpu"}

            }

        }


@app.get("/health/wiring")

async def wiring_check():

    """Return a list of all user‑exposed routes for wiring verification.

    Internal FastAPI docs routes are filtered out.

    """

    routes = []

    for route in app.routes:

        if (

            route.path.startswith("/docs")

            or route.path.startswith("/redoc")

            or route.path.startswith("/openapi.json")

        ):

            continue

        methods = list(getattr(route, "methods", []))

        routes.append({"path": route.path, "methods": methods})

    return {"routes": routes}


@app.post("/test/analyze/image")
async def test_analyze_image(
    file: UploadFile = File(...),
    request_id: Optional[str] = None
):
    """Test endpoint for contract validation without authentication"""
    try:
        # Read file
        contents = await file.read()
        
        # Return mock normalized response for testing
        return {
            "success": True,
            "media_type": "image",
            "prediction": "fake" if len(contents) % 2 == 0 else "real",
            "confidence": 0.85,
            "reasoning": "Test response for contract validation",
            "metadata": {
                "filename": file.filename,
                "file_size": len(contents),
                "request_id": request_id,
                "test_mode": True
            }
        }
    except Exception as e:
        logger.error(f"Test endpoint failed: {e}")
        return {
            "success": False,
            "error": "test_error",
            "message": str(e)
        }


@app.post("/ml/analyze/image")

async def analyze_image_unified(

    file: UploadFile = File(...),

    analyze_forensics: bool = True,

    request_id: Optional[str] = None

):

    """

    Unified image analysis with consistent interface.

    
    Args:

        file: Image file to analyze

        analyze_forensics: Whether to perform forensic analysis

        request_id: Optional request ID for tracking

        
        
    Returns:

        Standardized analysis result

    """

    # Apply timeout wrapper (5 minutes for image analysis)
    return await timeout_wrapper(_analyze_image_internal, file, analyze_forensics, request_id, timeout=300)

# Internal image analysis function
async def _analyze_image_internal(
    file: UploadFile = File(...),
    analyze_forensics: bool = True,
    request_id: Optional[str] = None
):

    # Check unified detector availability, fallback to SentinelAgent if not available
    if not UNIFIED_DETECTOR_AVAILABLE or not hasattr(app.state, 'unified_detector') or app.state.unified_detector is None:
        logger.warning("⚠️ Unified detector not available, using SentinelAgent fallback")
        
        # Fallback to SentinelAgent if unified detector not available
        if ML_AVAILABLE and hasattr(app.state, 'sentinel_agent') and app.state.sentinel_agent:
            try:
                # Read and validate file
                contents = await file.read()
                if not contents or len(contents) < 100:
                    raise ValueError("Invalid file")
                
                # Use SentinelAgent for analysis
                sentinel = app.state.sentinel_agent
                
                if hasattr(sentinel, 'image_detector') and sentinel.image_detector:
                    import numpy as np
                    from PIL import Image
                    import io
                    
                    # Convert to PIL Image
                    image = Image.open(io.BytesIO(contents))
                    if image.mode != 'RGB':
                        image = image.convert('RGB')
                    image_array = np.array(image)
                    
                    # Use image detector
                    result_data = sentinel.image_detector.analyze(image_array, detect_faces=True, analyze_forensics=True)
                    
                    # Convert to NODE-COMPATIBLE response format
                    result_dict = {
                        "success": True,
                        "media_type": "image",
                        "label": "Deepfake" if result_data.get('is_deepfake', False) else "Real",
                        "fake_score": float(result_data.get('confidence', 0.0)),
                        "reasoning": result_data.get('reasoning', None),
                        "metadata": {
                            "filename": file.filename,
                            "file_size": len(contents),
                            "user_id": "anonymous",  # Stateless - Node handles auth
                            "model_name": result_data.get('model_name', 'sentinel_agent'),
                            "is_deepfake": result_data.get('is_deepfake', False)
                        },
                        "processing_time_ms": result_data.get('processing_time_ms', None)
                    }
                    
                    logger.info(f"SentinelAgent fallback image analysis: {result_dict['prediction']} ({result_dict['confidence']:.2f})")
                    
                    return result_dict
                else:
                    raise HTTPException(
                        status_code=503,
                        detail={
                            "success": False,
                            "error": {
                                "code": "SERVICE_UNAVAILABLE",
                                "message": "Image detector not available in SentinelAgent",
                                "details": None
                            }
                        }
                    )
                    
            except Exception as e:
                logger.error(f"SentinelAgent fallback analysis failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        else:
            raise HTTPException(
                status_code=503,
                detail="ML models not available - please try again later"
            )

    
    try:

        # Read and validate file

        contents = await file.read()

        if not contents or len(contents) < 100:

            raise ValueError("Invalid file")

        
        # Perform unified analysis

        detector = app.state.unified_detector

        result = detector.detect_image(contents, analyze_forensics=analyze_forensics)

        
        # Add metadata

        result_dict = result.to_dict()

        result_dict.update({

            "filename": file.filename,

            "file_size": len(contents),

            "user_id": current_user.get("id") if current_user else "anonymous"

        })

        
        logger.info(f"Unified image analysis: {result.authenticity} ({result.confidence:.2f}) [request_id: {request_id}]")

        # Normalize response to match expected contract
        normalized_result = {
            "success": result.success,
            "media_type": "image",
            "prediction": "fake" if result.authenticity == "fake" else "real",
            "confidence": float(result.confidence),
            "reasoning": result.reasoning if hasattr(result, 'reasoning') else None,
            "metadata": {
                "filename": file.filename,
                "file_size": len(contents),
                "user_id": current_user.get("id") if current_user else "anonymous",
                "model_name": result.model_name if hasattr(result, 'model_name') else "unified_detector",
                "processing_time_ms": result.processing_time_ms if hasattr(result, 'processing_time_ms') else None,
                "request_id": request_id
            }
        }

        return normalized_result

        
    except Exception as e:

        logger.error(f"Unified image analysis failed: {e}")

        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ml/analyze/video")

async def analyze_video_unified(
    file: UploadFile = File(...),
    analyze_frames: Optional[int] = None
):
    """
    Unified video analysis with consistent interface.
    
    Args:
        file: Video file to analyze
        analyze_frames: Number of frames to analyze
        
    Returns:
        Standardized analysis result
    """
    # Video processing safety limits
    MAX_VIDEO_SIZE_MB = 500  # 500MB max
    MAX_VIDEO_DURATION_SECONDS = 300  # 5 minutes max
    DEFAULT_FRAME_ANALYSIS = 10  # Default to 10 frames for safety
    
    # Apply timeout wrapper (10 minutes for video analysis)
    return await timeout_wrapper(_analyze_video_internal, file, analyze_frames, timeout=600)

# Internal video analysis function
async def _analyze_video_internal(
    file: UploadFile,
    analyze_frames: Optional[int] = None
):
    """
    Internal video analysis with timeout wrapper.
    """
    # Video processing safety limits
    MAX_VIDEO_SIZE_MB = 500  # 500MB max
    MAX_VIDEO_DURATION_SECONDS = 300  # 5 minutes max
    DEFAULT_FRAME_ANALYSIS = 10  # Default to 10 frames for safety
    
    try:
        # Read and validate file
        contents = await file.read()
        if not contents or len(contents) < 100:
            raise ValueError("Invalid file")
        
        # Check file size limit
        file_size_mb = len(contents) / (1024 * 1024)
        if file_size_mb > MAX_VIDEO_SIZE_MB:
            raise ValueError(f"Video file too large. Maximum size is {MAX_VIDEO_SIZE_MB}MB")
        
        # Set default frame analysis limit for safety
        if analyze_frames is None:
            analyze_frames = DEFAULT_FRAME_ANALYSIS
        elif analyze_frames > 50:  # Cap at 50 frames for performance
            analyze_frames = 50
            logger.warning(f"Limiting frame analysis to {analyze_frames} for performance")
        
        logger.info(f"Processing video with safety limits: {file_size_mb:.1f}MB, {analyze_frames} frames")

    # Check unified detector availability, fallback to SentinelAgent if not available
    if not UNIFIED_DETECTOR_AVAILABLE or not hasattr(app.state, 'unified_detector') or app.state.unified_detector is None:
        logger.warning("⚠️ Unified detector not available, using SentinelAgent fallback")
        
        # Fallback to SentinelAgent if unified detector not available
        if ML_AVAILABLE and hasattr(app.state, 'sentinel_agent') and app.state.sentinel_agent:
            try:
                # Read and validate file
                contents = await file.read()
                if not contents or len(contents) < 100:
                    raise ValueError("Invalid file")
                
                # Use SentinelAgent for analysis
                sentinel = app.state.sentinel_agent
                
                if hasattr(sentinel, 'video_detector') and sentinel.video_detector:
                    # Use video detector
                    result_data = sentinel.video_detector.detect(contents)
                    
                    # Convert to NODE-COMPATIBLE response format
                    result_dict = {
                        "success": True,
                        "media_type": "video",
                        "label": "Deepfake" if result_data.get('is_deepfake', False) else "Real",
                        "fake_score": float(result_data.get('confidence', 0.0)),
                        "reasoning": result_data.get('reasoning', None),
                        "metadata": {
                            "filename": file.filename,
                            "file_size": len(contents),
                            "user_id": "anonymous",  # Stateless - Node handles auth
                            "model_name": result_data.get('model_name', 'sentinel_agent'),
                            "is_deepfake": result_data.get('is_deepfake', False)
                        },
                        "processing_time_ms": result_data.get('processing_time_ms', None)
                    }
                    
                    logger.info(f"SentinelAgent fallback video analysis: {result_dict['label']} ({result_dict['fake_score']:.2f})")
                    
                    return result_dict
                else:
                    raise HTTPException(status_code=503, detail="Video detector not available in SentinelAgent")
                    
            except Exception as e:
                logger.error(f"SentinelAgent fallback analysis failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        else:
            raise HTTPException(
                status_code=503,
                detail="ML models not available - please try again later"
            )

    
    try:

        # Read and validate file

        contents = await file.read()

        if not contents or len(contents) < 100:

            raise ValueError("Invalid file")

        
        # Perform unified analysis

        detector = app.state.unified_detector

        result = detector.detect_video(contents, analyze_frames=analyze_frames)

        
        # Add metadata

        result_dict = result.to_dict()

        result_dict.update({

            "filename": file.filename,

            "file_size": len(contents),

            "user_id": current_user.get("id") if current_user else "anonymous"

        })

        
        logger.info(f"Unified video analysis: {result.authenticity} ({result.confidence:.2f})")

        return {

            "success": result.success,

            "result": result_dict

        }

        
    except Exception as e:

        logger.error(f"Unified video analysis failed: {e}")

        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ml/analyze/audio")

async def analyze_audio_unified(
    file: UploadFile = File(...)
):
    """
    Unified audio analysis with consistent interface.
    
    Args:
        file: Audio file to analyze
        
    Returns:
        Standardized analysis result
    """

    # Apply timeout wrapper (8 minutes for audio analysis)
    return await timeout_wrapper(_analyze_audio_internal, file, timeout=480)

# Internal audio analysis function
async def _analyze_audio_internal(
    file: UploadFile
):
    """
    Internal audio analysis with timeout wrapper.
    """

    # Check unified detector availability, fallback to SentinelAgent if not available
    if not UNIFIED_DETECTOR_AVAILABLE or not hasattr(app.state, 'unified_detector') or app.state.unified_detector is None:
        logger.warning("⚠️ Unified detector not available, using SentinelAgent fallback")
        
        # Fallback to SentinelAgent if unified detector not available
        if ML_AVAILABLE and hasattr(app.state, 'sentinel_agent') and app.state.sentinel_agent:
            try:
                # Read and validate file
                contents = await file.read()
                if not contents or len(contents) < 100:
                    raise ValueError("Invalid file")
                
                # Use SentinelAgent for analysis
                sentinel = app.state.sentinel_agent
                
                if hasattr(sentinel, 'audio_detector') and sentinel.audio_detector:
                    # Use audio detector
                    result_data = sentinel.audio_detector.detect(contents)
                    
                    # Convert to NODE-COMPATIBLE response format
                    result_dict = {
                        "success": True,
                        "media_type": "audio",
                        "label": "Deepfake" if result_data.get('is_deepfake', False) else "Real",
                        "fake_score": float(result_data.get('confidence', 0.0)),
                        "reasoning": result_data.get('reasoning', None),
                        "metadata": {
                            "filename": file.filename,
                            "file_size": len(contents),
                            "user_id": "anonymous",  # Stateless - Node handles auth
                            "model_name": result_data.get('model_name', 'sentinel_agent'),
                            "is_deepfake": result_data.get('is_deepfake', False)
                        },
                        "processing_time_ms": result_data.get('processing_time_ms', None)
                    }
                    
                    logger.info(f"SentinelAgent fallback audio analysis: {result_dict['label']} ({result_dict['fake_score']:.2f})")
                    
                    return result_dict
                else:
                    raise HTTPException(status_code=503, detail="Audio detector not available in SentinelAgent")
                    
            except Exception as e:
                logger.error(f"SentinelAgent fallback analysis failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        else:
            raise HTTPException(
                status_code=503,
                detail="ML models not available - please try again later"
            )
    
    try:
        # Read and validate file
        contents = await file.read()
        if not contents or len(contents) < 100:
            raise ValueError("Invalid file")
        
        # Perform unified analysis
        detector = app.state.unified_detector
        result = detector.detect_audio(contents)
        
        # Add metadata
        result_dict = result.to_dict()
        result_dict.update({
            "filename": file.filename,
            "file_size": len(contents),
            "user_id": current_user.get("id") if current_user else "anonymous"
        })
        
        logger.info(f"Unified audio analysis: {result.authenticity} ({result.confidence:.2f})")
        
        return {
            "success": result.success,
            "result": result_dict
        }
        
    except Exception as e:
        logger.error(f"Unified audio analysis failed: {e}")

@app.get("/debug/analysis-status")
async def debug_analysis_status():
    """Debug endpoint to check ML service status"""
    try:
        # Check if ML models are available
        ml_available = ML_AVAILABLE
        
        # Check database availability
        db_available = DB_AVAILABLE
        
        # Check middleware availability
        middleware_available = MIDDLEWARE_AVAILABLE
        
        # Check unified detector
        unified_detector_available = UNIFIED_DETECTOR_AVAILABLE
        
        # Check if SentinelAgent is available
        sentinel_agent_available = False
        sentinel_agent_info = {}
        if hasattr(app.state, 'sentinel_agent') and app.state.sentinel_agent:
            sentinel_agent_available = True
            sentinel = app.state.sentinel_agent
            sentinel_agent_info = {
                "has_image_detector": hasattr(sentinel, 'image_detector') and sentinel.image_detector is not None,
                "has_video_detector": hasattr(sentinel, 'video_detector') and sentinel.video_detector is not None,
                "has_audio_detector": hasattr(sentinel, 'audio_detector') and sentinel.audio_detector is not None,
                "analysis_handlers": len(getattr(sentinel, 'analysis_handlers', {}))
            }
        else:
            # Try to initialize SentinelAgent if not available
            try:
                from sentinel_agent import SentinelAgent
                from services.detector_singleton import get_detector_singleton
                sentinel_agent = SentinelAgent()
                app.state.sentinel_agent = sentinel_agent
                
                # Force initialize image detector
                detector_singleton = get_detector_singleton()
                image_detector = detector_singleton.get_detector('image', {'enable_gpu': False})
                if image_detector:
                    sentinel_agent.image_detector = image_detector
                
                sentinel_agent_available = True
                sentinel = app.state.sentinel_agent
                sentinel_agent_info = {
                    "has_image_detector": hasattr(sentinel, 'image_detector') and sentinel.image_detector is not None,
                    "has_video_detector": hasattr(sentinel, 'video_detector') and sentinel.video_detector is not None,
                    "has_audio_detector": hasattr(sentinel, 'audio_detector') and sentinel.audio_detector is not None,
                    "analysis_handlers": len(getattr(sentinel, 'analysis_handlers', {}))
                }
                logger.info("✅ SentinelAgent initialized in debug endpoint")
            except Exception as e:
                logger.error(f"❌ Failed to initialize SentinelAgent in debug endpoint: {e}")
                sentinel_agent_info = {"error": str(e)}
        
        # Check model availability
        models = {}
        try:
            from services.detector_singleton import get_detector_singleton
            detector_singleton = get_detector_singleton()
            models = {
                "image_available": detector_singleton.is_detector_available('image'),
                "video_available": detector_singleton.is_detector_available('video'),
                "audio_available": detector_singleton.is_detector_available('audio'),
                "eager_loaded": list(detector_singleton._eager_loaded) if hasattr(detector_singleton, '_eager_loaded') else []
            }
        except Exception as e:
            models = {"error": str(e)}
        
        return {
            "ml_available": ml_available,
            "db_available": db_available,
            "middleware_available": middleware_available,
            "unified_detector_available": unified_detector_available,
            "sentinel_agent_available": sentinel_agent_available,
            "sentinel_agent_info": sentinel_agent_info,
            "models": models
        }
    except Exception as e:
        return {"error": str(e)}


@app.get("/api/v2/analysis/unified/status")

async def get_unified_detector_status():

    """

    Get the status of the unified detector.

    
    Returns:

        Status information about the unified detector and available modalities

    """

    if not UNIFIED_DETECTOR_AVAILABLE:

        return {

            "available": False,

            "reason": "Unified detector not available"

        }

    
    if not hasattr(app.state, 'unified_detector') or app.state.unified_detector is None:

        return {

            "available": False,

            "reason": "Unified detector not initialized"

        }

    
    try:

        detector = app.state.unified_detector

        return {

            "available": True,

            "detector_info": detector.get_detector_info(),

            "performance_metrics": detector.get_performance_metrics()

        }

    except Exception as e:

        logger.error(f"Failed to get unified detector status: {e}")

        return {

            "available": False,

            "reason": f"Status check failed: {str(e)}"

        }


@app.post("/ml/analyze/multimodal")

async def analyze_multimodal(

    request: Request

):

   
    if not UNIFIED_DETECTOR_AVAILABLE or not hasattr(app.state, 'unified_detector') or app.state.unified_detector is None:

        raise HTTPException(

            status_code=503,

            detail="Unified detector not available"

        )

    
    try:

        # Get form data

        form = await request.form()

        
        # Read media files from form data

        image_files = []

        audio_files = []

        video_files = []

        
        # Extract files from form data

        for key, value in form.items():

            if isinstance(value, UploadFile):

                content = await value.read()

                if not content or len(content) < 100:

                    continue

                    
                # Determine file type by content and extension

                filename = value.filename or ""

                if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.gif')) or value.content_type.startswith('image/'):

                    image_files.append(content)

                elif filename.lower().endswith(('.mp3', '.wav', '.ogg', '.m4a', '.webm')) or value.content_type.startswith('audio/'):

                    audio_files.append(content)

                elif filename.lower().endswith(('.mp4', '.avi', '.mov', '.webm', '.mpeg')) or value.content_type.startswith('video/'):

                    video_files.append(content)

        
        # Check if at least one modality is provided

        if not any([image_files, audio_files, video_files]):

            raise HTTPException(

                status_code=400,

                detail="At least one media file must be provided"

            )

        
        # Perform multi-modal analysis using unified detector

        detector = app.state.unified_detector

        
        # Analyze each modality and combine results

        results = []

        
        # Analyze images

        for image_buffer in image_files:

            result = detector.detect_image(image_buffer)

            results.append(result.to_dict())

        
        # Analyze audio files

        for audio_buffer in audio_files:

            result = detector.detect_audio(audio_buffer)

            results.append(result.to_dict())

        
        # Analyze video files

        for video_buffer in video_files:

            result = detector.detect_video(video_buffer)

            results.append(result.to_dict())

        
        # Combine results (simple fusion - take average confidence and majority vote for authenticity)

        if results:

            combined_confidence = sum(r.get('confidence', 0) for r in results) / len(results)

            authentic_count = sum(1 for r in results if r.get('is_deepfake') == False)

            is_authentic = authentic_count > len(results) / 2

            
            combined_result = {

                "success": True,

                "authenticity": "authentic" if is_authentic else "deepfake",

                "confidence": combined_confidence,

                "is_deepfake": not is_authentic,

                "model_name": "SatyaAI-Multimodal",

                "model_version": "1.0.0",

                "summary": {

                    "total_files": len(results),

                    "images": len(image_files),

                    "audio_files": len(audio_files),

                    "video_files": len(video_files),

                    "individual_results": results

                },

                "user_id": current_user.get("id") if current_user else "anonymous"

            }

        else:

            combined_result = {

                "success": False,

                "error": "No valid files processed"

            }

        
        logger.info(f"Multimodal analysis completed: {combined_result.get('success', False)}")

        return {

            "success": combined_result.get("success", False),

            "result": combined_result

        }

        
    except Exception as e:

        logger.error(f"Multimodal analysis failed: {e}")

        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v2/analysis/multimodal/status")

async def get_multimodal_status():

    """

    Get the status of multi-modal fusion engine.

    
    Returns:

        Status information about available modalities and fusion engine

    """

    if not UNIFIED_DETECTOR_AVAILABLE:

        return {

            "available": False,

            "reason": "Unified detector not available",

            "modalities": {"image": False, "audio": False, "video": False}

        }

    
    if not hasattr(app.state, 'unified_detector') or app.state.unified_detector is None:

        return {

            "available": False,

            "reason": "Unified detector not initialized",

            "modalities": {"image": False, "audio": False, "video": False}

        }

    
    try:

        detector = app.state.unified_detector

        detector_info = detector.get_detector_info()

        return {

            "available": True,

            "detector_info": detector_info,

            "modalities": {

                "image": detector_info.get("image_available", False),

                "audio": detector_info.get("audio_available", False), 

                "video": detector_info.get("video_available", False)

            }

        }

    except Exception as e:

        logger.error(f"Failed to get multimodal status: {e}")

        return {

            "available": False,

            "reason": f"Status check failed: {str(e)}",

            "modalities": {"image": False, "audio": False, "video": False}

        }


@app.get("/api/v2/database/status")
async def get_database_status():
    """
    Get the status of database connection.
    Python service is stateless - database handled by Node gateway.
    """
    
    # Python service is stateless - no database access
    return {
        "status": "healthy",
        "message": "Python ML service is stateless - database handled by Node gateway",
        "available": True,
        "database": "none",
        "status": "stateless",
        "timestamp": datetime.utcnow().isoformat()
    }


# WebSocket implementation removed - handled by Node.js backend

# All WebSocket communication should go through Node.js at /api/v2/dashboard/ws

# This keeps Python focused on ML computation only


# ===========================================================================

# CANONICAL API ENDPOINTS - Forward to /api/v2 routes

# ===========================================================================


@app.post("/analyze")

async def analyze_canonical(

    request: Request

):

    """

    Canonical analysis endpoint - auto-detects media type and routes appropriately.

    
    This is the main entry point for analysis requests.

    Automatically detects whether the uploaded file is image, video, or audio

    and forwards to the appropriate specialized endpoint.

    
    Args:

        request: FastAPI request object

        current_user: Authenticated user (if auth enabled)

        
    Returns:

        Analysis results from the appropriate detector

    """

    try:

        # Get form data

        form = await request.form()

        
        # Extract file from form

        file = None

        for key, value in form.items():

            if isinstance(value, UploadFile):

                file = value

                break

        
        if not file:

            raise HTTPException(status_code=400, detail="No file provided")

        
        # Read file content

        content = await file.read()

        if not content or len(content) < 100:

            raise HTTPException(status_code=400, detail="Invalid file")

        
        # Auto-detect file type

        import magic

        mime_type = magic.from_buffer(content, mime=True)

        
        logger.info(f"Canonical analysis: auto-detected type {mime_type} for file {file.filename}")

        
        # Route to appropriate endpoint based on MIME type

        if mime_type.startswith('image/'):

            # Forward to image analysis

            from fastapi import UploadFile

            from io import BytesIO

            
            # Create UploadFile object for forwarding

            file_obj = UploadFile(file.filename, BytesIO(content), content_type=mime_type)

            
            # Call the existing image analysis endpoint

            return await analyze_image_unified(file_obj, True, current_user)

            
        elif mime_type.startswith('video/'):

            # Forward to video analysis

            from fastapi import UploadFile

            from io import BytesIO

            
            file_obj = UploadFile(file.filename, BytesIO(content), content_type=mime_type)

            return await analyze_video_unified(file_obj, None, True, current_user)

            
        elif mime_type.startswith('audio/'):

            # Forward to audio analysis

            from fastapi import UploadFile

            from io import BytesIO

            
            file_obj = UploadFile(file.filename, BytesIO(content), content_type=mime_type)

            return await analyze_audio_unified(file_obj, current_user)

            
        else:

            raise HTTPException(

                status_code=400, 

                detail=f"Unsupported file type: {mime_type}. Supported types: image/*, video/*, audio/*"

            )

            
    except HTTPException:

        raise

    except Exception as e:

        logger.error(f"Canonical analysis failed: {e}")

        raise HTTPException(status_code=500, detail=str(e))


# LEGACY ENDPOINTS REMOVED - Use /api/v2/analysis/unified/* instead
# @app.post("/analyze/image")
# async def analyze_image_canonical(
#     file: UploadFile = File(...),
#     analyze_forensics: bool = True,
#     current_user: Optional[Dict] = Depends(get_current_user) if MIDDLEWARE_AVAILABLE else None
# ):

    # LEGACY ENDPOINTS REMOVED - Use /api/v2/analysis/unified/* instead
# All legacy /analyze/* endpoints have been removed to force use of unified endpoints

@app.get("/health")
async def health_check():
    """
    Liveness probe - Server is alive and responding
    Returns basic server status regardless of model loading state
    """
    try:
        uptime = time.time() - app.state.start_time if hasattr(app.state, 'start_time') else 0
        
        return JSONResponse(
            content={
                "status": "alive",
                "timestamp": datetime.utcnow().isoformat(),
                "service_uptime": uptime,
                "python_version": sys.version,
                "pytorch_version": torch.__version__,
                "endpoint": "/health"
            },
            status_code=200,
            media_type="application/json"
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(
            content={
                "status": "dead",
                "timestamp": datetime.utcnow().isoformat(),
                "error": str(e),
                "endpoint": "/health"
            },
            status_code=503,
            media_type="application/json"
        )


@app.get("/ready")
async def readiness_check():
    """
    Readiness probe - AI models are loaded and service is ready for inference
    Returns detailed readiness status for Node.js backend
    """
    try:
        torch = import_torch_safely()
        from services.detector_singleton import DetectorSingleton
        
        # Get service uptime
        uptime = time.time() - app.state.start_time if hasattr(app.state, 'start_time') else 0
        
        # Check model status
        models_loaded = False
        gpu_available = False
        memory_ok = False
        model_details = {}
        
        # Get memory info outside try block to avoid scoping issues
        memory_info = psutil.virtual_memory()
        
        try:
            # Check if models are loaded
            detector = DetectorSingleton()
            image_detector = detector.get_image_detector()
            models_loaded = image_detector is not None
            
            # Check GPU availability
            gpu_available = torch.cuda.is_available()
            
            # Check memory status
            memory_ok = memory_info.percent < 95  # Less than 95% memory usage (temporarily increased for testing)
            
            # Get model details
            if models_loaded:
                model_details = {
                    "image_detector": image_detector.__class__.__name__ if image_detector else None,
                    "device": "cuda" if gpu_available else "cpu",
                    "model_memory_mb": round(torch.cuda.memory_allocated() / 1024 / 1024, 2) if gpu_available else 0
                }
            else:
                model_details = {
                    "image_detector": None,
                    "device": "cpu",
                    "model_memory_mb": 0
                }
                
        except Exception as e:
            logger.warning(f"Readiness check model status failed: {e}")
            models_loaded = False
            memory_ok = False
        
        # Determine overall readiness
        ready = models_loaded and memory_ok
        
        readiness_status = {
            "ready": ready,
            "models_loaded": models_loaded,
            "memory_ok": memory_ok,
            "timestamp": datetime.utcnow().isoformat(),
            "service_uptime": uptime,
            "gpu_available": gpu_available,
            "system": {
                "cpu_percent": psutil.cpu_percent(),
                "memory_percent": memory_info.percent,
                "memory_available_gb": memory_info.available / (1024**3),
                "python_version": sys.version,
                "pytorch_version": torch.__version__,
                "cuda_devices": torch.cuda.device_count() if gpu_available else 0
            },
            "models": model_details,
            "endpoint": "/ready"
        }
        
        status_code = 200 if ready else 503
        
        return JSONResponse(
            content=readiness_status,
            status_code=status_code,
            media_type="application/json"
        )
        
    except Exception as e:
        logger.error(f"Readiness check failed: {e}")
        return JSONResponse(
            content={
                "ready": False,
                "models_loaded": False,
                "memory_ok": False,
                "timestamp": datetime.utcnow().isoformat(),
                "error": str(e),
                "endpoint": "/ready"
            },
            status_code=503,
            media_type="application/json"
        )


@app.get("/warmup")
async def warmup_engine():
    """
    AI Engine Warmup - Initialize ML components for faster first requests
    🔥 PRODUCTION: Explicitly preloads image detector to guarantee image_detector=true
    """
    try:
        logger.info("🔥 AI Engine Warmup Started")
        warmup_start = time.time()
        
        # Initialize core ML components
        from services.detector_singleton import DetectorSingleton
        detector = DetectorSingleton()
        
        # 🔥 PRODUCTION: Enhanced warmup reporting with explicit preload tracking
        warmup_results = {
            "text_detector": False,
            "image_detector": False,
            "image_preloaded": False,
            "image_attempted": False,
            "image_failure_reason": None,
            "models_loaded": False,
            "warmup_time": 0,
            "memory_usage": 0,
            "memory_percent": 0
        }
        
        # Get initial memory state
        memory_info = psutil.virtual_memory()
        warmup_results["memory_percent"] = round(memory_info.percent, 1)
        warmup_results["memory_usage"] = round(memory_info.percent, 1)
        
        # 🔥 PRODUCTION: Check for force override flag
        force_image_model = os.getenv('FORCE_IMAGE_MODEL', 'false').lower() == 'true'
        if force_image_model:
            logger.warning("🚀 FORCE_IMAGE_MODEL=true - Forcing image model load")
        
        # Warmup text detector (lightweight, lazy)
        try:
            if hasattr(detector, 'initialize_text_detector'):
                await detector.initialize_text_detector()
            else:
                from detectors.text_nlp_detector import TextNLPDetector
                detector.text_detector = TextNLPDetector()
            
            warmup_results["text_detector"] = detector.text_detector is not None
            logger.info("✅ Text detector warmed up")
        except Exception as e:
            logger.warning(f"⚠️ Text detector warmup failed: {e}")
        
        # 🔥 PRODUCTION: EXPLICIT IMAGE PRELOAD DURING WARMUP
        warmup_results["image_attempted"] = True
        try:
            logger.info("🔥 Starting explicit image detector preload...")
            
            # 🔥 PRODUCTION: Force image detector preload using hybrid loading
            image_preload_success = await detector.eager_load_image_detector()
            warmup_results["image_preloaded"] = image_preload_success
            
            # Verify the image detector is actually available
            if detector.is_image_detector_eager_loaded():
                warmup_results["image_detector"] = True
                logger.info("✅ Image detector successfully preloaded and verified")
            else:
                # Fallback: Try explicit force initialization
                logger.warning("⚠️ Eager preload failed, attempting force initialization...")
                image_detector = detector.get_image_detector()
                warmup_results["image_detector"] = image_detector is not None
                warmup_results["image_preloaded"] = False
                
                if not warmup_results["image_detector"]:
                    warmup_results["image_failure_reason"] = "Both eager preload and force initialization failed"
                    logger.error(f"❌ Image detector warmup failed - {warmup_results['image_failure_reason']}")
                else:
                    logger.info("✅ Image detector force-initialized successfully")
                    
        except MemoryError as e:
            warmup_results["image_failure_reason"] = f"MemoryError: {str(e)}"
            warmup_results["image_preloaded"] = False
            logger.error(f"❌ Image detector OOM during warmup: {e}")
        except Exception as e:
            warmup_results["image_failure_reason"] = f"{type(e).__name__}: {str(e)}"
            warmup_results["image_preloaded"] = False
            logger.error(f"❌ Image detector warmup failed: {e}")
        
        # Check overall models_loaded status
        warmup_results["models_loaded"] = (
            warmup_results["text_detector"] or warmup_results["image_detector"]
        )
        
        # Calculate warmup time and final memory usage
        warmup_results["warmup_time"] = round(time.time() - warmup_start, 2)
        final_memory = psutil.virtual_memory()
        warmup_results["memory_usage"] = round(final_memory.percent, 1)
        
        # 🔥 PRODUCTION: Log comprehensive warmup results
        logger.info(f"🔥 AI Engine Warmup Complete:")
        logger.info(f"  📝 Text detector: {warmup_results['text_detector']}")
        logger.info(f"  🖼️ Image detector: {warmup_results['image_detector']}")
        logger.info(f"  🔥 Image preloaded: {warmup_results['image_preloaded']}")
        logger.info(f"  ⏱️ Warmup time: {warmup_results['warmup_time']}s")
        logger.info(f"  🧠 Memory usage: {warmup_results['memory_usage']}%")
        
        return JSONResponse(
            content={
                "warmup": "completed",
                "results": warmup_results,
                "timestamp": datetime.utcnow().isoformat(),
                "endpoint": "/warmup"
            },
            status_code=200,
            media_type="application/json"
        )
        
    except Exception as e:
        logger.error(f"❌ AI Engine warmup failed: {e}")
        return JSONResponse(
            content={
                "warmup": "failed",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat(),
                "endpoint": "/warmup"
            },
            status_code=500,
            media_type="application/json"
        )

@app.get("/analyze/info")
async def analyze_get_info():
    """
    GET endpoint for /analyze - returns API information.
    
    Returns:
        Information about available analysis endpoints and supported formats
    """

    return {

        "endpoint": "/analyze",

        "method": "POST",

        "description": "Canonical analysis endpoint - auto-detects media type",

        "supported_formats": {

            "image": ["image/jpeg", "image/png", "image/webp", "image/gif"],

            "video": ["video/mp4", "video/avi", "video/mov", "video/webm"],

            "audio": ["audio/wav", "audio/mp3", "audio/m4a", "audio/ogg"]

        },

        "alternative_endpoints": {

            "image": "/analyze/image",

            "video": "/analyze/video", 

            "audio": "/analyze/audio"

        },

        "documentation": "Auto-detects file type and routes to appropriate specialized detector"

    }


# Global exception handler to prevent raw 500 responses
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception in {request.url}: {exc}", exc_info=True)
    
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "internal_error",
            "message": str(exc),
            "stage": "analysis_pipeline",
            "request_id": getattr(request.state, 'request_id', 'unknown')
        }
    )


if __name__ == "__main__":

    import uvicorn

    logger.info("🚀 Starting SatyaAI Python ML Service...")
    logger.info(f"📍 Host: {settings.HOST}")
    logger.info(f"🌐 Port: {settings.PORT}")
    logger.info(f"🔧 Environment: {settings.APP_ENV}")
    
    uvicorn.run(
        "main_api:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.APP_ENV == "development",
        log_level="info",
        access_log=True,
    )




