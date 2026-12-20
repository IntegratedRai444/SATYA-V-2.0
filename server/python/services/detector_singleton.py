"""
Detector Singleton Service with Memory Management
Ensures ML detectors are initialized only once and shared across the application
Lazy loading with memory guards and resource optimization
"""

import logging
import os
import asyncio
from typing import Optional, Dict, Any
from threading import Lock

# Initialize logger at module level
logger = logging.getLogger("satya.detector")

# Import memory management
try:
    from .memory_manager import get_memory_guard, memory_guard, lazy_load
    MEMORY_MANAGER_AVAILABLE = True
except ImportError:
    MEMORY_MANAGER_AVAILABLE = False
    logger.warning("⚠️ Memory manager not available - using basic singleton")

# Concurrency control: max 2 detectors loaded simultaneously for 8GB RAM systems
MAX_CONCURRENT_DETECTORS = int(os.getenv('MAX_CONCURRENT_DETECTORS', '2'))

class DetectorSingleton:
    """
    Thread-safe singleton for ML detectors
    Hybrid loading strategy: Image models preload eagerly, others load lazily
    Concurrency control: max 2 detectors loaded simultaneously for 8GB RAM systems
    """

    _instance = None
    _lock = Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        # 🔒 PRODUCTION: Lazy loading with memory management + concurrency control
        self._detectors = {}
        self._config = {}
        self._eager_loaded = set()  # Track eagerly loaded models
        self._active_detectors = set()  # Track currently active (in-use) detectors
        self._concurrency_semaphore = asyncio.Semaphore(MAX_CONCURRENT_DETECTORS)
        self._initialized = True

        # Initialize memory guard if available
        if MEMORY_MANAGER_AVAILABLE:
            self._memory_guard = get_memory_guard()
            logger.info(f"🔒 DetectorSingleton initialized with memory management (max concurrent: {MAX_CONCURRENT_DETECTORS})")
        else:
            self._memory_guard = None
            logger.warning("⚠️ DetectorSingleton initialized without memory management")

        # PRODUCTION: No eager loading - all models lazy loaded
        logger.info(f"🔒 PRODUCTION: All models will be lazy-loaded on first use (max {MAX_CONCURRENT_DETECTORS} concurrent)")
    
    def is_ready(self) -> bool:
        """Check if ML system is ready for production use"""
        try:
            # Check if any detectors are loaded
            return len(self._detectors) > 0
        except Exception:
            return False
    
    def get_detector(self, detector_type: str, config: Optional[Dict[str, Any]] = None):
        """
        Get detector with lazy loading and memory management (sync version - blocks)
        For async contexts, use await get_detector_async()
        """
        if detector_type in self._detectors:
            self._active_detectors.add(detector_type)
            return self._detectors[detector_type]

        # Check memory availability before loading
        if MEMORY_MANAGER_AVAILABLE and self._memory_guard:
            estimated_sizes = {
                'image': 0.25,  # GB
                'video': 0.25,  # GB
                'audio': 0.25,  # GB
                'text': 0.20    # GB
            }

            required_memory = estimated_sizes.get(detector_type, 0.25)
            if not self._memory_guard.can_load_model(detector_type, required_memory):
                logger.warning(f"⚠️ Low memory warning for {detector_type} detector, proceeding with optimized loading")

        # Lazy load the detector
        detector = self._load_detector_lazy(detector_type, config)
        if detector:
            self._detectors[detector_type] = detector
            self._active_detectors.add(detector_type)
            if MEMORY_MANAGER_AVAILABLE and self._memory_guard:
                self._memory_guard.register_model(detector_type, detector, 0.25)

        return detector

    async def get_detector_async(self, detector_type: str, config: Optional[Dict[str, Any]] = None):
        """
        Get detector with lazy loading, memory management, and concurrency control (async version)
        Limits concurrent detectors to MAX_CONCURRENT_DETECTORS
        """
        if detector_type in self._detectors:
            self._active_detectors.add(detector_type)
            return self._detectors[detector_type]

        # Check memory availability before loading
        if MEMORY_MANAGER_AVAILABLE and self._memory_guard:
            estimated_sizes = {
                'image': 0.25,  # GB
                'video': 0.25,  # GB
                'audio': 0.25,  # GB
                'text': 0.20    # GB
            }

            required_memory = estimated_sizes.get(detector_type, 0.25)
            if not self._memory_guard.can_load_model(detector_type, required_memory):
                logger.warning(f"⚠️ Low memory warning for {detector_type} detector, proceeding with optimized loading")

        # Acquire semaphore to limit concurrent detector loads
        async with self._concurrency_semaphore:
            # Double-check after acquiring semaphore (another task may have loaded it)
            if detector_type in self._detectors:
                self._active_detectors.add(detector_type)
                return self._detectors[detector_type]

            logger.info(f"🔒 Loading {detector_type} detector (concurrency slot acquired)")

            # Lazy load the detector
            detector = self._load_detector_lazy(detector_type, config)
            if detector:
                self._detectors[detector_type] = detector
                self._active_detectors.add(detector_type)
                if MEMORY_MANAGER_AVAILABLE and self._memory_guard:
                    self._memory_guard.register_model(detector_type, detector, 0.25)
                logger.info(f"✅ {detector_type} detector loaded successfully")

        return detector

    def release_detector(self, detector_type: str):
        """Release a detector from active set (call after analysis completes)"""
        self._active_detectors.discard(detector_type)
        logger.debug(f"🔓 Released {detector_type} detector (active: {list(self._active_detectors)})")

    def get_active_detectors(self) -> list:
        """Get list of currently active detectors"""
        return list(self._active_detectors)

    def get_concurrency_status(self) -> Dict[str, Any]:
        """Get current concurrency status"""
        return {
            "max_concurrent": MAX_CONCURRENT_DETECTORS,
            "active_detectors": list(self._active_detectors),
            "active_count": len(self._active_detectors),
            "loaded_detectors": list(self._detectors.keys()),
            "available_slots": MAX_CONCURRENT_DETECTORS - len(self._active_detectors)
        }
    
    @property
    def image_detector(self):
        return self.get_detector('image')

    @image_detector.setter
    def image_detector(self, value):
        if value is not None:
            self._detectors['image'] = value

    @property
    def video_detector(self):
        return self.get_detector('video')

    @video_detector.setter
    def video_detector(self, value):
        if value is not None:
            self._detectors['video'] = value

    @property
    def audio_detector(self):
        return self.get_detector('audio')

    @audio_detector.setter
    def audio_detector(self, value):
        if value is not None:
            self._detectors['audio'] = value

    @property
    def text_detector(self):
        return self.get_detector('text')

    @text_detector.setter
    def text_detector(self, value):
        if value is not None:
            self._detectors['text'] = value

    async def initialize_image_detector(self, config=None):
        return self.get_detector('image', config)

    async def initialize_video_detector(self, config=None):
        return self.get_detector('video', config)

    async def initialize_audio_detector(self, config=None):
        return self.get_detector('audio', config)

    async def initialize_text_detector(self, config=None):
        return self.get_detector('text', config)

    def _load_detector_lazy(self, detector_type: str, config: Optional[Dict[str, Any]] = None):
        """
        Load a detector on-demand
        """
        logger.info(f"� Lazy loading {detector_type} detector...")
        
        try:
            if detector_type == 'image':
                from detectors.image_detector import ImageDetector
                return ImageDetector(config or {})
            elif detector_type == 'video':
                from detectors.video_detector import VideoDetector
                return VideoDetector(config or {})
            elif detector_type == 'audio':
                from detectors.audio_detector import AudioDetector
                return AudioDetector(config or {})
            elif detector_type == 'text':
                from detectors.text_nlp_detector import TextNLPDetector
                return TextNLPDetector(config or {})
            else:
                logger.error(f"❌ Unknown detector type: {detector_type}")
                return None
        except Exception as e:
            logger.error(f"❌ Failed to load {detector_type} detector: {e}")
            return None
    
    def is_detector_available(self, detector_type: str) -> bool:
        """
        Check if a detector is available (loaded or can be loaded)
        """
        if detector_type in self._detectors:
            return True
        
        # Check if we can load it (memory check)
        if MEMORY_MANAGER_AVAILABLE and self._memory_guard:
            estimated_sizes = {
                'image': 2.0, 'video': 1.0, 'audio': 1.5, 'text': 1.0
            }
            required_memory = estimated_sizes.get(detector_type, 1.0)
            return self._memory_guard.can_load_model(detector_type, required_memory)
        
        return True  # Assume available if no memory guard
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """
        Get memory statistics from memory guard
        """
        if MEMORY_MANAGER_AVAILABLE and self._memory_guard:
            return self._memory_guard.get_model_stats()
        return {"message": "Memory management not available"}
    
    def unload_detector(self, detector_type: str):
        """
        Unload a detector to free memory
        """
        if detector_type in self._detectors:
            del self._detectors[detector_type]
            
            if MEMORY_MANAGER_AVAILABLE and self._memory_guard:
                self._memory_guard.unload_model(detector_type, "manual_unload")
            
            logger.info(f"�️ {detector_type} detector unloaded")
    
    def optimize_memory(self):
        """
        Optimize memory usage
        """
        if MEMORY_MANAGER_AVAILABLE and self._memory_guard:
            from .memory_manager import optimize_memory
            return optimize_memory()
        
        # Basic cleanup without memory manager
        import gc
        gc.collect()
        return {"message": "Basic garbage collection completed"}

# Global singleton instance
_detector_singleton = None

# Global function to get detector singleton instance
def get_detector_singleton() -> DetectorSingleton:
    """Get the global detector singleton instance"""
    global _detector_singleton
    if _detector_singleton is None:
        _detector_singleton = DetectorSingleton()
    return _detector_singleton
