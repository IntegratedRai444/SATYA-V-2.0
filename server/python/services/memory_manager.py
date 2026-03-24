"""
Memory Management System for SatyaAI
Implements lazy loading, memory guards, and resource optimization
"""

import gc
import psutil
import logging
import threading
from typing import Dict, Any, Optional, Callable
from contextlib import contextmanager
from functools import wraps
import time

logger = logging.getLogger(__name__)

class MemoryGuard:
    """Memory monitoring and management for ML models"""
    
    def __init__(self, max_memory_gb: float = 8.0):
        self.max_memory_gb = max_memory_gb
        self.max_memory_bytes = max_memory_gb * 1024 * 1024 * 1024
        self.loaded_models: Dict[str, Any] = {}
        self.model_load_times: Dict[str, float] = {}
        self.access_times: Dict[str, float] = {}
        self._lock = threading.RLock()
        
    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage statistics"""
        process = psutil.Process()
        memory_info = process.memory_info()
        
        return {
            "used_gb": memory_info.rss / (1024**3),
            "used_bytes": memory_info.rss,
            "max_gb": self.max_memory_gb,
            "max_bytes": self.max_memory_bytes,
            "usage_percent": (memory_info.rss / self.max_memory_bytes) * 100
        }
    
    def check_memory_available(self, required_gb: float = 1.0) -> bool:
        """Check if enough memory is available for loading a model"""
        current_usage = self.get_memory_usage()
        available_gb = self.max_memory_gb - current_usage["used_gb"]
        
        if available_gb < required_gb:
            logger.warning(f"⚠️ Memory check failed: Need {required_gb}GB, only {available_gb:.2f}GB available")
            return False
        
        return True
    
    def can_load_model(self, model_name: str, estimated_size_gb: float = 1.0) -> bool:
        """Check if a model can be loaded without exceeding memory limits"""
        with self._lock:
            # Check if model is already loaded
            if model_name in self.loaded_models:
                self.access_times[model_name] = time.time()
                return True
            
            # Check memory availability
            if not self.check_memory_available(estimated_size_gb):
                return False
            
            # Try to free up memory if needed
            self._cleanup_unused_models()
            
            # Final check
            return self.check_memory_available(estimated_size_gb)
    
    def register_model(self, model_name: str, model: Any, size_gb: float = 1.0):
        """Register a loaded model"""
        with self._lock:
            self.loaded_models[model_name] = {
                "model": model,
                "size_gb": size_gb,
                "load_time": time.time()
            }
            self.access_times[model_name] = time.time()
            self.model_load_times[model_name] = time.time()
            
            memory_usage = self.get_memory_usage()
            logger.info(f"✅ Model '{model_name}' loaded. Memory usage: {memory_usage['used_gb']:.2f}GB/{memory_usage['max_gb']:.1f}GB")
    
    def get_model(self, model_name: str) -> Optional[Any]:
        """Get a loaded model and update access time"""
        with self._lock:
            if model_name in self.loaded_models:
                self.access_times[model_name] = time.time()
                return self.loaded_models[model_name]["model"]
            return None
    
    def _cleanup_unused_models(self):
        """Remove least recently used models to free memory"""
        if len(self.loaded_models) == 0:
            return
        
        # Sort models by last access time
        sorted_models = sorted(
            self.access_times.items(),
            key=lambda x: x[1]
        )
        
        # Remove oldest models until we have enough memory
        memory_usage = self.get_memory_usage()
        if memory_usage["usage_percent"] > 80:  # Clean up if using >80% memory
            logger.info("🧹 Memory cleanup triggered - removing unused models")
            
            # Remove oldest 25% of models
            models_to_remove = int(len(sorted_models) * 0.25) or 1
            
            for i in range(models_to_remove):
                model_name, _ = sorted_models[i]
                self.unload_model(model_name, reason="memory_cleanup")
    
    def unload_model(self, model_name: str, reason: str = "manual"):
        """Unload a specific model"""
        with self._lock:
            if model_name in self.loaded_models:
                model_info = self.loaded_models[model_name]
                del self.loaded_models[model_name]
                del self.access_times[model_name]
                
                # Try to explicitly delete the model
                try:
                    del model_info["model"]
                except:
                    pass
                
                # Force garbage collection
                gc.collect()
                
                memory_usage = self.get_memory_usage()
                logger.info(f"🗑️ Model '{model_name}' unloaded ({reason}). Memory: {memory_usage['used_gb']:.2f}GB")
    
    def get_model_stats(self) -> Dict[str, Any]:
        """Get statistics about loaded models"""
        with self._lock:
            return {
                "loaded_models": list(self.loaded_models.keys()),
                "model_count": len(self.loaded_models),
                "memory_usage": self.get_memory_usage(),
                "model_load_times": self.model_load_times.copy(),
                "access_times": self.access_times.copy()
            }

# Global memory guard instance
_memory_guard: Optional[MemoryGuard] = None

def get_memory_guard() -> MemoryGuard:
    """Get the global memory guard instance"""
    global _memory_guard
    if _memory_guard is None:
        _memory_guard = MemoryGuard()
    return _memory_guard

def memory_guard(required_gb: float = 1.0):
    """Decorator to ensure enough memory is available before function execution"""
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            guard = get_memory_guard()
            if not guard.can_load_model(func.__name__, required_gb):
                raise MemoryError(f"Insufficient memory to execute {func.__name__}. Need {required_gb}GB.")
            
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logger.error(f"Memory-guarded function {func.__name__} failed: {e}")
                raise
        return wrapper
    return decorator

def lazy_load(model_name: str, loader_func: Callable, size_gb: float = 1.0):
    """Lazy loading wrapper for models"""
    def get_model():
        guard = get_memory_guard()
        
        # Check if model is already loaded
        model = guard.get_model(model_name)
        if model is not None:
            return model
        
        # Check if we can load the model
        if not guard.can_load_model(model_name, size_gb):
            raise MemoryError(f"Cannot load model '{model_name}': insufficient memory")
        
        # Load the model
        try:
            logger.info(f"🔄 Lazy loading model: {model_name}")
            model = loader_func()
            guard.register_model(model_name, model, size_gb)
            return model
        except Exception as e:
            logger.error(f"❌ Failed to load model '{model_name}': {e}")
            raise
    
    return get_model

@contextmanager
def memory_context(operation_name: str, max_memory_gb: float = 2.0):
    """Context manager for memory-intensive operations"""
    guard = get_memory_guard()
    initial_memory = guard.get_memory_usage()
    
    try:
        logger.info(f"🚀 Starting {operation_name}. Initial memory: {initial_memory['used_gb']:.2f}GB")
        yield guard
    finally:
        final_memory = guard.get_memory_usage()
        memory_diff = final_memory['used_gb'] - initial_memory['used_gb']
        
        logger.info(f"✅ Completed {operation_name}. Memory change: {memory_diff:+.2f}GB (final: {final_memory['used_gb']:.2f}GB)")
        
        # Trigger cleanup if memory usage is high
        if final_memory["usage_percent"] > 85:
            guard._cleanup_unused_models()

def optimize_memory():
    """Force memory optimization"""
    guard = get_memory_guard()
    
    # Clean up unused models
    guard._cleanup_unused_models()
    
    # Force garbage collection
    gc.collect()
    
    # Log final state
    memory_usage = guard.get_memory_usage()
    logger.info(f"🧹 Memory optimization complete. Usage: {memory_usage['used_gb']:.2f}GB ({memory_usage['usage_percent']:.1f}%)")
    
    return memory_usage
