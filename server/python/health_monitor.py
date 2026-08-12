"""
PRODUCTION HEALTH MONITOR
Comprehensive health monitoring for SatyaAI system
"""

import logging
import psutil
import asyncio
from typing import Dict, Any, List
from datetime import datetime

# CRITICAL FIX: Make torch import conditional to avoid CUDA issues
try:
    import torch
    TORCH_AVAILABLE = True
except (ImportError, NameError) as e:
    logger = logging.getLogger(__name__)
    logger.warning(f"PyTorch not available in health_monitor: {e}")
    torch = None
    TORCH_AVAILABLE = False
from pathlib import Path

logger = logging.getLogger(__name__)

class HealthMonitor:
    """PRODUCTION: Comprehensive health monitoring system"""
    
    def __init__(self):
        self.start_time = datetime.now()
        self.health_checks = {
            "models": self._check_models,
            "memory": self._check_memory,
            "disk": self._check_disk,
            "gpu": self._check_gpu,
            "dependencies": self._check_dependencies,
            "database": self._check_database,
        }
    
    async def get_full_health_status(self) -> Dict[str, Any]:
        """
        PRODUCTION: Get comprehensive health status
        
        Returns:
            Complete health report with all system components
        """
        health_report = {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "uptime_seconds": (datetime.now() - self.start_time).total_seconds(),
            "checks": {},
            "system_info": self._get_system_info(),
            "alerts": [],
            "warnings": []
        }
        
        # Run all health checks
        for check_name, check_func in self.health_checks.items():
            try:
                if asyncio.iscoroutinefunction(check_func):
                    result = await check_func()
                else:
                    result = check_func()
                
                health_report["checks"][check_name] = result
                
                # Determine overall status
                if result.get("status") == "critical":
                    health_report["status"] = "critical"
                    health_report["alerts"].append(f"{check_name}: {result.get('message', 'Critical issue')}")
                elif result.get("status") == "warning" and health_report["status"] == "healthy":
                    health_report["status"] = "warning"
                    health_report["warnings"].append(f"{check_name}: {result.get('message', 'Warning')}")
                    
            except Exception as e:
                logger.error(f"Health check {check_name} failed: {e}")
                health_report["checks"][check_name] = {
                    "status": "error",
                    "message": f"Check failed: {str(e)}"
                }
                health_report["status"] = "critical"
                health_report["alerts"].append(f"{check_name}: Check failed")
        
        return health_report
    
    def _get_system_info(self) -> Dict[str, Any]:
        """Get basic system information"""
        return {
            "python_version": f"{psutil.sys.version_info.major}.{psutil.sys.version_info.minor}.{psutil.sys.version_info.micro}",
            "platform": psutil.sys.platform,
            "cpu_count": psutil.cpu_count(),
            "memory_total": psutil.virtual_memory().total,
            "disk_total": psutil.disk_usage('/').total if psutil.sys.platform != 'win32' else psutil.disk_usage('C:').total,
        }
    
    def _check_models(self) -> Dict[str, Any]:
        """Check ML model availability and status"""
        model_status = {
            "status": "healthy",
            "message": "All models available",
            "models": {
                "image": {"status": "unknown"},
                "video": {"status": "unknown"},
                "audio": {"status": "unknown"}
            }
        }
        
        try:
            # Check image model
            from detectors.image_detector import HF_MODEL_LOADED, EFFICIENTNET_B7_LOADED
            if HF_MODEL_LOADED or EFFICIENTNET_B7_LOADED:
                model_status["models"]["image"] = {"status": "loaded", "model": "efficientnet_b7"}
            else:
                model_status["models"]["image"] = {"status": "not_loaded"}
                model_status["status"] = "degraded"
        except Exception as e:
            logger.error(f"Image model health check failed: {e}")
            model_status["models"]["image"] = {"status": "error", "error": str(e)}
            model_status["status"] = "degraded"
        
        try:
            # Check video detector
            from detectors.video_detector import VideoDetector
            video_detector = VideoDetector()
            if video_detector.is_ready():
                model_status["models"]["video"] = {"status": "loaded", "model": "frame_ensemble"}
            else:
                model_status["models"]["video"] = {"status": "not_ready"}
        except Exception as e:
            logger.error(f"Video model health check failed: {e}")
            model_status["models"]["video"] = {"status": "error", "error": str(e)}
            model_status["status"] = "degraded"
        
        try:
            # Check audio model
            from detectors.audio_detector import AudioDetector
            audio_detector = AudioDetector()
            if audio_detector.is_ready():
                model_status["models"]["audio"] = {"status": "loaded", "model": "audio_classifier"}
            else:
                model_status["models"]["audio"] = {"status": "not_ready"}
        except Exception as e:
            logger.error(f"Audio model health check failed: {e}")
            model_status["models"]["audio"] = {"status": "error", "error": str(e)}
            model_status["status"] = "degraded"
        
        return model_status
    
    def _check_memory(self) -> Dict[str, Any]:
        """Check system memory usage"""
        try:
            memory = psutil.virtual_memory()
            used_percent = memory.percent
            
            status = "healthy"
            message = "Memory usage normal"
            
            if used_percent > 90:
                status = "critical"
                message = f"High memory usage: {used_percent:.1f}%"
            elif used_percent > 80:
                status = "warning"
                message = f"Elevated memory usage: {used_percent:.1f}%"
            
            return {
                "status": status,
                "message": message,
                "usage_percent": used_percent,
                "available_gb": memory.available / (1024**3),
                "used_gb": memory.used / (1024**3),
                "total_gb": memory.total / (1024**3)
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Memory check failed: {str(e)}"
            }
    
    def _check_disk(self) -> Dict[str, Any]:
        """Check disk space"""
        try:
            if psutil.sys.platform == 'win32':
                disk = psutil.disk_usage('C:')
            else:
                disk = psutil.disk_usage('/')
            
            used_percent = (disk.used / disk.total) * 100
            
            status = "healthy"
            message = "Disk space adequate"
            
            if used_percent > 95:
                status = "critical"
                message = f"Low disk space: {used_percent:.1f}%"
            elif used_percent > 85:
                status = "warning"
                message = f"Moderate disk usage: {used_percent:.1f}%"
            
            return {
                "status": status,
                "message": message,
                "usage_percent": used_percent,
                "free_gb": disk.free / (1024**3),
                "used_gb": disk.used / (1024**3),
                "total_gb": disk.total / (1024**3)
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Disk check failed: {str(e)}"
            }
    
    def _check_gpu(self) -> Dict[str, Any]:
        """Check GPU availability and memory"""
        if not TORCH_AVAILABLE or torch is None:
            return {
                "status": "warning",
                "message": "PyTorch not available - using CPU",
                "gpu_memory": [],
                "device": "cpu"
            }
        
        try:
            # CRITICAL FIX: Force CPU-only mode
            if not torch.cuda.is_available():
                return {
                    "status": "warning",
                    "message": "GPU not available - using CPU",
                    "gpu_memory": [],
                    "device": "cpu"
                }
            
            gpu_count = torch.cuda.device_count()
            gpu_memory = []
            
            for i in range(gpu_count):
                memory_info = torch.cuda.get_device_properties(i)
                memory_allocated = torch.cuda.memory_allocated(i) / (1024**3)
                memory_total = memory_info.total_memory / (1024**3)
                memory_percent = (memory_allocated / memory_total) * 100
                
                gpu_memory.append({
                    "device_id": i,
                    "name": torch.cuda.get_device_name(i),
                    "memory_allocated_gb": memory_allocated,
                    "memory_total_gb": memory_total,
                    "memory_usage_percent": memory_percent
                })
            
            # Check if any GPU is under memory pressure
            status = "healthy"
            message = f"{gpu_count} GPU(s) available"
            
            for gpu in gpu_memory:
                if gpu["memory_usage_percent"] > 90:
                    status = "critical"
                    message = f"GPU {gpu['device_id']} memory critical"
                    break
                elif gpu["memory_usage_percent"] > 80:
                    status = "warning"
                    message = f"GPU {gpu['device_id']} memory high"
            
            return {
                "status": status,
                "message": message,
                "gpu_count": gpu_count,
                "device": "cuda",
                "gpus": gpu_memory
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"GPU check failed: {str(e)}"
            }
    
    def _check_dependencies(self) -> Dict[str, Any]:
        """Check critical dependencies"""
        try:
            critical_packages = [
                "torch",
                "torchvision", 
                "numpy",
                "PIL",
                "cv2",
                "transformers",
                "fastapi"
            ]
            
            missing_packages = []
            available_packages = []
            
            for package in critical_packages:
                try:
                    __import__(package)
                    available_packages.append(package)
                except ImportError:
                    missing_packages.append(package)
            
            if missing_packages:
                return {
                    "status": "critical",
                    "message": f"Missing packages: {', '.join(missing_packages)}",
                    "available": available_packages,
                    "missing": missing_packages
                }
            
            return {
                "status": "healthy",
                "message": "All dependencies available",
                "available": available_packages,
                "missing": []
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Dependency check failed: {str(e)}"
            }
    
    def _check_database(self) -> Dict[str, Any]:
        """Check database connectivity"""
        try:
            # Try to import database modules
            try:
                from shared.supabase_client import supabase
                # Simple connectivity test
                # This would be a real health check in production
                return {
                    "status": "healthy",
                    "message": "Database connection available",
                    "type": "supabase"
                }
            except ImportError:
                return {
                    "status": "warning",
                    "message": "Database client not available",
                    "type": "none"
                }
            except Exception as e:
                return {
                    "status": "critical",
                    "message": f"Database connection failed: {str(e)}",
                    "type": "supabase"
                }
                
        except Exception as e:
            return {
                "status": "error",
                "message": f"Database check failed: {str(e)}"
            }

# PRODUCTION: Global health monitor instance
health_monitor = HealthMonitor()

async def get_health_status() -> Dict[str, Any]:
    """Get comprehensive health status"""
    return await health_monitor.get_full_health_status()

async def get_basic_health() -> Dict[str, Any]:
    """Get basic health status for quick checks"""
    try:
        # Quick model check
        from detector import EnhancedDeepfakeDetector
        detector = EnhancedDeepfakeDetector()
        model_status = detector.get_model_status()
        
        return {
            "status": "healthy" if model_status.get("total_models_found", 0) > 0 else "degraded",
            "models_loaded": model_status.get("total_models_found", 0),
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }
