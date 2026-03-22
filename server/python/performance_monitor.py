"""
PRODUCTION PERFORMANCE MONITOR
Comprehensive performance monitoring and optimization for SatyaAI
"""

import logging
import time
import psutil
import threading
import asyncio
from typing import Dict, Any, List, Optional, Callable
from datetime import datetime, timedelta
from collections import deque, defaultdict
from dataclasses import dataclass, field
from contextlib import contextmanager
import gc
import numpy as np

# CRITICAL FIX: Make torch import conditional to avoid CUDA issues
try:
    import torch
    TORCH_AVAILABLE = True
except (ImportError, NameError) as e:
    logger = logging.getLogger(__name__)
    logger.warning(f"PyTorch not available in performance_monitor: {e}")
    torch = None
    TORCH_AVAILABLE = False

logger = logging.getLogger(__name__)

@dataclass
class PerformanceMetrics:
    """Performance metrics data structure"""
    timestamp: float
    cpu_percent: float
    memory_percent: float
    memory_used_mb: float
    gpu_memory_used_mb: float = 0.0
    gpu_utilization: float = 0.0
    active_threads: int = 0
    response_time_ms: float = 0.0
    request_count: int = 0
    error_count: int = 0

@dataclass
class RequestMetrics:
    """Individual request metrics"""
    start_time: float
    end_time: float
    duration_ms: float
    endpoint: str
    method: str
    status_code: int
    memory_peak_mb: float
    gpu_peak_mb: float = 0.0
    model_used: str = ""
    file_size_mb: float = 0.0

class MemoryManager:
    """PRODUCTION: Advanced memory management and optimization"""
    
    def __init__(self):
        self.memory_pools = {}
        self.allocation_stats = defaultdict(int)
        self.cleanup_threshold = 0.8  # 80% memory usage triggers cleanup
        self.last_cleanup = time.time()
        self.cleanup_interval = 300  # 5 minutes
        
    @contextmanager
    def monitor_memory(self, operation_name: str):
        """Context manager for memory monitoring"""
        initial_memory = psutil.virtual_memory().percent
        initial_gpu_memory = self._get_gpu_memory()
        
        try:
            yield
        finally:
            final_memory = psutil.virtual_memory().percent
            final_gpu_memory = self._get_gpu_memory()
            
            # Record allocation
            self.allocation_stats[operation_name] += 1
            
            # Check if cleanup needed
            if final_memory > self.cleanup_threshold:
                self._perform_cleanup(operation_name)
    
    def _get_gpu_memory(self) -> float:
        """Get GPU memory usage if available"""
        if not TORCH_AVAILABLE or torch is None:
            return 0.0
        try:
            if torch.cuda.is_available():
                return torch.cuda.memory_allocated() / (1024**2)  # MB
        except:
            pass
        return 0.0
    
    def _perform_cleanup(self, trigger_operation: str):
        """Perform memory cleanup"""
        current_time = time.time()
        
        # Rate limit cleanup operations
        if current_time - self.last_cleanup < self.cleanup_interval:
            return
        
        logger.info(f"🧹 PRODUCTION: Memory cleanup triggered by {trigger_operation}")
        
        # Python garbage collection
        collected = gc.collect()
        
        # PyTorch GPU cleanup (only if torch is available)
        if TORCH_AVAILABLE and torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # Log cleanup results
        memory_after = psutil.virtual_memory().percent
        logger.info(f"✅ PRODUCTION: Memory cleanup completed - "
                   f"GC collected {collected} objects, memory: {memory_after:.1f}%")
        
        self.last_cleanup = current_time
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get current memory statistics"""
        memory = psutil.virtual_memory()
        
        stats = {
            "system_memory": {
                "total_mb": memory.total / (1024**2),
                "available_mb": memory.available / (1024**2),
                "used_mb": memory.used / (1024**2),
                "percent": memory.percent
            },
            "gpu_memory": {
                "allocated_mb": self._get_gpu_memory(),
                "available": TORCH_AVAILABLE and torch is not None and torch.cuda.is_available()
            },
            "allocation_stats": dict(self.allocation_stats),
            "last_cleanup": self.last_cleanup
        }
        
        return stats

class RequestTracker:
    """PRODUCTION: Request performance tracking"""
    
    def __init__(self, max_requests: int = 10000):
        self.requests = deque(maxlen=max_requests)
        self.active_requests = {}
        self.endpoint_stats = defaultdict(list)
        self.lock = threading.Lock()
        
    def start_request(self, request_id: str, endpoint: str, method: str) -> float:
        """Start tracking a request"""
        start_time = time.time()
        
        with self.lock:
            self.active_requests[request_id] = {
                "start_time": start_time,
                "endpoint": endpoint,
                "method": method,
                "memory_start": psutil.virtual_memory().used,
                "gpu_start": self._get_gpu_memory()
            }
        
        return start_time
    
    def end_request(
        self,
        request_id: str,
        status_code: int,
        model_used: str = "",
        file_size_mb: float = 0.0
    ) -> RequestMetrics:
        """End tracking a request"""
        end_time = time.time()
        
        with self.lock:
            if request_id not in self.active_requests:
                logger.warning(f"Request {request_id} not found in active requests")
                return None
            
            request_data = self.active_requests.pop(request_id)
            
            # Calculate metrics
            duration_ms = (end_time - request_data["start_time"]) * 1000
            memory_peak = (psutil.virtual_memory().used - request_data["memory_start"]) / (1024**2)
            gpu_peak = self._get_gpu_memory() - request_data["gpu_start"]
            
            metrics = RequestMetrics(
                start_time=request_data["start_time"],
                end_time=end_time,
                duration_ms=duration_ms,
                endpoint=request_data["endpoint"],
                method=request_data["method"],
                status_code=status_code,
                memory_peak_mb=memory_peak,
                gpu_peak_mb=gpu_peak,
                model_used=model_used,
                file_size_mb=file_size_mb
            )
            
            # Store metrics
            self.requests.append(metrics)
            self.endpoint_stats[request_data["endpoint"]].append(metrics)
            
            # Keep only recent endpoint stats
            if len(self.endpoint_stats[request_data["endpoint"]]) > 1000:
                self.endpoint_stats[request_data["endpoint"]] = self.endpoint_stats[request_data["endpoint"]][-500:]
        
        return metrics
    
    def _get_gpu_memory(self) -> float:
        """Get GPU memory usage"""
        if not TORCH_AVAILABLE or torch is None:
            return 0.0
        try:
            if torch.cuda.is_available():
                return torch.cuda.memory_allocated() / (1024**2)
        except:
            pass
        return 0.0
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get comprehensive performance statistics"""
        with self.lock:
            if not self.requests:
                return {"message": "No requests tracked yet"}
            
            # Calculate overall statistics
            durations = [r.duration_ms for r in self.requests]
            memory_peaks = [r.memory_peak_mb for r in self.requests]
            
            stats = {
                "total_requests": len(self.requests),
                "active_requests": len(self.active_requests),
                "performance": {
                    "avg_response_time_ms": np.mean(durations),
                    "median_response_time_ms": np.median(durations),
                    "p95_response_time_ms": np.percentile(durations, 95),
                    "p99_response_time_ms": np.percentile(durations, 99),
                    "max_response_time_ms": np.max(durations),
                    "min_response_time_ms": np.min(durations)
                },
                "memory": {
                    "avg_peak_mb": np.mean(memory_peaks),
                    "max_peak_mb": np.max(memory_peaks),
                    "total_peak_mb": np.sum(memory_peaks)
                },
                "status_codes": self._get_status_distribution(),
                "endpoints": self._get_endpoint_stats()
            }
            
            return stats
    
    def _get_status_distribution(self) -> Dict[str, int]:
        """Get HTTP status code distribution"""
        status_counts = defaultdict(int)
        for request in self.requests:
            status_counts[str(request.status_code)] += 1
        return dict(status_counts)
    
    def _get_endpoint_stats(self) -> Dict[str, Any]:
        """Get per-endpoint statistics"""
        endpoint_stats = {}
        
        for endpoint, requests in self.endpoint_stats.items():
            if not requests:
                continue
            
            durations = [r.duration_ms for r in requests]
            memory_peaks = [r.memory_peak_mb for r in requests]
            
            endpoint_stats[endpoint] = {
                "request_count": len(requests),
                "avg_response_time_ms": np.mean(durations),
                "p95_response_time_ms": np.percentile(durations, 95),
                "avg_memory_peak_mb": np.mean(memory_peaks),
                "success_rate": sum(1 for r in requests if 200 <= r.status_code < 300) / len(requests)
            }
        
        return endpoint_stats

class PerformanceMonitor:
    """PRODUCTION: Comprehensive performance monitoring system"""
    
    def __init__(self):
        self.memory_manager = MemoryManager()
        self.request_tracker = RequestTracker()
        self.system_metrics = deque(maxlen=1000)  # Keep last 1000 system metrics
        self.alert_thresholds = {
            "cpu_percent": 90.0,
            "memory_percent": 85.0,
            "response_time_p95": 5000.0,  # 5 seconds
            "error_rate": 0.05  # 5%
        }
        self.monitoring_active = True
        self.monitoring_thread = None
        
    def start_monitoring(self):
        """Start background performance monitoring"""
        if self.monitoring_thread and self.monitoring_thread.is_alive():
            return
        
        self.monitoring_active = True
        self.monitoring_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitoring_thread.start()
        logger.info("✅ PRODUCTION: Performance monitoring started")
    
    def stop_monitoring(self):
        """Stop performance monitoring"""
        self.monitoring_active = False
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=5)
        logger.info("⏹️ PRODUCTION: Performance monitoring stopped")
    
    def _monitor_loop(self):
        """Background monitoring loop"""
        while self.monitoring_active:
            try:
                # Collect system metrics
                metrics = self._collect_system_metrics()
                self.system_metrics.append(metrics)
                
                # Check for alerts
                self._check_alerts(metrics)
                
                # Sleep for monitoring interval
                time.sleep(10)  # Monitor every 10 seconds
                
            except Exception as e:
                logger.error(f"❌ PRODUCTION: Monitoring loop error: {e}")
                time.sleep(30)  # Wait longer on error
    
    def _collect_system_metrics(self) -> PerformanceMetrics:
        """Collect current system metrics"""
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        
        metrics = PerformanceMetrics(
            timestamp=time.time(),
            cpu_percent=cpu_percent,
            memory_percent=memory.percent,
            memory_used_mb=memory.used / (1024**2),
            gpu_memory_used_mb=self.memory_manager._get_gpu_memory(),
            active_threads=threading.active_count(),
            request_count=len(self.request_tracker.requests),
            error_count=self._count_errors()
        )
        
        return metrics
    
    def _count_errors(self) -> int:
        """Count recent errors"""
        recent_time = time.time() - 300  # Last 5 minutes
        return sum(1 for r in self.request_tracker.requests 
                  if r.end_time > recent_time and r.status_code >= 400)
    
    def _check_alerts(self, metrics: PerformanceMetrics):
        """Check for performance alerts"""
        alerts = []
        
        # CPU alert
        if metrics.cpu_percent > self.alert_thresholds["cpu_percent"]:
            alerts.append(f"High CPU usage: {metrics.cpu_percent:.1f}%")
        
        # Memory alert
        if metrics.memory_percent > self.alert_thresholds["memory_percent"]:
            alerts.append(f"High memory usage: {metrics.memory_percent:.1f}%")
        
        # Error rate alert
        if metrics.request_count > 0:
            error_rate = metrics.error_count / metrics.request_count
            if error_rate > self.alert_thresholds["error_rate"]:
                alerts.append(f"High error rate: {error_rate:.2%}")
        
        # Log alerts
        for alert in alerts:
            logger.warning(f"🚨 PRODUCTION: Performance alert - {alert}")
    
    @contextmanager
    def monitor_request(self, request_id: str, endpoint: str, method: str):
        """Context manager for request monitoring"""
        start_time = self.request_tracker.start_request(request_id, endpoint, method)
        
        try:
            with self.memory_manager.monitor_memory(f"request_{endpoint}"):
                yield
        except Exception as e:
            # End request with error status
            self.request_tracker.end_request(request_id, 500)
            raise
        finally:
            # Request completed successfully
            self.request_tracker.end_request(request_id, 200)
    
    def get_comprehensive_stats(self) -> Dict[str, Any]:
        """Get comprehensive performance statistics"""
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "memory": self.memory_manager.get_memory_stats(),
            "requests": self.request_tracker.get_performance_stats(),
            "system": self._get_system_stats(),
            "alerts": self._get_recent_alerts()
        }
    
    def _get_system_stats(self) -> Dict[str, Any]:
        """Get current system statistics"""
        if not self.system_metrics:
            return {}
        
        recent_metrics = list(self.system_metrics)[-10:]  # Last 10 measurements
        
        cpu_values = [m.cpu_percent for m in recent_metrics]
        memory_values = [m.memory_percent for m in recent_metrics]
        
        return {
            "cpu": {
                "current": recent_metrics[-1].cpu_percent if recent_metrics else 0,
                "avg": np.mean(cpu_values),
                "max": np.max(cpu_values)
            },
            "memory": {
                "current": recent_metrics[-1].memory_percent if recent_metrics else 0,
                "avg": np.mean(memory_values),
                "max": np.max(memory_values)
            },
            "active_threads": recent_metrics[-1].active_threads if recent_metrics else 0,
            "uptime": time.time() - (self.system_metrics[0].timestamp if self.system_metrics else time.time())
        }
    
    def _get_recent_alerts(self) -> List[str]:
        """Get recent performance alerts"""
        # This would be enhanced with proper alert storage in production
        return []

# PRODUCTION: Global performance monitor instance
performance_monitor = PerformanceMonitor()

# Convenience functions
def start_performance_monitoring():
    """Start performance monitoring"""
    performance_monitor.start_monitoring()

def stop_performance_monitoring():
    """Stop performance monitoring"""
    performance_monitor.stop_monitoring()

def get_performance_stats() -> Dict[str, Any]:
    """Get performance statistics"""
    return performance_monitor.get_comprehensive_stats()

@contextmanager
def monitor_request(request_id: str, endpoint: str, method: str):
    """Monitor a request"""
    with performance_monitor.monitor_request(request_id, endpoint, method):
        yield

@contextmanager
def monitor_memory(operation_name: str):
    """Monitor memory usage"""
    with performance_monitor.memory_manager.monitor_memory(operation_name):
        yield

# Automatic cleanup decorator
def auto_cleanup(func):
    """Decorator for automatic memory cleanup"""
    def wrapper(*args, **kwargs):
        with monitor_memory(func.__name__):
            return func(*args, **kwargs)
    return wrapper
