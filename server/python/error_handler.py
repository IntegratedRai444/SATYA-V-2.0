"""
PRODUCTION ERROR HANDLER
Centralized error handling with strict fail-loud policy
"""

import logging
import traceback
import sys
import functools
import inspect
from typing import Dict, Any, Optional, Type
from datetime import datetime
from enum import Enum

logger = logging.getLogger(__name__)

class ErrorSeverity(Enum):
    """PRODUCTION: Error severity levels"""
    CRITICAL = "critical"    # System cannot continue
    HIGH = "high"           # Major functionality broken
    MEDIUM = "medium"       # Partial functionality affected
    LOW = "low"            # Minor issue, system continues

class ErrorCategory(Enum):
    """PRODUCTION: Error categories for classification"""
    MODEL_LOAD = "model_load"
    INFERENCE = "inference"
    FILE_VALIDATION = "file_validation"
    DATABASE = "database"
    NETWORK = "network"
    SYSTEM = "system"
    SECURITY = "security"
    DEPENDENCY = "dependency"

class ProductionError(Exception):
    """PRODUCTION: Base error class for all production errors"""
    
    def __init__(
        self,
        message: str,
        category: ErrorCategory = ErrorCategory.SYSTEM,
        severity: ErrorSeverity = ErrorSeverity.HIGH,
        details: Optional[Dict[str, Any]] = None,
        cause: Optional[Exception] = None
    ):
        super().__init__(message)
        self.message = message
        self.category = category
        self.severity = severity
        self.details = details or {}
        self.cause = cause
        self.timestamp = datetime.utcnow()
        self.traceback_str = traceback.format_exc() if cause else None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert error to dictionary for logging/API responses"""
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "category": self.category.value,
            "severity": self.severity.value,
            "details": self.details,
            "timestamp": self.timestamp.isoformat(),
            "traceback": self.traceback_str
        }

class ModelLoadError(ProductionError):
    """PRODUCTION: Model loading failures"""
    def __init__(self, message: str, model_name: str = None, **kwargs):
        details = kwargs.pop("details", {})
        if model_name:
            details["model_name"] = model_name
        super().__init__(
            message=message,
            category=ErrorCategory.MODEL_LOAD,
            severity=ErrorSeverity.CRITICAL,
            details=details,
            **kwargs
        )

class InferenceError(ProductionError):
    """PRODUCTION: Inference failures"""
    def __init__(self, message: str, model_name: str = None, **kwargs):
        details = kwargs.pop("details", {})
        if model_name:
            details["model_name"] = model_name
        super().__init__(
            message=message,
            category=ErrorCategory.INFERENCE,
            severity=ErrorSeverity.HIGH,
            details=details,
            **kwargs
        )

class FileValidationError(ProductionError):
    """PRODUCTION: File validation failures"""
    def __init__(self, message: str, filename: str = None, **kwargs):
        details = kwargs.pop("details", {})
        if filename:
            details["filename"] = filename
        super().__init__(
            message=message,
            category=ErrorCategory.FILE_VALIDATION,
            severity=ErrorSeverity.HIGH,
            details=details,
            **kwargs
        )

class DatabaseError(ProductionError):
    """PRODUCTION: Database operation failures"""
    def __init__(self, message: str, operation: str = None, **kwargs):
        details = kwargs.pop("details", {})
        if operation:
            details["operation"] = operation
        super().__init__(
            message=message,
            category=ErrorCategory.DATABASE,
            severity=ErrorSeverity.HIGH,
            details=details,
            **kwargs
        )

class SecurityError(ProductionError):
    """PRODUCTION: Security-related failures"""
    def __init__(self, message: str, threat_type: str = None, **kwargs):
        details = kwargs.pop("details", {})
        if threat_type:
            details["threat_type"] = threat_type
        super().__init__(
            message=message,
            category=ErrorCategory.SECURITY,
            severity=ErrorSeverity.CRITICAL,
            details=details,
            **kwargs
        )

class DependencyError(ProductionError):
    """PRODUCTION: Missing dependency failures"""
    def __init__(self, message: str, dependency: str = None, **kwargs):
        details = kwargs.pop("details", {})
        if dependency:
            details["dependency"] = dependency
        super().__init__(
            message=message,
            category=ErrorCategory.DEPENDENCY,
            severity=ErrorSeverity.CRITICAL,
            details=details,
            **kwargs
        )

class ErrorHandler:
    """PRODUCTION: Centralized error handling with fail-loud policy"""
    
    def __init__(self):
        self.error_counts = {
            category.value: 0 
            for category in ErrorCategory
        }
        self.critical_errors = []
        self.max_critical_errors = 10  # Shutdown after 10 critical errors
    
    def handle_error(
        self,
        error: Exception,
        context: Optional[Dict[str, Any]] = None,
        reraise: bool = True
    ) -> Optional[Dict[str, Any]]:
        """
        PRODUCTION: Handle error with fail-loud policy
        
        Args:
            error: The exception that occurred
            context: Additional context information
            reraise: Whether to reraise the error
            
        Returns:
            Error dictionary for API responses if not reraised
        """
        # Convert to production error if needed
        if not isinstance(error, ProductionError):
            prod_error = ProductionError(
                message=str(error),
                category=ErrorCategory.SYSTEM,
                severity=ErrorSeverity.MEDIUM,
                details={"original_type": type(error).__name__},
                cause=error
            )
        else:
            prod_error = error
        
        # Add context
        if context:
            prod_error.details.update(context)
        
        # Count errors by category
        self.error_counts[prod_error.category.value] += 1
        
        # Log based on severity
        self._log_error(prod_error)
        
        # Handle critical errors
        if prod_error.severity == ErrorSeverity.CRITICAL:
            self._handle_critical_error(prod_error)
        
        # Decide whether to continue or fail
        if prod_error.severity in [ErrorSeverity.CRITICAL, ErrorSeverity.HIGH]:
            if reraise:
                logger.error(f"🚨 PRODUCTION: Reraising {prod_error.severity.value} error - FAIL LOUD")
                raise prod_error
            return prod_error.to_dict()
        
        # For medium/low errors, return error info but continue
        logger.warning(f"⚠️ PRODUCTION: Handling {prod_error.severity.value} error - continuing")
        return prod_error.to_dict() if not reraise else None
    
    def _log_error(self, error: ProductionError):
        """Log error with appropriate level"""
        error_dict = error.to_dict()
        
        if error.severity == ErrorSeverity.CRITICAL:
            logger.critical(f"🚨 CRITICAL ERROR: {error.message}", extra=error_dict)
        elif error.severity == ErrorSeverity.HIGH:
            logger.error(f"❌ HIGH ERROR: {error.message}", extra=error_dict)
        elif error.severity == ErrorSeverity.MEDIUM:
            logger.warning(f"⚠️ MEDIUM ERROR: {error.message}", extra=error_dict)
        else:
            logger.info(f"ℹ️ LOW ERROR: {error.message}", extra=error_dict)
    
    def _handle_critical_error(self, error: ProductionError):
        """Handle critical errors with fail-loud policy"""
        self.critical_errors.append(error)
        
        # Check if we've exceeded critical error threshold
        if len(self.critical_errors) >= self.max_critical_errors:
            logger.critical("🚨 PRODUCTION: CRITICAL ERROR THRESHOLD REACHED - SHUTTING DOWN")
            logger.critical(f"Last {self.max_critical_errors} critical errors:")
            for i, crit_error in enumerate(self.critical_errors[-self.max_critical_errors:], 1):
                logger.critical(f"  {i}. {crit_error.message} ({crit_error.category.value})")
            
            # System shutdown
            logger.critical("🚨 PRODUCTION: EMERGENCY SHUTDOWN INITIATED")
            sys.exit(1)
    
    def get_error_stats(self) -> Dict[str, Any]:
        """Get error statistics for monitoring"""
        return {
            "error_counts": self.error_counts.copy(),
            "critical_errors_count": len(self.critical_errors),
            "critical_errors_remaining": self.max_critical_errors - len(self.critical_errors),
            "last_critical_error": (
                self.critical_errors[-1].to_dict() 
                if self.critical_errors else None
            )
        }
    
    def reset_error_counts(self):
        """Reset error counts (for maintenance)"""
        self.error_counts = {category.value: 0 for category in ErrorCategory}
        self.critical_errors.clear()
        logger.info("🔄 PRODUCTION: Error counts reset")

# PRODUCTION: Global error handler instance
error_handler = ErrorHandler()

def handle_error(
    error: Exception,
    context: Optional[Dict[str, Any]] = None,
    reraise: bool = True
) -> Optional[Dict[str, Any]]:
    """Convenience function for error handling"""
    return error_handler.handle_error(error, context, reraise)

def handle_model_error(error: Exception, model_name: str, context: Optional[Dict[str, Any]] = None):
    """Handle model-specific errors"""
    model_error = ModelLoadError(
        message=str(error),
        model_name=model_name,
        details=context or {}
    )
    return handle_error(model_error, context)

def handle_inference_error(error: Exception, model_name: str, context: Optional[Dict[str, Any]] = None):
    """Handle inference-specific errors"""
    inference_error = InferenceError(
        message=str(error),
        model_name=model_name,
        details=context or {}
    )
    return handle_error(inference_error, context)

def handle_file_error(error: Exception, filename: str, context: Optional[Dict[str, Any]] = None):
    """Handle file validation errors"""
    file_error = FileValidationError(
        message=str(error),
        filename=filename,
        details=context or {}
    )
    return handle_error(file_error, context)

def handle_security_error(error: Exception, threat_type: str, context: Optional[Dict[str, Any]] = None):
    """Handle security-related errors"""
    security_error = SecurityError(
        message=str(error),
        threat_type=threat_type,
        details=context or {}
    )
    return handle_error(security_error, context)

# PRODUCTION: Decorator for automatic error handling
def handle_errors(
    category: ErrorCategory = ErrorCategory.SYSTEM,
    severity: ErrorSeverity = ErrorSeverity.HIGH,
    reraise: bool = True
):
    """Decorator for automatic error handling with async and signature preservation support"""
    def decorator(func):
        if inspect.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    context = {
                        "function": func.__name__,
                        "module": func.__module__,
                        "args_count": len(args),
                        "kwargs_keys": list(kwargs.keys()) if kwargs else []
                    }
                    if category == ErrorCategory.MODEL_LOAD:
                        handle_error(ModelLoadError(str(e), details=context), reraise=reraise)
                    elif category == ErrorCategory.INFERENCE:
                        handle_error(InferenceError(str(e), details=context), reraise=reraise)
                    elif category == ErrorCategory.FILE_VALIDATION:
                        handle_error(FileValidationError(str(e), details=context), reraise=reraise)
                    elif category == ErrorCategory.SECURITY:
                        handle_error(SecurityError(str(e), details=context), reraise=reraise)
                    else:
                        handle_error(e, context, reraise=reraise)
            return async_wrapper
        else:
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    context = {
                        "function": func.__name__,
                        "module": func.__module__,
                        "args_count": len(args),
                        "kwargs_keys": list(kwargs.keys()) if kwargs else []
                    }
                    if category == ErrorCategory.MODEL_LOAD:
                        handle_error(ModelLoadError(str(e), details=context), reraise=reraise)
                    elif category == ErrorCategory.INFERENCE:
                        handle_error(InferenceError(str(e), details=context), reraise=reraise)
                    elif category == ErrorCategory.FILE_VALIDATION:
                        handle_error(FileValidationError(str(e), details=context), reraise=reraise)
                    elif category == ErrorCategory.SECURITY:
                        handle_error(SecurityError(str(e), details=context), reraise=reraise)
                    else:
                        handle_error(e, context, reraise=reraise)
            return wrapper
    return decorator
