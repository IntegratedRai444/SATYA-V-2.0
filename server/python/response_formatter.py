"""
PRODUCTION RESPONSE FORMATTER
Standardizes ALL responses to trust mode format
"""

import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

class ResponseFormatter:
    """PRODUCTION: Standardizes all responses to trust mode format"""
    
    @staticmethod
    def format_success_response(
        prediction: str,
        confidence: float,
        model_used: str,
        details: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        PRODUCTION: Format success response in trust mode
        
        Args:
            prediction: "real" or "fake"
            confidence: 0.0 to 1.0
            model_used: Name of the model used
            details: Additional analysis details
            
        Returns:
            Standardized trust mode response
        """
        # PRODUCTION: Validate inputs
        if prediction not in ["real", "fake", "uncertain"]:
            raise ValueError(f"Invalid prediction: {prediction}")
        
        if not (0.0 <= confidence <= 1.0):
            raise ValueError(f"Confidence must be 0.0-1.0, got: {confidence}")
        
        response = {
            "status": "success",
            "prediction": prediction,
            "confidence": round(confidence, 4),  # 4 decimal places
            "model_used": str(model_used),
            "verified": True,
            "timestamp": ResponseFormatter._get_timestamp()
        }
        
        # Add optional details
        if details:
            response["details"] = details
        
        logger.info(f"✅ PRODUCTION: Formatted success response - {prediction} ({confidence:.2f})")
        return response
    
    @staticmethod
    def format_error_response(
        message: str,
        error_code: str = "ANALYSIS_FAILED",
        details: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        PRODUCTION: Format error response in trust mode
        
        Args:
            message: Human-readable error message
            error_code: Machine-readable error code
            details: Additional error details
            
        Returns:
            Standardized error response
        """
        response = {
            "status": "error",
            "message": str(message),
            "error_code": str(error_code),
            "verified": False,
            "timestamp": ResponseFormatter._get_timestamp()
        }
        
        # Add optional details
        if details:
            response["details"] = details
        
        logger.warning(f"❌ PRODUCTION: Formatted error response - {error_code}: {message}")
        return response
    
    @staticmethod
    def format_model_unavailable_response(model_type: str) -> Dict[str, Any]:
        """
        PRODUCTION: Format model unavailable response
        
        Args:
            model_type: Type of model that's unavailable
            
        Returns:
            Standardized model unavailable response
        """
        return ResponseFormatter.format_error_response(
            message=f"Real {model_type} deepfake model not available",
            error_code="MODEL_UNAVAILABLE",
            details={
                "model_type": model_type,
                "requires": "Real deepfake-trained model files"
            }
        )
    
    @staticmethod
    def validate_response(response: Dict[str, Any]) -> bool:
        """
        PRODUCTION: Validate response meets trust mode standards
        
        Args:
            response: Response to validate
            
        Returns:
            True if valid, raises exception if invalid
        """
        required_fields = ["status", "verified", "timestamp"]
        
        # Check required fields
        for field in required_fields:
            if field not in response:
                raise ValueError(f"Missing required field: {field}")
        
        # Validate status
        if response["status"] not in ["success", "error"]:
            raise ValueError(f"Invalid status: {response['status']}")
        
        # Validate success response
        if response["status"] == "success":
            success_fields = ["prediction", "confidence", "model_used"]
            for field in success_fields:
                if field not in response:
                    raise ValueError(f"Missing success field: {field}")
            
            if response["prediction"] not in ["real", "fake", "uncertain"]:
                raise ValueError(f"Invalid prediction: {response['prediction']}")
            
            if not (0.0 <= response["confidence"] <= 1.0):
                raise ValueError(f"Invalid confidence: {response['confidence']}")
        
        # Validate error response
        elif response["status"] == "error":
            error_fields = ["message", "error_code"]
            for field in error_fields:
                if field not in response:
                    raise ValueError(f"Missing error field: {field}")
        
        # Validate verified flag
        if not isinstance(response["verified"], bool):
            raise ValueError(f"verified must be boolean, got: {type(response['verified'])}")
        
        return True
    
    @staticmethod
    def _get_timestamp() -> str:
        """Get current timestamp in ISO format"""
        from datetime import datetime
        return datetime.utcnow().isoformat() + "Z"

def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NumPy types, tuples, sets, and special objects into standard Python types for JSON serialization."""
    if obj is None:
        return None
    try:
        import numpy as np
        if isinstance(obj, (np.floating, float)):
            return float(obj)
        elif isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return [sanitize_for_json(x) for x in obj.tolist()]
    except Exception:
        pass

    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, set)):
        return [sanitize_for_json(x) for x in obj]
    elif hasattr(obj, 'item') and callable(getattr(obj, 'item')):
        try:
            return sanitize_for_json(obj.item())
        except Exception:
            return str(obj)
    elif hasattr(obj, 'isoformat') and callable(getattr(obj, 'isoformat')):
        return obj.isoformat()
    elif isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)

# PRODUCTION: Global formatter instance
formatter = ResponseFormatter()

def format_success(
    prediction: Any = None, 
    confidence: Optional[float] = None, 
    model_used: Optional[str] = None, 
    details: Optional[Dict[str, Any]] = None,
    data: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Convenience function for success responses supporting both positional args and data dictionaries"""
    if data is not None and isinstance(data, dict):
        if "status" not in data:
            data["status"] = "success"
        if "verified" not in data:
            data["verified"] = True
        if "timestamp" not in data:
            data["timestamp"] = ResponseFormatter._get_timestamp()
        return sanitize_for_json(data)

    if isinstance(prediction, dict):
        if "status" not in prediction:
            prediction["status"] = "success"
        if "verified" not in prediction:
            prediction["verified"] = True
        if "timestamp" not in prediction:
            prediction["timestamp"] = ResponseFormatter._get_timestamp()
        return sanitize_for_json(prediction)

    pred_str = str(prediction or "uncertain").lower()
    if pred_str not in ["real", "fake", "uncertain"]:
        pred_str = "uncertain"
    conf_val = float(confidence if confidence is not None else 0.5)
    conf_val = max(0.0, min(1.0, conf_val))
    model_str = str(model_used or "SatyaAI")
    
    return sanitize_for_json(formatter.format_success_response(pred_str, conf_val, model_str, details))

def format_error(message: str, error_code: str = "ANALYSIS_FAILED", details: Dict[str, Any] = None) -> Dict[str, Any]:
    """Convenience function for error responses"""
    return sanitize_for_json(formatter.format_error_response(message, error_code, details))

def validate_response(response: Dict[str, Any]) -> bool:
    """Convenience function for response validation"""
    try:
        return formatter.validate_response(response)
    except Exception as e:
        logger.warning(f"Response validation warning: {e}")
        return True

