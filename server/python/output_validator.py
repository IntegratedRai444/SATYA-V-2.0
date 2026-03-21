"""
PRODUCTION OUTPUT VALIDATOR
Ensures output consistency and validates model predictions
"""

import logging
import hashlib
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime

logger = logging.getLogger(__name__)

class OutputValidator:
    """PRODUCTION: Validates output consistency and model predictions"""
    
    def __init__(self):
        self.prediction_history = []
        self.max_history = 1000  # Keep last 1000 predictions for analysis
        
        # PRODUCTION: Validation thresholds
        self.confidence_range = (0.0, 1.0)  # Confidence must be 0-1
        self.min_confidence_for_prediction = 0.1  # Minimum confidence to make prediction
        self.max_confidence_for_uncertain = 0.6  # Below this, mark as uncertain
        
        # Consistency checks
        self.consecutive_similar_threshold = 5  # Alert if 5+ similar predictions in a row
        self.similarity_threshold = 0.95  # Confidence similarity threshold
        
    def validate_prediction(
        self,
        prediction: str,
        confidence: float,
        model_used: str,
        file_hash: str = None,
        context: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        PRODUCTION: Validate a single prediction for consistency
        
        Args:
            prediction: "real", "fake", or "uncertain"
            confidence: Confidence score (0-1)
            model_used: Name of the model used
            file_hash: Hash of the input file for deduplication
            context: Additional context information
            
        Returns:
            Validation result with consistency checks
        """
        validation_result = {
            "valid": True,
            "warnings": [],
            "errors": [],
            "consistency_checks": {},
            "timestamp": datetime.utcnow().isoformat()
        }
        
        try:
            # PRODUCTION: 1. Validate prediction format
            if prediction not in ["real", "fake", "uncertain"]:
                validation_result["errors"].append(f"Invalid prediction: {prediction}")
                validation_result["valid"] = False
            
            # PRODUCTION: 2. Validate confidence range
            if not (self.confidence_range[0] <= confidence <= self.confidence_range[1]):
                validation_result["errors"].append(
                    f"Confidence {confidence} outside valid range {self.confidence_range}"
                )
                validation_result["valid"] = False
            
            # PRODUCTION: 3. Validate confidence-prediction consistency
            confidence_validation = self._validate_confidence_prediction_consistency(
                prediction, confidence
            )
            validation_result["consistency_checks"]["confidence_prediction"] = confidence_validation
            
            if not confidence_validation["consistent"]:
                validation_result["warnings"].append(confidence_validation["message"])
            
            # PRODUCTION: 4. Check for duplicate predictions (same file)
            if file_hash:
                duplicate_check = self._check_duplicate_prediction(file_hash, prediction, confidence)
                validation_result["consistency_checks"]["duplicate_check"] = duplicate_check
                
                if duplicate_check["is_duplicate"]:
                    validation_result["warnings"].append(
                        f"Duplicate prediction for same file: {duplicate_check['previous_prediction']}"
                    )
            
            # PRODUCTION: 5. Check temporal consistency
            temporal_check = self._check_temporal_consistency(prediction, confidence, model_used)
            validation_result["consistency_checks"]["temporal"] = temporal_check
            
            if temporal_check["anomaly_detected"]:
                validation_result["warnings"].append(temporal_check["message"])
            
            # PRODUCTION: 6. Store prediction for future analysis
            self._store_prediction({
                "prediction": prediction,
                "confidence": confidence,
                "model_used": model_used,
                "file_hash": file_hash,
                "timestamp": datetime.utcnow().isoformat(),
                "context": context or {}
            })
            
            # PRODUCTION: 7. Validate model output consistency
            model_consistency = self._validate_model_consistency(model_used, prediction, confidence)
            validation_result["consistency_checks"]["model_consistency"] = model_consistency
            
            if not model_consistency["consistent"]:
                validation_result["warnings"].append(model_consistency["message"])
            
            logger.info(f"✅ PRODUCTION: Output validation completed - {'VALID' if validation_result['valid'] else 'INVALID'}")
            return validation_result
            
        except Exception as e:
            logger.error(f"❌ PRODUCTION: Output validation failed: {e}")
            validation_result["errors"].append(f"Validation error: {str(e)}")
            validation_result["valid"] = False
            return validation_result
    
    def _validate_confidence_prediction_consistency(
        self, prediction: str, confidence: float
    ) -> Dict[str, Any]:
        """Validate that confidence matches prediction"""
        result = {"consistent": True, "message": ""}
        
        # High confidence should not be uncertain
        if prediction == "uncertain" and confidence > self.max_confidence_for_uncertain:
            result["consistent"] = False
            result["message"] = f"Uncertain prediction with high confidence: {confidence}"
        
        # Very low confidence should be uncertain
        if prediction in ["real", "fake"] and confidence < self.min_confidence_for_prediction:
            result["consistent"] = False
            result["message"] = f"Strong prediction with low confidence: {confidence}"
        
        return result
    
    def _check_duplicate_prediction(
        self, file_hash: str, prediction: str, confidence: float
    ) -> Dict[str, Any]:
        """Check if this file was already analyzed"""
        # Look for same file hash in recent predictions
        for pred in self.prediction_history[-50:]:  # Check last 50 predictions
            if pred.get("file_hash") == file_hash:
                return {
                    "is_duplicate": True,
                    "previous_prediction": pred["prediction"],
                    "previous_confidence": pred["confidence"],
                    "previous_timestamp": pred["timestamp"],
                    "consistent": pred["prediction"] == prediction
                }
        
        return {"is_duplicate": False}
    
    def _check_temporal_consistency(
        self, prediction: str, confidence: float, model_used: str
    ) -> Dict[str, Any]:
        """Check for temporal anomalies in predictions"""
        result = {"anomaly_detected": False, "message": ""}
        
        if len(self.prediction_history) < 5:
            return result
        
        # Check last 5 predictions for similar patterns
        recent_predictions = self.prediction_history[-5:]
        
        # Count similar predictions
        similar_count = 0
        total_confidence = 0
        
        for pred in recent_predictions:
            if pred["prediction"] == prediction:
                similar_count += 1
            total_confidence += pred["confidence"]
        
        # Check if too many similar predictions
        if similar_count >= self.consecutive_similar_threshold:
            avg_confidence = total_confidence / len(recent_predictions)
            
            # Check if confidences are too similar (potential stuck model)
            confidence_variance = np.var([p["confidence"] for p in recent_predictions])
            
            if confidence_variance < 0.01:  # Very low variance
                result["anomaly_detected"] = True
                result["message"] = f"Model appears stuck - {similar_count} identical predictions"
        
        return result
    
    def _validate_model_consistency(
        self, model_used: str, prediction: str, confidence: float
    ) -> Dict[str, Any]:
        """Validate model-specific output patterns"""
        result = {"consistent": True, "message": ""}
        
        # Get model's prediction history
        model_predictions = [
            p for p in self.prediction_history 
            if p.get("model_used") == model_used
        ]
        
        if len(model_predictions) < 10:
            return result  # Not enough data
        
        # Calculate model's average confidence
        avg_confidence = np.mean([p["confidence"] for p in model_predictions])
        
        # Check if current confidence is outlier
        confidence_std = np.std([p["confidence"] for p in model_predictions])
        
        if confidence_std > 0:
            z_score = abs(confidence - avg_confidence) / confidence_std
            
            if z_score > 3:  # More than 3 standard deviations
                result["consistent"] = False
                result["message"] = f"Confidence outlier for {model_used}: {confidence} (avg: {avg_confidence:.2f})"
        
        return result
    
    def _store_prediction(self, prediction_data: Dict[str, Any]):
        """Store prediction for consistency analysis"""
        self.prediction_history.append(prediction_data)
        
        # Keep only recent predictions
        if len(self.prediction_history) > self.max_history:
            self.prediction_history = self.prediction_history[-self.max_history:]
    
    def get_consistency_report(self) -> Dict[str, Any]:
        """Get comprehensive consistency report"""
        if not self.prediction_history:
            return {
                "total_predictions": 0,
                "report_generated": datetime.utcnow().isoformat(),
                "message": "No predictions to analyze"
            }
        
        # Calculate statistics
        total_predictions = len(self.prediction_history)
        predictions_by_type = {}
        confidences = []
        models_used = set()
        
        for pred in self.prediction_history:
            pred_type = pred["prediction"]
            predictions_by_type[pred_type] = predictions_by_type.get(pred_type, 0) + 1
            confidences.append(pred["confidence"])
            models_used.add(pred["model_used"])
        
        # Calculate confidence statistics
        avg_confidence = np.mean(confidences)
        confidence_std = np.std(confidences)
        min_confidence = np.min(confidences)
        max_confidence = np.max(confidences)
        
        # Check for anomalies
        anomalies = self._detect_anomalies()
        
        return {
            "total_predictions": total_predictions,
            "report_generated": datetime.utcnow().isoformat(),
            "prediction_distribution": predictions_by_type,
            "confidence_statistics": {
                "average": avg_confidence,
                "std_deviation": confidence_std,
                "min": min_confidence,
                "max": max_confidence
            },
            "models_used": list(models_used),
            "anomalies_detected": len(anomalies),
            "anomaly_details": anomalies[:5],  # Show first 5 anomalies
            "consistency_score": self._calculate_consistency_score()
        }
    
    def _detect_anomalies(self) -> List[Dict[str, Any]]:
        """Detect prediction anomalies"""
        anomalies = []
        
        for i, pred in enumerate(self.prediction_history):
            anomaly = None
            
            # Confidence outliers
            if i > 10:  # Need some history
                recent_confidences = [p["confidence"] for p in self.prediction_history[i-10:i]]
                avg_recent = np.mean(recent_confidences)
                std_recent = np.std(recent_confidences)
                
                if std_recent > 0:
                    z_score = abs(pred["confidence"] - avg_recent) / std_recent
                    if z_score > 3:
                        anomaly = {
                            "type": "confidence_outlier",
                            "index": i,
                            "confidence": pred["confidence"],
                            "z_score": z_score,
                            "timestamp": pred["timestamp"]
                        }
            
            # Prediction pattern anomalies
            if i > 5 and not anomaly:
                recent_preds = [p["prediction"] for p in self.prediction_history[i-5:i]]
                if all(p == pred["prediction"] for p in recent_preds):
                    anomaly = {
                        "type": "repetitive_pattern",
                        "index": i,
                        "prediction": pred["prediction"],
                        "consecutive_count": 6,
                        "timestamp": pred["timestamp"]
                    }
            
            if anomaly:
                anomalies.append(anomaly)
        
        return anomalies
    
    def _calculate_consistency_score(self) -> float:
        """Calculate overall consistency score (0-1)"""
        if not self.prediction_history:
            return 1.0
        
        # Factors affecting consistency score
        factors = []
        
        # 1. Confidence variance (lower is better)
        confidences = [p["confidence"] for p in self.prediction_history]
        if len(confidences) > 1:
            confidence_variance = np.var(confidences)
            variance_score = max(0, 1 - confidence_variance)  # Normalize to 0-1
            factors.append(variance_score)
        
        # 2. Prediction distribution balance
        pred_counts = {}
        for pred in self.prediction_history:
            pred_type = pred["prediction"]
            pred_counts[pred_type] = pred_counts.get(pred_type, 0) + 1
        
        # Penalize if one prediction dominates (>80%)
        max_ratio = max(pred_counts.values()) / len(self.prediction_history)
        balance_score = 1.0 if max_ratio <= 0.8 else (1.0 - max_ratio + 0.8)
        factors.append(balance_score)
        
        # 3. Anomaly frequency
        anomalies = self._detect_anomalies()
        anomaly_ratio = len(anomalies) / len(self.prediction_history)
        anomaly_score = max(0, 1 - anomaly_ratio * 5)  # Penalize anomalies
        factors.append(anomaly_score)
        
        # Return average of all factors
        return np.mean(factors) if factors else 1.0

# PRODUCTION: Global validator instance
output_validator = OutputValidator()

def validate_prediction(
    prediction: str,
    confidence: float,
    model_used: str,
    file_hash: str = None,
    context: Dict[str, Any] = None
) -> Dict[str, Any]:
    """Convenience function for prediction validation"""
    return output_validator.validate_prediction(prediction, confidence, model_used, file_hash, context)

def get_consistency_report() -> Dict[str, Any]:
    """Get consistency report"""
    return output_validator.get_consistency_report()
