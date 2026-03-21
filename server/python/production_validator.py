"""
PRODUCTION VALIDATION TEST
Final comprehensive validation for SatyaAI production readiness
"""

import logging
import asyncio
import time
import requests
import hashlib
from typing import Dict, Any, List, Optional
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

class ProductionValidator:
    """PRODUCTION: Comprehensive production validation system"""
    
    def __init__(self):
        self.validation_results = {
            "timestamp": datetime.utcnow().isoformat(),
            "overall_status": "UNKNOWN",
            "checks": {},
            "critical_failures": [],
            "warnings": [],
            "recommendations": []
        }
        
        # Validation endpoints
        self.endpoints = {
            "python_health": "http://localhost:8000/health/detectors",
            "node_health": "http://localhost:5001/health",
            "image_analysis": "http://localhost:8000/unified/image",
            "video_analysis": "http://localhost:8000/unified/video", 
            "audio_analysis": "http://localhost:8000/unified/audio"
        }
        
        # Test files
        self.test_files = {
            "image": "e:/SATYA-V-2.0/test_image.jpg",
            "deepfake": "e:/SATYA-V-2.0/test_deepfake_image.jpg"
        }
        
        # Validation thresholds
        self.thresholds = {
            "response_time_max_ms": 10000,  # 10 seconds
            "success_rate_min": 0.95,        # 95%
            "memory_max_percent": 85.0,
            "cpu_max_percent": 90.0,
            "min_confidence": 0.1,
            "max_confidence": 1.0
        }
    
    async def run_full_validation(self) -> Dict[str, Any]:
        """Run comprehensive production validation"""
        logger.info("🚀 PRODUCTION: Starting comprehensive validation")
        
        try:
            # PRODUCTION: 1. Service Availability Check
            await self._check_service_availability()
            
            # PRODUCTION: 2. Model Validation Check
            await self._check_model_validation()
            
            # PRODUCTION: 3. Security Validation Check
            await self._check_security_validation()
            
            # PRODUCTION: 4. Performance Validation Check
            await self._check_performance_validation()
            
            # PRODUCTION: 5. End-to-End Analysis Check
            await self._check_end_to_end_analysis()
            
            # PRODUCTION: 6. Error Handling Check
            await self._check_error_handling()
            
            # PRODUCTION: 7. Consistency Validation Check
            await self._check_consistency_validation()
            
            # PRODUCTION: 8. Final Assessment
            self._calculate_final_status()
            
            logger.info("✅ PRODUCTION: Validation completed")
            return self.validation_results
            
        except Exception as e:
            logger.error(f"❌ PRODUCTION: Validation failed: {e}")
            self.validation_results["overall_status"] = "VALIDATION_FAILED"
            self.validation_results["critical_failures"].append(f"Validation error: {str(e)}")
            return self.validation_results
    
    async def _check_service_availability(self):
        """Check if all services are available"""
        logger.info("🔍 PRODUCTION: Checking service availability")
        
        check_result = {
            "status": "PASS",
            "services": {},
            "issues": []
        }
        
        # Check Python service
        try:
            response = requests.get(self.endpoints["python_health"], timeout=5)
            if response.status_code == 200:
                health_data = response.json()
                check_result["services"]["python"] = {
                    "status": "UP",
                    "response_time_ms": (time.time() - time.time()) * 1000,  # Placeholder
                    "details": health_data
                }
            else:
                check_result["services"]["python"] = {
                    "status": "ERROR",
                    "status_code": response.status_code
                }
                check_result["issues"].append("Python service returned error status")
        except Exception as e:
            check_result["services"]["python"] = {
                "status": "DOWN",
                "error": str(e)
            }
            check_result["issues"].append("Python service is not responding")
        
        # Check Node service
        try:
            response = requests.get(self.endpoints["node_health"], timeout=5)
            if response.status_code == 200:
                check_result["services"]["node"] = {
                    "status": "UP",
                    "response_time_ms": (time.time() - time.time()) * 1000,  # Placeholder
                    "details": response.json()
                }
            else:
                check_result["services"]["node"] = {
                    "status": "ERROR",
                    "status_code": response.status_code
                }
                check_result["issues"].append("Node service returned error status")
        except Exception as e:
            check_result["services"]["node"] = {
                "status": "DOWN",
                "error": str(e)
            }
            check_result["issues"].append("Node service is not responding")
        
        # Determine overall status
        if check_result["issues"]:
            check_result["status"] = "FAIL"
            self.validation_results["critical_failures"].extend(check_result["issues"])
        
        self.validation_results["checks"]["service_availability"] = check_result
        logger.info(f"✅ PRODUCTION: Service availability check: {check_result['status']}")
    
    async def _check_model_validation(self):
        """Check model validation and availability"""
        logger.info("🔍 PRODUCTION: Checking model validation")
        
        check_result = {
            "status": "PASS",
            "models": {},
            "issues": []
        }
        
        try:
            # Get health status to check models
            response = requests.get(self.endpoints["python_health"], timeout=10)
            if response.status_code == 200:
                health_data = response.json()
                
                # Check image models
                if "detectors" in health_data:
                    detectors = health_data["detectors"]
                    
                    for detector_type, detector_info in detectors.items():
                        model_status = detector_info.get("status", "unknown")
                        
                        if detector_type == "image":
                            models_loaded = detector_info.get("models_loaded", 0)
                            check_result["models"]["image"] = {
                                "status": model_status,
                                "models_loaded": models_loaded,
                                "available": models_loaded > 0
                            }
                            
                            if models_loaded == 0:
                                check_result["issues"].append("No image models loaded")
                        
                        elif detector_type == "video":
                            check_result["models"]["video"] = {
                                "status": model_status,
                                "dependency": detector_info.get("dependency"),
                                "available": model_status == "healthy"
                            }
                            
                            if model_status != "healthy":
                                check_result["issues"].append("Video detector not healthy")
                        
                        elif detector_type == "audio":
                            model_loaded = detector_info.get("model_loaded", False)
                            check_result["models"]["audio"] = {
                                "status": model_status,
                                "model_loaded": model_loaded,
                                "available": model_loaded
                            }
                            
                            if not model_loaded:
                                check_result["issues"].append("Audio model not loaded")
                
                # Check system health
                if "system_health" in health_data:
                    system_health = health_data["system_health"]
                    
                    for component, health in system_health.items():
                        if health.get("status") in ["critical", "error"]:
                            check_result["issues"].append(f"Component {component} in {health.get('status')} state")
            
        except Exception as e:
            check_result["issues"].append(f"Model validation check failed: {str(e)}")
        
        # Determine overall status
        if check_result["issues"]:
            check_result["status"] = "FAIL"
            self.validation_results["critical_failures"].extend(check_result["issues"])
        
        self.validation_results["checks"]["model_validation"] = check_result
        logger.info(f"✅ PRODUCTION: Model validation check: {check_result['status']}")
    
    async def _check_security_validation(self):
        """Check security measures are in place"""
        logger.info("🔍 PRODUCTION: Checking security validation")
        
        check_result = {
            "status": "PASS",
            "security_measures": {},
            "issues": []
        }
        
        # Check for security headers
        try:
            response = requests.get(self.endpoints["python_health"], timeout=5)
            
            security_headers = {
                "x-content-type-options": response.headers.get("X-Content-Type-Options"),
                "x-frame-options": response.headers.get("X-Frame-Options"),
                "x-xss-protection": response.headers.get("X-XSS-Protection"),
                "strict-transport-security": response.headers.get("Strict-Transport-Security")
            }
            
            check_result["security_measures"]["headers"] = security_headers
            
            # Check if basic security headers are present
            missing_headers = []
            for header, value in security_headers.items():
                if not value:
                    missing_headers.append(header)
            
            if missing_headers:
                check_result["issues"].append(f"Missing security headers: {missing_headers}")
        
        except Exception as e:
            check_result["issues"].append(f"Security validation check failed: {str(e)}")
        
        # Check for file validation
        try:
            test_file = self.test_files.get("image")
            if test_file and Path(test_file).exists():
                with open(test_file, 'rb') as f:
                    files = {'file': f}
                    data = {
                        'job_id': 'security_test',
                        'user_id': 'validator'
                    }
                    
                    response = requests.post(
                        self.endpoints["image_analysis"],
                        files=files,
                        data=data,
                        timeout=10
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        if result.get("status") == "success":
                            check_result["security_measures"]["file_validation"] = "WORKING"
                        else:
                            check_result["issues"].append("File validation returned error")
                    else:
                        check_result["issues"].append(f"File validation failed with status {response.status_code}")
            else:
                check_result["issues"].append("Test image file not found")
        
        except Exception as e:
            check_result["issues"].append(f"File validation test failed: {str(e)}")
        
        # Determine overall status
        if check_result["issues"]:
            check_result["status"] = "FAIL"
            self.validation_results["warnings"].extend(check_result["issues"])
        
        self.validation_results["checks"]["security_validation"] = check_result
        logger.info(f"✅ PRODUCTION: Security validation check: {check_result['status']}")
    
    async def _check_performance_validation(self):
        """Check performance metrics"""
        logger.info("🔍 PRODUCTION: Checking performance validation")
        
        check_result = {
            "status": "PASS",
            "performance_metrics": {},
            "issues": []
        }
        
        try:
            # Test response times
            response_times = []
            
            for i in range(5):  # 5 test requests
                start_time = time.time()
                response = requests.get(self.endpoints["python_health"], timeout=10)
                end_time = time.time()
                
                response_times.append((end_time - start_time) * 1000)
            
            avg_response_time = sum(response_times) / len(response_times)
            max_response_time = max(response_times)
            
            check_result["performance_metrics"]["response_times"] = {
                "avg_ms": avg_response_time,
                "max_ms": max_response_time,
                "min_ms": min(response_times),
                "samples": len(response_times)
            }
            
            if max_response_time > self.thresholds["response_time_max_ms"]:
                check_result["issues"].append(f"Response time too high: {max_response_time:.2f}ms")
            
            # Check system resources if available
            response = requests.get(self.endpoints["python_health"], timeout=5)
            if response.status_code == 200:
                health_data = response.json()
                
                if "system_health" in health_data:
                    system_health = health_data["system_health"]
                    
                    # Check memory
                    memory_check = system_health.get("memory", {})
                    if memory_check.get("usage_percent", 0) > self.thresholds["memory_max_percent"]:
                        check_result["issues"].append(f"High memory usage: {memory_check.get('usage_percent')}%")
                    
                    # Check CPU
                    cpu_check = system_health.get("cpu", {})
                    if cpu_check.get("usage_percent", 0) > self.thresholds["cpu_max_percent"]:
                        check_result["issues"].append(f"High CPU usage: {cpu_check.get('usage_percent')}%")
                    
                    check_result["performance_metrics"]["system_resources"] = {
                        "memory": memory_check,
                        "cpu": cpu_check
                    }
        
        except Exception as e:
            check_result["issues"].append(f"Performance validation check failed: {str(e)}")
        
        # Determine overall status
        if check_result["issues"]:
            check_result["status"] = "FAIL"
            self.validation_results["warnings"].extend(check_result["issues"])
        
        self.validation_results["checks"]["performance_validation"] = check_result
        logger.info(f"✅ PRODUCTION: Performance validation check: {check_result['status']}")
    
    async def _check_end_to_end_analysis(self):
        """Check end-to-end analysis functionality"""
        logger.info("🔍 PRODUCTION: Checking end-to-end analysis")
        
        check_result = {
            "status": "PASS",
            "analysis_tests": {},
            "issues": []
        }
        
        # Test image analysis
        test_file = self.test_files.get("image")
        if test_file and Path(test_file).exists():
            try:
                with open(test_file, 'rb') as f:
                    files = {'file': f}
                    data = {
                        'job_id': 'e2e_test',
                        'user_id': 'validator'
                    }
                    
                    start_time = time.time()
                    response = requests.post(
                        self.endpoints["image_analysis"],
                        files=files,
                        data=data,
                        timeout=30
                    )
                    end_time = time.time()
                    
                    if response.status_code == 200:
                        result = response.json()
                        
                        # Validate response format
                        validation_issues = self._validate_response_format(result)
                        if validation_issues:
                            check_result["issues"].extend(validation_issues)
                        
                        check_result["analysis_tests"]["image"] = {
                            "status": "SUCCESS",
                            "response_time_ms": (end_time - start_time) * 1000,
                            "prediction": result.get("prediction"),
                            "confidence": result.get("confidence"),
                            "model_used": result.get("model_used"),
                            "verified": result.get("verified", False)
                        }
                        
                        # Check confidence range
                        confidence = result.get("confidence", 0)
                        if confidence < self.thresholds["min_confidence"] or confidence > self.thresholds["max_confidence"]:
                            check_result["issues"].append(f"Confidence out of range: {confidence}")
                        
                    else:
                        check_result["analysis_tests"]["image"] = {
                            "status": "FAILED",
                            "status_code": response.status_code,
                            "error": response.text
                        }
                        check_result["issues"].append(f"Image analysis failed: {response.status_code}")
                        
            except Exception as e:
                check_result["analysis_tests"]["image"] = {
                    "status": "ERROR",
                    "error": str(e)
                }
                check_result["issues"].append(f"Image analysis test failed: {str(e)}")
        else:
            check_result["issues"].append("Test image file not found")
        
        # Determine overall status
        if check_result["issues"]:
            check_result["status"] = "FAIL"
            self.validation_results["critical_failures"].extend(check_result["issues"])
        
        self.validation_results["checks"]["end_to_end_analysis"] = check_result
        logger.info(f"✅ PRODUCTION: End-to-end analysis check: {check_result['status']}")
    
    def _validate_response_format(self, response: Dict[str, Any]) -> List[str]:
        """Validate response format matches trust mode"""
        issues = []
        
        required_fields = ["status", "prediction", "confidence", "model_used", "verified"]
        
        for field in required_fields:
            if field not in response:
                issues.append(f"Missing required field: {field}")
        
        if response.get("status") not in ["success", "error"]:
            issues.append(f"Invalid status: {response.get('status')}")
        
        if response.get("prediction") not in ["real", "fake", "uncertain"]:
            issues.append(f"Invalid prediction: {response.get('prediction')}")
        
        confidence = response.get("confidence", 0)
        if not isinstance(confidence, (int, float)) or confidence < 0 or confidence > 1:
            issues.append(f"Invalid confidence: {confidence}")
        
        return issues
    
    async def _check_error_handling(self):
        """Check error handling mechanisms"""
        logger.info("🔍 PRODUCTION: Checking error handling")
        
        check_result = {
            "status": "PASS",
            "error_tests": {},
            "issues": []
        }
        
        # Test with invalid file
        try:
            files = {'file': ('invalid.jpg', b'invalid content', 'image/jpeg')}
            data = {
                'job_id': 'error_test',
                'user_id': 'validator'
            }
            
            response = requests.post(
                self.endpoints["image_analysis"],
                files=files,
                data=data,
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                
                # Should return error response
                if result.get("status") == "error":
                    check_result["error_tests"]["invalid_file"] = {
                        "status": "HANDLED",
                        "error_code": result.get("error_code"),
                        "message": result.get("message")
                    }
                else:
                    check_result["issues"].append("Invalid file should return error status")
                    check_result["error_tests"]["invalid_file"] = {
                        "status": "NOT_HANDLED",
                        "response": result
                    }
            else:
                check_result["error_tests"]["invalid_file"] = {
                    "status": "HTTP_ERROR",
                    "status_code": response.status_code
                }
                
        except Exception as e:
            check_result["error_tests"]["invalid_file"] = {
                "status": "ERROR",
                "error": str(e)
            }
        
        # Test with empty file
        try:
            files = {'file': ('empty.jpg', b'', 'image/jpeg')}
            data = {
                'job_id': 'empty_test',
                'user_id': 'validator'
            }
            
            response = requests.post(
                self.endpoints["image_analysis"],
                files=files,
                data=data,
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                
                if result.get("status") == "error":
                    check_result["error_tests"]["empty_file"] = {
                        "status": "HANDLED",
                        "error_code": result.get("error_code")
                    }
                else:
                    check_result["issues"].append("Empty file should return error status")
                    
        except Exception as e:
            check_result["error_tests"]["empty_file"] = {
                "status": "ERROR",
                "error": str(e)
            }
        
        # Determine overall status
        if check_result["issues"]:
            check_result["status"] = "FAIL"
            self.validation_results["warnings"].extend(check_result["issues"])
        
        self.validation_results["checks"]["error_handling"] = check_result
        logger.info(f"✅ PRODUCTION: Error handling check: {check_result['status']}")
    
    async def _check_consistency_validation(self):
        """Check output consistency"""
        logger.info("🔍 PRODUCTION: Checking consistency validation")
        
        check_result = {
            "status": "PASS",
            "consistency_tests": {},
            "issues": []
        }
        
        test_file = self.test_files.get("image")
        if test_file and Path(test_file).exists():
            try:
                # Run same analysis multiple times
                results = []
                
                for i in range(3):
                    with open(test_file, 'rb') as f:
                        files = {'file': f}
                        data = {
                            'job_id': f'consistency_test_{i}',
                            'user_id': 'validator'
                        }
                        
                        response = requests.post(
                            self.endpoints["image_analysis"],
                            files=files,
                            data=data,
                            timeout=30
                        )
                        
                        if response.status_code == 200:
                            result = response.json()
                            results.append(result)
                        else:
                            check_result["issues"].append(f"Analysis {i+1} failed: {response.status_code}")
                
                if len(results) >= 2:
                    # Check consistency
                    predictions = [r.get("prediction") for r in results]
                    confidences = [r.get("confidence") for r in results]
                    models_used = [r.get("model_used") for r in results]
                    
                    # Check if predictions are consistent
                    prediction_consistent = len(set(predictions)) == 1
                    
                    # Check if models are consistent
                    model_consistent = len(set(models_used)) == 1
                    
                    # Check confidence variance
                    confidence_variance = max(confidences) - min(confidences)
                    
                    check_result["consistency_tests"]["prediction"] = {
                        "consistent": prediction_consistent,
                        "predictions": predictions
                    }
                    
                    check_result["consistency_tests"]["model"] = {
                        "consistent": model_consistent,
                        "models": models_used
                    }
                    
                    check_result["consistency_tests"]["confidence"] = {
                        "variance": confidence_variance,
                        "values": confidences
                    }
                    
                    if not prediction_consistent:
                        check_result["issues"].append("Inconsistent predictions for same file")
                    
                    if confidence_variance > 0.1:  # 10% variance threshold
                        check_result["issues"].append(f"High confidence variance: {confidence_variance:.3f}")
                
            except Exception as e:
                check_result["issues"].append(f"Consistency test failed: {str(e)}")
        else:
            check_result["issues"].append("Test image file not found")
        
        # Determine overall status
        if check_result["issues"]:
            check_result["status"] = "FAIL"
            self.validation_results["warnings"].extend(check_result["issues"])
        
        self.validation_results["checks"]["consistency_validation"] = check_result
        logger.info(f"✅ PRODUCTION: Consistency validation check: {check_result['status']}")
    
    def _calculate_final_status(self):
        """Calculate final validation status"""
        critical_count = len(self.validation_results["critical_failures"])
        warning_count = len(self.validation_results["warnings"])
        
        if critical_count > 0:
            self.validation_results["overall_status"] = "NOT_READY"
            self.validation_results["recommendations"].append(
                f"Fix {critical_count} critical failures before production deployment"
            )
        elif warning_count > 5:
            self.validation_results["overall_status"] = "READY_WITH_WARNINGS"
            self.validation_results["recommendations"].append(
                f"Address {warning_count} warnings for optimal performance"
            )
        else:
            self.validation_results["overall_status"] = "READY"
            self.validation_results["recommendations"].append(
                "System is ready for production deployment"
            )
        
        # Add summary statistics
        self.validation_results["summary"] = {
            "total_checks": len(self.validation_results["checks"]),
            "passed_checks": len([c for c in self.validation_results["checks"].values() if c.get("status") == "PASS"]),
            "failed_checks": len([c for c in self.validation_results["checks"].values() if c.get("status") == "FAIL"]),
            "critical_failures": critical_count,
            "warnings": warning_count
        }

async def run_production_validation() -> Dict[str, Any]:
    """Run production validation"""
    validator = ProductionValidator()
    return await validator.run_full_validation()
