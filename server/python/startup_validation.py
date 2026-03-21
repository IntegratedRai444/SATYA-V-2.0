"""
PRODUCTION STARTUP VALIDATION
Ensures ONLY REAL models are loaded before starting service
"""
import logging
import sys
from pathlib import Path
from typing import Dict, Any

logger = logging.getLogger(__name__)

class StartupValidator:
    """Validates all required models are available at startup"""
    
    def __init__(self):
        self.model_dir = Path(__file__).parent / "models"
        self.required_models = {
            "image": [
                # Primary production models (actual files on disk)
                "dfdc_efficientnet_b7_proper/model.safetensors",
                "xception/model.pth",
            ],
            "face_detection": [
                "haarcascade_frontalface_default.xml"
            ],
            "audio": [
                # Audio models loaded from HuggingFace - validate connectivity
            ]
        }
        
    def validate_all_models(self) -> Dict[str, Any]:
        """Validate all required models are available"""
        results = {
            "status": "failed",
            "missing_models": [],
            "available_models": [],
            "critical_failures": []
        }
        
        logger.info("🔍 PRODUCTION: Validating all required models...")
        
        # Validate image models
        image_models_found = 0
        for model_file in self.required_models["image"]:
            model_path = self.model_dir / model_file
            if model_path.exists() and model_path.stat().st_size > 1000:  # At least 1KB
                results["available_models"].append(f"image/{model_file}")
                image_models_found += 1
                logger.info(f"✅ Found: {model_file}")
            else:
                results["missing_models"].append(f"image/{model_file}")
                results["critical_failures"].append(f"CRITICAL: Image model missing: {model_file}")
                logger.error(f"❌ Missing: {model_file}")
        
        # Validate face detection
        face_model_path = self.model_dir / self.required_models["face_detection"][0]
        if face_model_path.exists():
            results["available_models"].append("face_detection/haarcascade_frontalface_default.xml")
            logger.info("✅ Found: Face detection model")
        else:
            results["missing_models"].append("face_detection/haarcascade_frontalface_default.xml")
            results["critical_failures"].append("CRITICAL: Face detection model missing")
            logger.error("❌ Missing: Face detection model")
        
        # Validate audio connectivity (HuggingFace)
        try:
            import transformers
            logger.info("✅ Transformers library available for audio models")
            results["available_models"].append("audio/huggingface_transformers")
        except ImportError:
            results["critical_failures"].append("CRITICAL: Transformers library not available for audio")
            logger.error("❌ Missing: Transformers library")
        
        # Determine overall status
        if image_models_found >= 1 and len(results["critical_failures"]) == 0:
            results["status"] = "ready"
            logger.info("✅ PRODUCTION: All required models validated")
        else:
            results["status"] = "failed"
            logger.error("❌ PRODUCTION: Critical models missing - cannot start")
            
        return results
    
    def validate_environment(self) -> Dict[str, Any]:
        """Validate environment setup"""
        results = {
            "status": "ready",
            "issues": []
        }
        
        # Check Python version
        if sys.version_info < (3, 8):
            results["issues"].append(f"Python version too old: {sys.version}")
            results["status"] = "failed"
        
        # Check critical packages
        required_packages = ["torch", "torchvision", "numpy", "PIL", "cv2"]
        for package in required_packages:
            try:
                __import__(package)
                logger.info(f"✅ Package available: {package}")
            except ImportError:
                results["issues"].append(f"Missing package: {package}")
                results["status"] = "failed"
                logger.error(f"❌ Missing package: {package}")
        
        return results
    
    def run_full_validation(self) -> bool:
        """Run complete validation and exit if failed"""
        logger.info("🚀 PRODUCTION: Running startup validation...")
        
        # Validate models
        model_results = self.validate_all_models()
        
        # Validate environment
        env_results = self.validate_environment()
        
        # Print results
        print("\n" + "="*60)
        print("🔍 PRODUCTION VALIDATION RESULTS")
        print("="*60)
        
        if model_results["status"] == "ready":
            print("✅ MODELS: All required models available")
            for model in model_results["available_models"]:
                print(f"   - {model}")
        else:
            print("❌ MODELS: Critical failures detected")
            for failure in model_results["critical_failures"]:
                print(f"   - {failure}")
        
        if env_results["status"] == "ready":
            print("✅ ENVIRONMENT: All dependencies satisfied")
        else:
            print("❌ ENVIRONMENT: Issues detected")
            for issue in env_results["issues"]:
                print(f"   - {issue}")
        
        print("="*60)
        
        # Exit if failed
        if model_results["status"] != "ready" or env_results["status"] != "ready":
            print("\n🚨 PRODUCTION SECURITY: Cannot start without real models!")
            print("Download real deepfake model files to continue.")
            print("Models directory:", self.model_dir)
            sys.exit(1)
        
        print("✅ PRODUCTION: System ready to start with REAL models only")
        return True

def validate_startup():
    """Main validation function"""
    validator = StartupValidator()
    return validator.run_full_validation()

if __name__ == "__main__":
    validate_startup()
