"""
Test script to check MODEL_DIR path
"""
import logging
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_model_dir():
    """Test what MODEL_DIR resolves to"""
    # Calculate MODEL_DIR the same way as in deepfake_classifier.py
    MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models"
    logger.info(f"MODEL_DIR resolves to: {MODEL_DIR}")
    logger.info(f"MODEL_DIR exists: {MODEL_DIR.exists()}")
    
    # Check for the model file
    model_path = MODEL_DIR / "dfdc_efficientnet_b7"
    logger.info(f"Model path: {model_path}")
    logger.info(f"Model path exists: {model_path.exists()}")
    
    if model_path.exists():
        safetensors_path = model_path / "model.safetensors"
        logger.info(f"Safetensors path: {safetensors_path}")
        logger.info(f"Safetensors exists: {safetensors_path.exists()}")
    
    # List contents of models directory
    if MODEL_DIR.exists():
        logger.info("Contents of models directory:")
        for item in MODEL_DIR.iterdir():
            logger.info(f"  - {item.name}")

if __name__ == "__main__":
    test_model_dir()
