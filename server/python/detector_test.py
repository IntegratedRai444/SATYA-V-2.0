"""
Test script to isolate detector creation issues
"""
import logging
import sys
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_detector_creation():
    """Test detector creation in isolation"""
    try:
        logger.info("Testing detector creation...")
        
        # Force CPU mode
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        os.environ['TORCH_DISABLE_CUDA'] = '1'
        
        # Import torch first
        import torch
        logger.info(f"✅ PyTorch imported: {torch.__version__}")
        
        # Import the classifier
        from models.deepfake_classifier import DeepfakeClassifier
        logger.info("✅ DeepfakeClassifier imported")
        
        # Test creating classifier
        classifier = DeepfakeClassifier(model_type="efficientnet", device="cpu")
        logger.info(f"✅ Classifier created with device: {classifier.device}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Detector creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_detector_creation()
    if success:
        print("✅ Detector test passed")
    else:
        print("❌ Detector test failed")
