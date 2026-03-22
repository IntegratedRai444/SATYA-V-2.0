"""
Test script to isolate torch import issues
"""
import logging
import sys
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_torch_import():
    """Test torch import in isolation"""
    try:
        logger.info("Testing torch import...")
        
        # Force CPU mode
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        os.environ['TORCH_DISABLE_CUDA'] = '1'
        
        # Import torch
        import torch
        logger.info(f"✅ PyTorch imported successfully: {torch.__version__}")
        logger.info(f"✅ CUDA available: {torch.cuda.is_available()}")
        
        # Test creating a device
        device = torch.device('cpu')
        logger.info(f"✅ Device created: {device}")
        
        # Test creating a simple tensor
        tensor = torch.randn(1, 3, 224, 224)
        logger.info(f"✅ Tensor created: {tensor.shape}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Torch import failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_torch_import()
    if success:
        print("✅ Torch test passed")
    else:
        print("❌ Torch test failed")
