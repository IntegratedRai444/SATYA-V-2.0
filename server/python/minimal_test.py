"""
Minimal test to check if torch can be imported and used
"""
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def minimal_test():
    """Minimal torch test without importing any detector files"""
    try:
        logger.info("🔧 Starting minimal torch test...")
        
        # Import torch directly
        import torch
        logger.info(f"✅ PyTorch imported: {torch.__version__}")
        
        # Test basic functionality
        device = torch.device('cpu')
        logger.info(f"✅ Device created: {device}")
        
        # Create a simple model
        model = torch.nn.Linear(10, 2)
        logger.info(f"✅ Model created: {type(model)}")
        
        # Move to device
        model = model.to(device)
        logger.info(f"✅ Model moved to device")
        
        return {
            "status": "success",
            "message": "Minimal torch test passed",
            "torch_version": torch.__version__,
            "device": str(device),
            "model_type": str(type(model))
        }
        
    except Exception as e:
        logger.error(f"❌ Minimal test failed: {e}")
        import traceback
        traceback.print_exc()
        return {
            "status": "error",
            "message": f"Minimal test failed: {str(e)}"
        }

if __name__ == "__main__":
    result = minimal_test()
    print(result)
