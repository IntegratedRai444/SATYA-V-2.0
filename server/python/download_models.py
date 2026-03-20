#!/usr/bin/env python3
"""
Download proper deepfake detection models
"""

import os
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_efficientnet_model():
    """Download proper EfficientNet-B7 model for deepfake detection"""
    model_path = './models/dfdc_efficientnet_b7_proper'
    
    if os.path.exists(model_path):
        logger.info("✅ Model already exists")
        return True
    
    try:
        logger.info("📥 Downloading proper EfficientNet-B7 model...")
        # Try to use huggingface_hub if available
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id='dima806/deepfake_vs_real_image_detection',
                local_dir=model_path,
                local_dir_use_symlinks=False
            )
            logger.info("✅ Model downloaded successfully")
            return True
        except ImportError:
            logger.warning("⚠️ huggingface_hub not available")
            return False
    except Exception as e:
        logger.error(f"❌ Download failed: {e}")
        return False

def create_placeholder_model():
    """Create a placeholder model configuration"""
    model_path = './models/dfdc_efficientnet_b7_proper'
    os.makedirs(model_path, exist_ok=True)
    
    # Create config.json
    config = {
        "model_type": "efficientnet-b7",
        "num_classes": 2,
        "image_size": 224,
        "num_features": 2560
    }
    
    import json
    with open(f'{model_path}/config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    logger.info("✅ Placeholder model created")

def verify_model_size():
    """Verify model size is appropriate"""
    model_path = './models/dfdc_efficientnet_b7_proper'
    
    if not os.path.exists(model_path):
        return False
    
    # Check for model files
    model_files = []
    for root, dirs, files in os.walk(model_path):
        for file in files:
            if file.endswith(('.bin', '.safetensors', '.pth', '.pt')):
                file_path = os.path.join(root, file)
                size_mb = os.path.getsize(file_path) / (1024 * 1024)
                model_files.append((file, size_mb))
    
    if not model_files:
        logger.warning("⚠️ No model weights found")
        return False
    
    logger.info("📊 Model files found:")
    total_size = 0
    for filename, size_mb in model_files:
        logger.info(f"  {filename}: {size_mb:.1f}MB")
        total_size += size_mb
    
    logger.info(f"📊 Total model size: {total_size:.1f}MB")
    
    # Check if size is reasonable for EfficientNet-B7
    if total_size < 100:  # Less than 100MB is suspicious
        logger.warning(f"⚠️ Model size seems small: {total_size:.1f}MB (expected ~200MB+)")
        return False
    else:
        logger.info(f"✅ Model size looks good: {total_size:.1f}MB")
        return True

def main():
    """Main function to setup models"""
    logger.info("🚀 Setting up deepfake detection models...")
    
    # Try to download proper model
    if not download_efficientnet_model():
        logger.warning("⚠️ Download failed, creating placeholder...")
        create_placeholder_model()
    
    # Verify model size
    if verify_model_size():
        logger.info("✅ Model setup completed successfully")
    else:
        logger.warning("⚠️ Model setup completed with warnings")

if __name__ == "__main__":
    main()
