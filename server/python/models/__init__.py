"""
SatyaAI Models Package
Enhanced with comprehensive HuggingFace Transformers integration
"""

from typing import TYPE_CHECKING, Optional, Dict, Any, List

if TYPE_CHECKING:
    # Only import for type checking, not at runtime
    from ..legacy_models import XceptionDeepfakeDetector
    from .deepfake_classifier import DeepfakeClassifier
    from .image_model import AdvancedImageDetector as ImageModel
    from .audio_enhanced import AudioDeepfakeDetector as AudioModel
    from .video_model import VideoDeepfakeDetector as VideoModel
    from .text_model import TextDeepfakeDetector, analyze_text_deepfake
    from .multimodal_fusion import MultimodalDeepfakeDetector, analyze_multimodal_deepfake
    from .ensemble_detector import EnsembleDeepfakeDetector as EnsembleDetector

# Model availability flags
MODEL_AVAILABILITY = {
    'xception_detector': False,
    'deepfake_classifier': False,
    'image_model': False,
    'audio_model': False,
    'video_model': False,
    'text_model': False,
    'multimodal_model': False,
    'ensemble_detector': False,
    'transformers': False,
}

# Lazy loading functions with error handling
def get_xception_detector():
    """Lazy load XceptionDeepfakeDetector"""
    try:
        from ..legacy_models import XceptionDeepfakeDetector
        MODEL_AVAILABILITY['xception_detector'] = True
        return XceptionDeepfakeDetector
    except ImportError as e:
        print(f"Warning: XceptionDeepfakeDetector not available: {e}")
        return None

def get_deepfake_classifier():
    """Lazy load DeepfakeClassifier"""
    try:
        from .deepfake_classifier import DeepfakeClassifier
        MODEL_AVAILABILITY['deepfake_classifier'] = True
        return DeepfakeClassifier
    except ImportError as e:
        print(f"Warning: DeepfakeClassifier not available: {e}")
        return None

def get_image_model():
    """Lazy load ImageModel"""
    try:
        from .image_model import AdvancedImageDetector as ImageModel
        MODEL_AVAILABILITY['image_model'] = True
        return ImageModel
    except ImportError as e:
        print(f"Warning: ImageModel not available: {e}")
        return None

def get_audio_model():
    """Lazy load AudioModel"""
    try:
        from .audio_enhanced import AudioDeepfakeDetector as AudioModel
        MODEL_AVAILABILITY['audio_model'] = True
        return AudioModel
    except ImportError as e:
        print(f"Warning: AudioModel not available: {e}")
        return None

def get_video_model():
    """Lazy load VideoModel"""
    try:
        from .video_model import VideoDeepfakeDetector as VideoModel
        MODEL_AVAILABILITY['video_model'] = True
        return VideoModel
    except ImportError as e:
        print(f"Warning: VideoModel not available: {e}")
        return None

def get_text_model():
    """Lazy load TextModel"""
    try:
        from .text_model import TextDeepfakeDetector, analyze_text_deepfake
        MODEL_AVAILABILITY['text_model'] = True
        return TextDeepfakeDetector, analyze_text_deepfake
    except ImportError as e:
        print(f"Warning: TextModel not available: {e}")
        return None, None

def get_multimodal_model():
    """Lazy load MultimodalModel"""
    try:
        from .multimodal_fusion import MultimodalDeepfakeDetector, analyze_multimodal_deepfake
        MODEL_AVAILABILITY['multimodal_model'] = True
        return MultimodalDeepfakeDetector, analyze_multimodal_deepfake
    except ImportError as e:
        print(f"Warning: MultimodalFusion not available: {e}")
        return None, None

def get_ensemble_detector():
    """Lazy load EnsembleDetector"""
    try:
        from .ensemble_detector import EnsembleDeepfakeDetector as EnsembleDetector
        MODEL_AVAILABILITY['ensemble_detector'] = True
        return EnsembleDetector
    except ImportError as e:
        print(f"Warning: EnsembleDetector not available: {e}")
        return None

# Model registry with lazy loading
MODEL_REGISTRY = {
    'deepfake_classifier': lambda: get_deepfake_classifier(),
    'image': lambda: get_image_model(),
    'audio': lambda: get_audio_model(),
    'video': lambda: get_video_model(),
    'text': lambda: get_text_model()[0],
    'multimodal': lambda: get_multimodal_model()[0],
    'ensemble': lambda: get_ensemble_detector(),
}

# Utility functions
def get_available_models() -> List[str]:
    """Get list of available models."""
    available = []
    for name, loader in MODEL_REGISTRY.items():
        try:
            model = loader()
            if model is not None:
                available.append(name)
        except Exception:
            pass
    return available

def create_model(model_type: str, **kwargs):
    """Create a model instance by type."""
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model_class = MODEL_REGISTRY[model_type]()
    if model_class is None:
        raise ValueError(f"Model {model_type} is not available")
    
    return model_class(**kwargs)

def quick_analyze(modality: str, data, **kwargs):
    """Quick analysis function for different modalities."""
    if modality == 'text':
        text_model, analyze_func = get_text_model()
        if text_model and analyze_func:
            return analyze_func(data, **kwargs)
    elif modality == 'multimodal':
        multimodal_model, analyze_func = get_multimodal_model()
        if multimodal_model and analyze_func:
            return analyze_func(**data, **kwargs)
    else:
        raise ValueError(f"Quick analysis not available for modality: {modality}")

def get_model_info() -> Dict[str, Any]:
    """Get information about available models and transformers."""
    # Check transformers availability
    try:
        import transformers
        transformers_available = True
        transformers_version = transformers.__version__
    except ImportError:
        transformers_available = False
        transformers_version = None
    
    return {
        'available_models': get_available_models(),
        'transformers_available': transformers_available,
        'transformers_version': transformers_version,
        'model_registry': {k: v() is not None for k, v in MODEL_REGISTRY.items()},
        'model_availability': MODEL_AVAILABILITY.copy()
    }

def get_detector_by_type(model_type: str, **kwargs):
    """Get a detector by type - alias for create_model for compatibility."""
    return create_model(model_type, **kwargs)

# Export main functions
__all__ = [
    # Lazy loading functions
    'get_xception_detector',
    'get_deepfake_classifier',
    'get_image_model',
    'get_audio_model',
    'get_video_model',
    'get_text_model',
    'get_multimodal_model',
    'get_ensemble_detector',
    # Utility functions
    'get_available_models',
    'create_model',
    'get_detector_by_type',
    'quick_analyze',
    'get_model_info',
    'MODEL_AVAILABILITY',
    'MODEL_REGISTRY'
]

# Version info
__version__ = '2.0.0'
__author__ = 'SatyaAI Team'
__description__ = 'Enhanced deepfake detection models with HuggingFace Transformers'
