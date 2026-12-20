"""
SatyaAI Detectors Package

This package contains various detectors for deepfake analysis.
"""

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Only import for type checking, not at runtime
    from .audio_detector import AudioDetector
    from .image_detector import ImageDetector
    from .text_nlp_detector import TextNLPDetector
    from .video_detector import VideoDetector

# Lazy loading functions to prevent cascading import failures
def get_image_detector():
    """Lazy load ImageDetector"""
    from .image_detector import ImageDetector
    return ImageDetector

def get_video_detector():
    """Lazy load VideoDetector"""
    from .video_detector import VideoDetector
    return VideoDetector

def get_audio_detector():
    """Lazy load AudioDetector"""
    from .audio_detector import AudioDetector
    return AudioDetector

def get_text_nlp_detector():
    """Lazy load TextNLPDetector"""
    from .text_nlp_detector import TextNLPDetector
    return TextNLPDetector

__all__ = [
    # Lazy loading functions
    "get_image_detector",
    "get_video_detector", 
    "get_audio_detector",
    "get_text_nlp_detector",
]
