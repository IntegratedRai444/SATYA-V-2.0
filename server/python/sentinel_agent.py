"""
SentinelAgent - Aggregates all detectors for unified analysis
Lightweight wrapper around DetectorSingleton
"""

import logging
from typing import Optional, Dict, Any
from services.detector_singleton import get_detector_singleton

logger = logging.getLogger(__name__)


class ConfidenceLevel:
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class SentinelAgent:
    """
    Lightweight aggregator for all deepfake detectors.
    Delegates to DetectorSingleton for actual detection.
    """

    def __init__(self):
        self.detector_singleton = get_detector_singleton()
        self.image_detector = None
        self.video_detector = None
        self.audio_detector = None
        self.text_nlp_detector = None
        self.multimodal_fusion_detector = None
        self._initialized = False
        logger.info("✅ SentinelAgent initialized")

    def initialize_detectors(self):
        """Initialize all detectors on demand"""
        if self._initialized:
            return

        # Initialize image detector
        if self.image_detector is None:
            self.image_detector = self.detector_singleton.get_detector('image')
            logger.info("✅ SentinelAgent: Image detector attached")

        # Initialize video detector
        if self.video_detector is None:
            self.video_detector = self.detector_singleton.get_detector('video')
            logger.info("✅ SentinelAgent: Video detector attached")

        # Initialize audio detector
        if self.audio_detector is None:
            self.audio_detector = self.detector_singleton.get_detector('audio')
            logger.info("✅ SentinelAgent: Audio detector attached")

        # Initialize text detector
        if self.text_nlp_detector is None:
            self.text_nlp_detector = self.detector_singleton.get_detector('text')
            logger.info("✅ SentinelAgent: Text detector attached")

        self._initialized = True

    def analyze_image(self, image_data: Any, **kwargs) -> Dict[str, Any]:
        """Analyze image for deepfake detection"""
        if self.image_detector is None:
            self.initialize_detectors()
        return self.image_detector.analyze(image_data, **kwargs)

    def analyze_video(self, video_data: Any, **kwargs) -> Dict[str, Any]:
        """Analyze video for deepfake detection"""
        if self.video_detector is None:
            self.initialize_detectors()
        return self.video_detector.detect(video_data, **kwargs)

    def analyze_audio(self, audio_data: Any, **kwargs) -> Dict[str, Any]:
        """Analyze audio for deepfake detection"""
        if self.audio_detector is None:
            self.initialize_detectors()
        return self.audio_detector.detect(audio_data, **kwargs)

    def analyze_text(self, text: str, **kwargs) -> Dict[str, Any]:
        """Analyze text for AI generation detection"""
        if self.text_nlp_detector is None:
            self.initialize_detectors()
        return self.text_nlp_detector.detect(text, **kwargs)

    def get_model_status(self) -> Dict[str, Any]:
        """Get status of all models"""
        return {
            "image": self.image_detector is not None,
            "video": self.video_detector is not None,
            "audio": self.audio_detector is not None,
            "text": self.text_nlp_detector is not None,
            "multimodal": self.multimodal_fusion_detector is not None
        }