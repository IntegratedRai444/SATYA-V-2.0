"""
Unified Deepfake Detection System
Integrates Image, Video, and Audio detection with standardized interface
"""

import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from pathlib import Path
from enum import Enum

# Add ModalityType enum
class ModalityType(Enum):
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    TEXT = "text"

from .image_detector import ImageDetector
from .video_detector import VideoDetector  
from .audio_detector import AudioDetector

# Configure logging
logger = logging.getLogger(__name__)

class UnifiedDetector:
    """Unified interface for all deepfake detection modalities"""
    
    def __init__(self, config=None):
        self.config = config or {}
        self.image_detector = None
        self.video_detector = None
        self.audio_detector = None
        
        self.loaded = False
        self._initialize_detectors()
    
    def _initialize_detectors(self):
        """Initialize all detectors"""
        try:
            logger.info("Initializing unified detector system...")
            
            # Initialize image detector with error handling
            try:
                self.image_detector = ImageDetector()
                self.image_ok = self.image_detector.is_ready()
                logger.info(f"Image detector initialized: {self.image_ok}")
            except Exception as e:
                logger.error(f"Failed to initialize image detector: {e}")
                self.image_detector = None
                self.image_ok = False
            
            # Initialize video detector (uses image detector) with error handling
            try:
                if self.image_detector:
                    self.video_detector = VideoDetector(self.image_detector)
                else:
                    self.video_detector = VideoDetector()
                self.video_ok = self.video_detector.is_ready()
                logger.info(f"Video detector initialized: {self.video_ok}")
            except Exception as e:
                logger.error(f"Failed to initialize video detector: {e}")
                self.video_detector = None
                self.video_ok = False
            
            # Initialize audio detector with error handling
            try:
                self.audio_detector = AudioDetector()
                self.audio_ok = self.audio_detector.is_ready()
                logger.info(f"Audio detector initialized: {self.audio_ok}")
            except Exception as e:
                logger.error(f"Failed to initialize audio detector: {e}")
                self.audio_detector = None
                self.audio_ok = False
            
            # Initialize text detector with error handling
            try:
                from detectors.text_nlp_detector import TextNLPDetector
                self.text_detector = TextNLPDetector()
                self.text_ok = self.text_detector.is_ready()
                logger.info(f"Text detector initialized: {self.text_ok}")
            except Exception as e:
                logger.error(f"Failed to initialize text detector: {e}")
                self.text_detector = None
                self.text_ok = False
            
            # PRODUCTION: Check if ALL detectors loaded (strict mode)
            self.loaded = self.image_ok and self.video_ok and self.audio_ok and self.text_ok
            
            if self.loaded:
                logger.info("✅ Unified detector system initialized successfully")
                logger.info(f"Image detector: {'✅' if self.image_ok else '❌'}")
                logger.info(f"Video detector: {'✅' if self.video_ok else '❌'}")
                logger.info(f"Audio detector: {'✅' if self.audio_ok else '❌'}")
                logger.info(f"Text detector: {'✅' if self.text_ok else '❌'}")
            else:
                logger.error("❌ CRITICAL: Not all detectors loaded successfully")
                logger.error(f"Status: Image={self.image_ok}, Video={self.video_ok}, Audio={self.audio_ok}, Text={self.text_ok}")
                raise Exception("CRITICAL: All ML detectors must be initialized - SYSTEM NOT READY")
                
        except Exception as e:
            logger.error(f"Failed to initialize detectors: {e}")
            self.loaded = False
            raise Exception(f"CRITICAL: Cannot initialize detectors: {e}")
    
    def is_ready(self):
        """PRODUCTION: Check if unified detector is ready for inference"""
        return self.loaded and (
            self.image_ok and self.video_ok and 
            self.audio_ok and self.text_ok
        )
    
    def detect_image(self, image_path: str) -> Dict[str, Any]:
        """Detect deepfake in image"""
        try:
            if not self.image_detector or not self.image_ok:
                raise RuntimeError("Image detector not available")
            
            result = self.image_detector.detect(image_path)
            result['modality'] = 'image'
            return result
            
        except Exception as e:
            logger.error(f"Image detection failed: {e}")
            return {
                'modality': 'image',
                'prediction': 'inconclusive',
                'confidence': 0.0,
                'error': str(e),
                'status': 'failed',
                'timestamp': datetime.now().isoformat()
            }
    
    def detect_video(self, video_path: str, max_frames: int = 30) -> Dict[str, Any]:
        """Detect deepfake in video"""
        try:
            if not self.video_detector or not self.video_ok:
                raise RuntimeError("Video detector not available")
            
            result = self.video_detector.detect(video_path, max_frames)
            result['modality'] = 'video'
            return result
            
        except Exception as e:
            logger.error(f"Video detection failed: {e}")
            return {
                'modality': 'video',
                'prediction': 'inconclusive',
                'confidence': 0.0,
                'error': str(e),
                'status': 'failed',
                'timestamp': datetime.now().isoformat()
            }
    
    def detect_audio(self, audio_path: str) -> Dict[str, Any]:
        """Detect deepfake in audio"""
        try:
            if not self.audio_detector or not self.audio_ok:
                raise RuntimeError("Audio detector not available")
            
            result = self.audio_detector.detect(audio_path)
            result['modality'] = 'audio'
            return result
            
        except Exception as e:
            logger.error(f"Audio detection failed: {e}")
            return {
                'modality': 'audio',
                'prediction': 'inconclusive',
                'confidence': 0.0,
                'error': str(e),
                'status': 'failed',
                'timestamp': datetime.now().isoformat()
            }
    
    def detect_text(self, text: str, metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """Detect deepfake in text"""
        try:
            if not self.text_detector or not self.text_ok:
                raise RuntimeError("Text detector not available")
            
            result = self.text_detector.detect(text, metadata)
            result['modality'] = 'text'
            return result
            
        except Exception as e:
            logger.error(f"Text detection failed: {e}")
            return {
                'modality': 'text',
                'prediction': 'inconclusive',
                'confidence': 0.0,
                'error': str(e),
                'status': 'failed',
                'timestamp': datetime.now().isoformat()
            }
    
    def detect(self, file_path: str, modality: str = None, **kwargs) -> Dict[str, Any]:
        """
        Auto-detect modality and run appropriate detector
        
        Args:
            file_path: Path to file
            modality: Force specific modality ('image', 'video', 'audio')
            **kwargs: Additional parameters (e.g., max_frames for video)
            
        Returns:
            Detection result
        """
        start_time = time.time()
        
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")
            
            # Auto-detect modality if not specified
            if modality is None:
                modality = self._detect_modality(file_path)
            
            logger.info(f"Processing {modality} file: {file_path}")
            
            # Route to appropriate detector
            if modality == 'image':
                return self.detect_image(file_path)
            elif modality == 'video':
                max_frames = kwargs.get('max_frames', 30)
                return self.detect_video(file_path, max_frames)
            elif modality == 'audio':
                return self.detect_audio(file_path)
            else:
                raise ValueError(f"Unsupported modality: {modality}")
                
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return {
                'modality': modality or 'unknown',
                'prediction': 'inconclusive',
                'confidence': 0.0,
                'error': str(e),
                'processing_time': time.time() - start_time,
                'status': 'failed',
                'timestamp': datetime.now().isoformat()
            }
    
    def _detect_modality(self, file_path: str) -> str:
        """Auto-detect file modality from extension"""
        ext = Path(file_path).suffix.lower()
        
        if ext in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp']:
            return 'image'
        elif ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv']:
            return 'video'
        elif ext in ['.wav', '.mp3', '.flac', '.aac', '.ogg', '.m4a']:
            return 'audio'
        else:
            return 'unknown'
    
    def batch_detect(self, file_paths: List[str], modalities: List[str] = None) -> List[Dict[str, Any]]:
        """Batch detection for multiple files"""
        results = []
        
        for i, file_path in enumerate(file_paths):
            modality = modalities[i] if modalities else None
            result = self.detect(file_path, modality)
            results.append(result)
        
        return results
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get status of all detectors"""
        return {
            'system_loaded': self.loaded,
            'detectors': {
                'image': {
                    'loaded': self.image_detector.loaded if self.image_detector else False,
                    'model_info': self.image_detector.get_model_info() if self.image_detector.loaded else None
                },
                'video': {
                    'loaded': self.video_detector.loaded if self.video_detector else False,
                    'model_info': self.video_detector.get_model_info() if self.video_detector.loaded else None
                },
                'audio': {
                    'loaded': self.audio_detector.loaded if self.audio_detector else False,
                    'model_info': self.audio_detector.get_model_info() if self.audio_detector.loaded else None
                }
            },
            'supported_formats': {
                'image': ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'],
                'video': ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv'],
                'audio': ['.wav', '.mp3', '.flac', '.aac', '.ogg', '.m4a']
            },
            'timestamp': datetime.now().isoformat()
        }
    
    def health_check(self) -> Dict[str, Any]:
        """Perform health check on all detectors"""
        status = {
            'overall_status': 'healthy' if self.loaded else 'unhealthy',
            'timestamp': datetime.now().isoformat(),
            'checks': {}
        }
        
        # Test image detector
        try:
            if self.image_detector and self.image_detector.loaded:
                # Test with dummy data
                test_result = self.image_detector.get_model_info()
                status['checks']['image'] = 'healthy'
            else:
                status['checks']['image'] = 'not_loaded'
        except Exception as e:
            status['checks']['image'] = f'error: {e}'
        
        # Test video detector  
        try:
            if self.video_detector and self.video_detector.loaded:
                test_result = self.video_detector.get_model_info()
                status['checks']['video'] = 'healthy'
            else:
                status['checks']['video'] = 'not_loaded'
        except Exception as e:
            status['checks']['video'] = f'error: {e}'
        
        # Test audio detector
        try:
            if self.audio_detector and self.audio_detector.loaded:
                test_result = self.audio_detector.get_model_info()
                status['checks']['audio'] = 'healthy'
            else:
                status['checks']['audio'] = 'not_loaded'
        except Exception as e:
            status['checks']['audio'] = f'error: {e}'
        
        # Update overall status
        all_healthy = all(
            check == 'healthy' for check in status['checks'].values()
        )
        status['overall_status'] = 'healthy' if all_healthy else 'degraded'
        
        return status

# Global detector instance
_detector_instance = None

def get_detector() -> UnifiedDetector:
    """Get singleton detector instance"""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = UnifiedDetector()
    return _detector_instance

# Test function
def test_unified_detector():
    """Test the unified detector system"""
    try:
        detector = UnifiedDetector()
        
        # Test system status
        status = detector.get_system_status()
        print("System Status:")
        print(f"Loaded: {status['system_loaded']}")
        print(f"Image: {status['detectors']['image']['loaded']}")
        print(f"Video: {status['detectors']['video']['loaded']}")
        print(f"Audio: {status['detectors']['audio']['loaded']}")
        
        # Test health check
        health = detector.health_check()
        print(f"\nHealth Check: {health['overall_status']}")
        
        return True
        
    except Exception as e:
        print(f"Test failed: {e}")
        return False

def get_unified_detector(config=None):
    """Get singleton instance of UnifiedDetector"""
    return UnifiedDetector(config)

if __name__ == "__main__":
    test_unified_detector()
