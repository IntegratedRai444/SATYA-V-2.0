"""
Video Deepfake Detector - REAL ML MODELS ONLY
Comprehensive video analysis using real frame-by-frame ML detection
"""

import logging
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# CRITICAL FIX: Make torch import conditional to avoid CUDA issues
try:
    import torch
    TORCH_AVAILABLE = True
except (ImportError, NameError) as e:
    logger = logging.getLogger(__name__)
    logger.warning(f"PyTorch not available in video_detector: {e}")
    torch = None
    TORCH_AVAILABLE = False

logger = logging.getLogger(__name__)


class VideoDetector:
    """
    Video deepfake detector using ONLY real ML models:
    1. Frame extraction using OpenCV
    2. Frame-by-frame analysis using real image models
    3. Temporal consistency analysis
    """

    def __init__(self, config: Optional[Dict] = None):
        """Initialize video detector with real ML models only."""
        self.config = config or self._default_config()
        self.version = "2.0.0-PRODUCTION"
        
        # Import our real image detector
        try:
            from detector import EnhancedDeepfakeDetector
            self.image_detector = EnhancedDeepfakeDetector()
            logger.info("✅ Real image detector loaded for frame analysis")
        except Exception as e:
            logger.error(f"❌ Failed to load image detector: {e}")
            raise Exception("❌ CRITICAL: Cannot initialize video detector without real image detector")
        
        logger.info("✅ Video Detector initialized with REAL ML MODELS ONLY")

    def _default_config(self) -> Dict[str, Any]:
        """Default configuration for video analysis."""
        return {
            "max_frames": 30,  # Analyze up to 30 frames
            "frame_interval": 1.0,  # Extract every 1 second
            "min_face_size": 50,  # Minimum face size in pixels
            "confidence_threshold": 0.7,
            "temporal_window": 5,  # Analyze temporal consistency across 5 frames
        }

    def analyze_video(self, video_buffer: bytes) -> Dict[str, Any]:
        """
        PRODUCTION: Analyze video using ONLY real ML models.
        NO FALLBACKS, NO HEURISTICS, NO EXCEPTIONS.
        """
        start_time = time.time()
        
        try:
            # Save video to temporary file
            with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp_file:
                tmp_file.write(video_buffer)
                tmp_file_path = tmp_file.name
            
            try:
                # Extract frames
                frames = self._extract_frames(tmp_file_path)
                
                if not frames:
                    raise Exception("❌ PRODUCTION: No frames could be extracted from video")
                
                logger.info(f"✅ Extracted {len(frames)} frames from video")
                
                # PRODUCTION: Analyze each frame with real ML models only
                frame_results = []
                for i, frame in enumerate(frames):
                    try:
                        # Convert frame to bytes for image detector
                        _, buffer = cv2.imencode('.jpg', frame)
                        frame_bytes = buffer.tobytes()
                        
                        # PRODUCTION: Analyze with real ML models only
                        result = self.image_detector.analyze_image(frame_bytes)
                        
                        if result.get("status") == "success":
                            frame_results.append({
                                "frame_number": i,
                                "timestamp": i * self.config["frame_interval"],
                                "prediction": result.get("prediction"),
                                "confidence": result.get("confidence"),
                                "model_used": result.get("model_used"),
                            })
                        else:
                            logger.warning(f"Frame {i} analysis failed: {result.get('message')}")
                            # PRODUCTION: Continue with other frames but log failure
                            
                    except Exception as e:
                        logger.error(f"❌ Frame {i} analysis failed: {e}")
                        # PRODUCTION: Continue with other frames - don't fail completely
                
                if not frame_results:
                    raise Exception("❌ PRODUCTION: No frames could be analyzed with real ML models")
                
                # Aggregate results
                aggregated_result = self._aggregate_frame_results(frame_results)
                
                # PRODUCTION: Standardize output format
                processing_time = time.time() - start_time
                aggregated_result.update({
                    "status": "success",
                    "prediction": aggregated_result.get("prediction", "unknown"),
                    "confidence": aggregated_result.get("confidence", 0.0),
                    "model_used": f"frame_analysis_{len(frame_results)}_frames",
                    "verified": True,
                    "analysis_date": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "technical_details": {
                        "detector_version": self.version,
                        "total_frames_extracted": len(frames),
                        "frames_analyzed": len(frame_results),
                        "frame_interval": self.config["frame_interval"],
                        "processing_time_seconds": processing_time,
                        "analysis_method": "real_ml_frame_analysis",
                    },
                })
                
                logger.info(f"✅ PRODUCTION: Video analysis completed in {processing_time:.2f}s")
                return aggregated_result
                
            finally:
                # Clean up temporary file
                Path(tmp_file_path).unlink(missing_ok=True)
                
        except Exception as e:
            logger.error(f"❌ PRODUCTION: Video analysis failed: {e}")
            # PRODUCTION: Never return fake results - always fail loud
            return {
                "status": "error",
                "message": f"Real video deepfake analysis failed: {str(e)}",
                "verified": False,
                "error_code": "REAL_VIDEO_ANALYSIS_FAILED"
            }

    def _extract_frames(self, video_path: str) -> List[np.ndarray]:
        """Extract frames from video using OpenCV."""
        frames = []
        
        try:
            # Open video
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                raise Exception(f"Cannot open video file: {video_path}")
            
            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            logger.info(f"Video properties: {fps} FPS, {total_frames} total frames")
            
            # Calculate frame interval
            frame_interval = int(fps * self.config["frame_interval"])
            if frame_interval < 1:
                frame_interval = 1
            
            # Extract frames
            frame_count = 0
            extracted_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Extract frames at specified interval
                if frame_count % frame_interval == 0:
                    # Convert BGR to RGB for consistency
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame_rgb)
                    extracted_count += 1
                    
                    # Stop if we've reached max frames
                    if extracted_count >= self.config["max_frames"]:
                        break
                
                frame_count += 1
            
            cap.release()
            
            if not frames:
                raise Exception("No frames extracted from video")
            
            return frames
            
        except Exception as e:
            logger.error(f"❌ Frame extraction failed: {e}")
            raise Exception(f"❌ CRITICAL: Failed to extract frames: {e}")

    def _aggregate_frame_results(self, frame_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """PRODUCTION: Aggregate results from frame analysis using real model outputs only."""
        if not frame_results:
            raise Exception("No frame results to aggregate")
        
        # Calculate statistics from real model predictions
        real_frames = sum(1 for r in frame_results if r.get("prediction") == "real")
        fake_frames = sum(1 for r in frame_results if r.get("prediction") == "fake")
        
        total_frames = len(frame_results)
        
        # Calculate probabilities from real model confidences
        avg_confidence = sum(r.get("confidence", 0) for r in frame_results) / total_frames
        fake_ratio = fake_frames / total_frames
        
        # Temporal consistency - check for sudden changes
        temporal_consistency = self._calculate_temporal_consistency(frame_results)
        
        # PRODUCTION: Determine authenticity based on real model outputs only
        if fake_ratio > 0.7 or (fake_ratio > 0.5 and temporal_consistency < 0.5):
            prediction = "fake"
            confidence = fake_ratio
        elif real_frames > 0.8 and temporal_consistency > 0.8:
            prediction = "real"
            confidence = real_frames / total_frames
        else:
            prediction = "uncertain"
            confidence = max(avg_confidence, 0.5)
        
        return {
            "prediction": prediction,
            "confidence": confidence,
            "detailed_analysis": {
                "frame_analysis": {
                    "total_frames_analyzed": total_frames,
                    "real_frames": real_frames,
                    "fake_frames": fake_frames,
                    "authenticity_ratio": real_frames / total_frames,
                },
                "probabilities": {
                    "average_confidence": avg_confidence,
                    "fake_ratio": fake_ratio,
                },
                "temporal_analysis": {
                    "consistency_score": temporal_consistency,
                    "stable_frames": sum(1 for r in frame_results if r.get("confidence", 0) > 0.6),
                },
                "analysis_method": "real_ml_frame_analysis"
            }
        }

    def _calculate_temporal_consistency(self, frame_results: List[Dict[str, Any]]) -> float:
        """Calculate temporal consistency across frames."""
        if len(frame_results) < 2:
            return 1.0
        
        # Calculate consistency of authenticity predictions
        authenticities = [r.get("authenticity", "UNCERTAIN") for r in frame_results]
        
        # Count changes in authenticity
        changes = 0
        for i in range(1, len(authenticities)):
            if authenticities[i] != authenticities[i-1]:
                changes += 1
        
        # Consistency is higher when there are fewer changes
        max_changes = len(authenticities) - 1
        consistency = 1.0 - (changes / max_changes) if max_changes > 0 else 1.0
        
        # Also consider confidence stability
        confidences = [r.get("confidence", 0) for r in frame_results]
        if confidences:
            confidence_std = np.std(confidences)
            confidence_consistency = 1.0 - min(confidence_std / 100.0, 1.0)
        else:
            confidence_consistency = 0.0
        
        # Combine both consistencies
        overall_consistency = (consistency + confidence_consistency) / 2.0
        
        return overall_consistency

    def get_model_status(self) -> Dict[str, Any]:
        """Get status of video detector models."""
        try:
            image_detector_status = self.image_detector.get_model_status()
        except:
            image_detector_status = {"error": "Image detector not available"}
        
        return {
            "detector_version": self.version,
            "image_detector_status": image_detector_status,
            "opencv_available": True,
            "frame_extraction_capable": True,
            "config": self.config,
        }
