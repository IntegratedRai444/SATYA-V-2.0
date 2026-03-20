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
import torch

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
        Analyze video using ONLY real ML models.
        
        Args:
            video_buffer: Video data as bytes
            
        Returns:
            Dict containing analysis results from real ML models
            
        Raises:
            Exception: If real ML models are not available or fail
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
                    raise Exception("❌ CRITICAL: No frames could be extracted from video")
                
                logger.info(f"✅ Extracted {len(frames)} frames from video")
                
                # Analyze each frame with real ML models
                frame_results = []
                for i, frame in enumerate(frames):
                    try:
                        # Convert frame to bytes for image detector
                        _, buffer = cv2.imencode('.jpg', frame)
                        frame_bytes = buffer.tobytes()
                        
                        # Analyze with real ML models
                        result = self.image_detector.analyze_image(frame_bytes)
                        
                        if result.get("success"):
                            frame_results.append({
                                "frame_number": i,
                                "timestamp": i * self.config["frame_interval"],
                                "authenticity": result.get("authenticity"),
                                "confidence": result.get("confidence"),
                                "real_probability": result.get("detailed_analysis", {}).get("ai_model_analysis", {}).get("real_probability", 0),
                                "fake_probability": result.get("detailed_analysis", {}).get("ai_model_analysis", {}).get("fake_probability", 0),
                            })
                        else:
                            logger.warning(f"Frame {i} analysis failed: {result.get('error')}")
                            
                    except Exception as e:
                        logger.error(f"❌ Frame {i} analysis failed: {e}")
                        # Continue with other frames - don't fail completely
                
                if not frame_results:
                    raise Exception("❌ CRITICAL: No frames could be analyzed with real ML models")
                
                # Aggregate results
                aggregated_result = self._aggregate_frame_results(frame_results)
                
                # Add metadata
                processing_time = time.time() - start_time
                aggregated_result.update({
                    "success": True,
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
                
                logger.info(f"✅ Video analysis completed in {processing_time:.2f}s")
                return aggregated_result
                
            finally:
                # Clean up temporary file
                Path(tmp_file_path).unlink(missing_ok=True)
                
        except Exception as e:
            logger.error(f"❌ Video analysis failed: {e}")
            return {
                "success": False,
                "authenticity": "ANALYSIS FAILED",
                "confidence": 0.0,
                "analysis_date": time.strftime("%Y-%m-%d %H:%M:%S"),
                "key_findings": [f"CRITICAL: {str(e)}"],
                "error": str(e),
                "technical_details": {
                    "detector_version": self.version,
                    "analysis_type": "error",
                    "processing_time_seconds": time.time() - start_time,
                },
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
        """Aggregate results from frame analysis."""
        if not frame_results:
            raise Exception("No frame results to aggregate")
        
        # Calculate statistics
        authentic_frames = sum(1 for r in frame_results if r.get("authenticity") == "AUTHENTIC MEDIA")
        manipulated_frames = sum(1 for r in frame_results if r.get("authenticity") == "MANIPULATED MEDIA")
        uncertain_frames = sum(1 for r in frame_results if r.get("authenticity") == "UNCERTAIN")
        
        total_frames = len(frame_results)
        
        # Calculate probabilities
        avg_real_prob = np.mean([r.get("real_probability", 0) for r in frame_results])
        avg_fake_prob = np.mean([r.get("fake_probability", 0) for r in frame_results])
        avg_confidence = np.mean([r.get("confidence", 0) for r in frame_results])
        
        # Temporal consistency - check for sudden changes
        temporal_consistency = self._calculate_temporal_consistency(frame_results)
        
        # Determine overall authenticity
        if avg_real_prob > 0.7 and temporal_consistency > 0.8:
            authenticity = "AUTHENTIC MEDIA"
            confidence = avg_real_prob * 100
        elif avg_fake_prob > 0.7 or temporal_consistency < 0.5:
            authenticity = "MANIPULATED MEDIA"
            confidence = avg_fake_prob * 100
        else:
            authenticity = "UNCERTAIN"
            confidence = max(avg_real_prob, avg_fake_prob) * 100
        
        # Generate findings
        findings = [
            f"✅ Real ML analysis of {total_frames} frames",
            f"Authentic frames: {authentic_frames}/{total_frames}",
            f"Manipulated frames: {manipulated_frames}/{total_frames}",
            f"Uncertain frames: {uncertain_frames}/{total_frames}",
            f"Average real probability: {avg_real_prob:.3f}",
            f"Average fake probability: {avg_fake_prob:.3f}",
            f"Temporal consistency: {temporal_consistency:.3f}",
        ]
        
        if authenticity == "AUTHENTIC MEDIA":
            findings.append("Video appears authentic across all frames")
        elif authenticity == "MANIPULATED MEDIA":
            findings.append("🚨 Video shows signs of manipulation")
        else:
            findings.append("Video analysis results are inconclusive")
        
        return {
            "authenticity": authenticity,
            "confidence": confidence,
            "key_findings": findings,
            "detailed_analysis": {
                "frame_analysis": {
                    "total_frames_analyzed": total_frames,
                    "authentic_frames": authentic_frames,
                    "manipulated_frames": manipulated_frames,
                    "uncertain_frames": uncertain_frames,
                    "authenticity_ratio": authentic_frames / total_frames,
                },
                "probabilities": {
                    "average_real_probability": avg_real_prob,
                    "average_fake_probability": avg_fake_prob,
                    "average_confidence": avg_confidence,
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
