"""
Video Deepfake Detector - REAL ML MODELS ONLY
Frame-by-frame analysis using upgraded image detector
"""

import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Import our upgraded image detector
try:
    from .image_detector import ImageDetector
    IMAGE_DETECTOR_AVAILABLE = True
    logger = logging.getLogger(__name__)
    logger.info("✅ Upgraded image detector imported for video analysis")
except ImportError as e:
    logger = logging.getLogger(__name__)
    logger.error(f"❌ Failed to import upgraded image detector: {e}")
    IMAGE_DETECTOR_AVAILABLE = False
    ImageDetector = None

class VideoDetector:
    """
    Video deepfake detector using frame-by-frame ML analysis:
    1. Extract frames using OpenCV
    2. Sample frames (1 per second, max 20)
    3. Run image detector on each frame
    4. Aggregate results
    """

    def __init__(self, config: Optional[Dict] = None):
        """Initialize video detector with real ML models only."""
        self.config = config or self._default_config()
        self.version = "2.0.0-REAL-ML"
        
        # PRODUCTION: Add initialization flags
        self.loaded = False
        self.initialized = False
        
        # Initialize image detector
        if IMAGE_DETECTOR_AVAILABLE:
            try:
                self.image_detector = ImageDetector()
                logger.info("✅ Real image detector loaded for frame analysis")
            except Exception as e:
                logger.error(f"❌ Failed to initialize image detector: {e}")
                self.image_detector = None
        else:
            logger.error("❌ Image detector not available - video analysis will be limited")
            self.image_detector = None
        
        # PRODUCTION: Set final initialization state
        self.initialized = True
        self.loaded = self.image_detector is not None and self.image_detector.loaded
        
        if self.loaded:
            logger.info("✅ Video Detector initialized with REAL ML MODELS ONLY")
        else:
            logger.error("❌ Video detector initialization failed")
            raise Exception("Video detector failed to initialize")

    def _default_config(self) -> Dict[str, Any]:
        """Default configuration for video analysis."""
        return {
            "max_frames": 20,  # Analyze up to 20 frames
            "frame_interval": 1.0,  # Extract every 1 second
            "min_face_size": 50,  # Minimum face size in pixels
            "confidence_threshold": 0.7,
            "aggregation_method": "majority_vote",  # or "average_confidence"
        }
    
    def is_ready(self):
        """PRODUCTION: Check if detector is ready for inference"""
        return self.initialized and self.loaded and (
            self.image_detector is not None and
            self.image_detector.is_ready()
        )

    def _extract_frames(self, video_path: str) -> List[Tuple[np.ndarray, float]]:
        """Extract frames from video using OpenCV"""
        frames = []
        
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {video_path}")
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            
            logger.info(f"Video info: {total_frames} frames, {fps:.2f} FPS, {duration:.2f}s duration")
            
            frame_count = 0
            extracted_count = 0
            
            while cap.isOpened() and extracted_count < self.config["max_frames"]:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Sample frames based on interval
                timestamp = frame_count / fps
                if frame_count == 0 or timestamp - (frames[-1][1] if frames else 0) >= self.config["frame_interval"]:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append((frame_rgb, timestamp))
                    extracted_count += 1
                
                frame_count += 1
            
            cap.release()
            logger.info(f"Extracted {len(frames)} frames for analysis")
            return frames
            
        except Exception as e:
            logger.error(f"Frame extraction failed: {e}")
            return []

    def _analyze_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """Analyze a single frame using the image detector"""
        try:
            result = self.image_detector.analyze(frame)
            
            if result.get("success", True):
                ml_analysis = result.get("ml_analysis", {})
                return {
                    'prediction': ml_analysis.get('prediction', 'inconclusive'),
                    'confidence': ml_analysis.get('confidence', 0.0),
                    'source': ml_analysis.get('source', 'fallback'),
                    'processing_time': ml_analysis.get('processing_time', 0.0)
                }
            else:
                return {
                    'prediction': 'inconclusive',
                    'confidence': 0.0,
                    'source': 'fallback',
                    'error': 'Frame analysis failed'
                }
        except Exception as e:
            return {
                'prediction': 'inconclusive',
                'confidence': 0.0,
                'source': 'fallback',
                'error': str(e)
            }

    def _analyze_frames_batch(self, frames: List[np.ndarray]) -> List[Dict[str, Any]]:
        """Analyze multiple frames in batches for better performance"""
        if not frames:
            return []
        
        results = []
        
        # Process frames in batches to optimize GPU usage
        batch_size = 4  # Process 4 frames at a time
        for i in range(0, len(frames), batch_size):
            batch_frames = frames[i:i + batch_size]
            
            for j, frame in enumerate(batch_frames):
                frame_num = i + j
                try:
                    result = self._analyze_frame(frame)
                    result['frame_number'] = frame_num
                    results.append(result)
                    logger.debug(f"Frame {frame_num}: {result['prediction']} ({result['confidence']:.3f})")
                except Exception as e:
                    logger.error(f"Frame {frame_num} processing error: {e}")
                    results.append({
                        'frame_number': frame_num,
                        'prediction': 'inconclusive',
                        'confidence': 0.0,
                        'source': 'fallback',
                        'error': str(e)
                    })
        
        # Clear CUDA memory cache to prevent VRAM fragmentation
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        return results

    def _aggregate_results(self, frame_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate frame results using weighted confidence and majority vote"""
        if not frame_results:
            return {
                'prediction': 'inconclusive',
                'confidence': 0.0,
                'source': 'fallback',
                'error': 'No frames analyzed'
            }
        
        # Extract valid results (non-fallback)
        valid_results = [r for r in frame_results if r.get('source') == 'ml']
        
        if not valid_results:
            # All frames failed - use fallback
            all_predictions = [r['prediction'] for r in frame_results]
            all_confidences = [r['confidence'] for r in frame_results]
            
            from collections import Counter
            prediction_counts = Counter(all_predictions)
            majority_prediction = prediction_counts.most_common(1)[0][0]
            avg_confidence = np.mean(all_confidences)
            
            return {
                'prediction': majority_prediction,
                'confidence': min(0.6, avg_confidence),  # Cap fallback confidence
                'source': 'fallback',
                'details': {
                    'frames_analyzed': len(frame_results),
                    'valid_frames': 0,
                    'prediction_distribution': dict(prediction_counts),
                    'average_confidence': avg_confidence,
                    'confidence_variance': np.var(all_confidences) if len(all_confidences) > 1 else 0.0
                }
            }
        
        # Extract predictions and confidences from valid results
        predictions = [r['prediction'] for r in valid_results]
        confidences = [r['confidence'] for r in valid_results]
        
        # Weighted confidence (higher confidence gets more weight)
        if confidences:
            weights = np.array(confidences) / np.sum(confidences)
            weighted_confidence = np.sum(np.array(confidences) * weights)
        else:
            weighted_confidence = 0.0
        
        # Majority vote with confidence weighting
        from collections import Counter
        prediction_counts = Counter(predictions)
        majority_prediction = prediction_counts.most_common(1)[0][0]
        
        # Calculate confidence metrics
        avg_confidence = np.mean(confidences)
        confidence_variance = np.var(confidences) if len(confidences) > 1 else 0.0
        
        # Determine reliability based on confidence variance
        reliability = "high" if confidence_variance < 0.05 else "medium" if confidence_variance < 0.15 else "low"
        
        # Final confidence (weighted average)
        final_confidence = weighted_confidence if weighted_confidence > 0 else avg_confidence
        
        return {
            'prediction': majority_prediction,
            'confidence': final_confidence,
            'source': 'ml',
            'reliability': reliability,
            'details': {
                'frames_analyzed': len(frame_results),
                'valid_frames': len(valid_results),
                'prediction_distribution': dict(prediction_counts),
                'average_confidence': avg_confidence,
                'weighted_confidence': weighted_confidence,
                'confidence_variance': confidence_variance,
                'source_distribution': Counter(r['source'] for r in frame_results)
            }
        }

    def detect(self, video_path: str) -> Dict[str, Any]:
        """
        Main video detection method
        
        Args:
            video_path: Path to video file
            
        Returns:
            Standardized detection result
        """
        start_time = time.time()
        
        try:
            if not os.path.exists(video_path):
                raise FileNotFoundError(f"Video not found: {video_path}")
            
            logger.info(f"Analyzing video: {video_path}")
            
            # Extract frames
            frames = self._extract_frames(video_path)
            
            if not frames:
                raise RuntimeError("No frames extracted from video")
            
            # Analyze each frame
            frame_results = []
            for i, (frame, timestamp) in enumerate(frames):
                logger.debug(f"Analyzing frame {i+1}/{len(frames)} at {timestamp:.2f}s")
                result = self._analyze_frame(frame)
                result['frame_number'] = i
                result['timestamp'] = timestamp
                frame_results.append(result)
            
            # Aggregate results
            aggregated_result = self._aggregate_results(frame_results)
            
            # Add processing time and metadata
            processing_time = time.time() - start_time
            
            final_result = {
                'prediction': aggregated_result['prediction'],
                'label': aggregated_result['prediction'],
                'confidence': aggregated_result['confidence'],
                'source': aggregated_result['source'],
                'frames_analyzed': len(frame_results),
                'explanation': f"Video frame-by-frame deepfake analysis completed ({aggregated_result['prediction']}) across {len(frame_results)} frames",
                'details': aggregated_result['details'],
                'processing_time': processing_time,
                'timestamp': datetime.utcnow().isoformat(),
                'video_info': {
                    'path': video_path,
                    'frames_extracted': len(frames),
                    'frames_analyzed': len(frame_results),
                    'aggregation_method': self.config['aggregation_method']
                },
                'frame_results': frame_results[:5]  # Include first 5 frame results for debugging
            }
            
            logger.info(f"Video analysis completed: {final_result['prediction']} ({final_result['confidence']:.3f}) in {processing_time:.2f}s")
            
            return final_result
            
        except Exception as e:
            logger.error(f"Video detection failed: {e}")
            return {
                'prediction': 'inconclusive',
                'confidence': 0.0,
                'source': 'fallback',
                'error': str(e),
                'processing_time': time.time() - start_time,
                'timestamp': datetime.utcnow().isoformat()
            }
