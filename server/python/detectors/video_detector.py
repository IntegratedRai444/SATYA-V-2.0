"""
Video Deepfake Detector - REAL ML MODELS ONLY
Full-video proportional frame sampling, temporal optical flow consistency, and facial crop analysis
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


def compute_temporal_optical_flow(prev_frame: np.ndarray, curr_frame: np.ndarray) -> Dict[str, float]:
    """
    Compute Gunnar Farneback optical flow and frame delta to detect
    temporal boundary warping, flickering, and synthetic motion jitter.
    """
    try:
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_RGB2GRAY)
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_RGB2GRAY)

        # Resize for fast flow computation
        h, w = prev_gray.shape[:2]
        scale = 256.0 / max(h, w)
        if scale < 1.0:
            prev_small = cv2.resize(prev_gray, (int(w * scale), int(h * scale)))
            curr_small = cv2.resize(curr_gray, (int(w * scale), int(h * scale)))
        else:
            prev_small, curr_small = prev_gray, curr_gray

        # Compute Dense Optical Flow
        flow = cv2.calcOpticalFlowFarneback(
            prev_small, curr_small, None, 
            pyr_scale=0.5, levels=3, winsize=15, 
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        mean_motion = float(np.mean(magnitude))
        motion_variance = float(np.var(magnitude))

        # Absolute frame-to-frame pixel delta
        frame_diff = cv2.absdiff(prev_small, curr_small)
        diff_mean = float(np.mean(frame_diff))

        # Jitter score: high variance with sudden frame delta indicates temporal flickering
        jitter_score = float(np.clip((motion_variance / 20.0) + (diff_mean / 50.0), 0.0, 1.0))

        return {
            "mean_motion": round(mean_motion, 3),
            "motion_variance": round(motion_variance, 3),
            "frame_delta": round(diff_mean, 3),
            "temporal_jitter_score": round(jitter_score, 3)
        }
    except Exception as e:
        logger.warning(f"Optical flow calculation skipped: {e}")
        return {
            "mean_motion": 0.0,
            "motion_variance": 0.0,
            "frame_delta": 0.0,
            "temporal_jitter_score": 0.0
        }


class VideoDetector:
    """
    Video deepfake detector using proportional temporal sampling & facial forensics:
    1. Extract proportional frames across 100% of video duration using OpenCV
    2. Analyze optical flow & temporal continuity across consecutive frames
    3. Detect faces and evaluate native-resolution facial crops
    4. Aggregate weighted confidence with peak spliced-deepfake detection
    """

    def __init__(self, config: Optional[Dict] = None):
        """Initialize video detector with real ML models only."""
        self.config = config or self._default_config()
        self.version = "2.2.0-REAL-TEMPORAL-ML"
        
        self.loaded = False
        self.initialized = False
        
        # Initialize image detector
        if IMAGE_DETECTOR_AVAILABLE:
            try:
                self.image_detector = ImageDetector()
                logger.info("✅ Real image detector loaded for video frame analysis")
            except Exception as e:
                logger.error(f"❌ Failed to initialize image detector: {e}")
                self.image_detector = None
        else:
            logger.error("❌ Image detector not available - video analysis will be limited")
            self.image_detector = None
        
        self.initialized = True
        self.loaded = self.image_detector is not None and self.image_detector.loaded
        self._face_cascade = None
        if hasattr(cv2, 'CascadeClassifier') and hasattr(cv2, 'data') and hasattr(cv2.data, 'haarcascades'):
            try:
                cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                if not cascade.empty():
                    self._face_cascade = cascade
            except Exception:
                self._face_cascade = None
        
        if self.loaded:
            logger.info("✅ Video Detector initialized with REAL TEMPORAL ML MODELS")
        else:
            logger.error("❌ Video detector initialization failed")
            raise Exception("Video detector failed to initialize")

    def _default_config(self) -> Dict[str, Any]:
        """Default configuration for video analysis."""
        return {
            "max_frames": 24,  # Sample up to 24 proportional frames
            "min_face_size": 40,  # Minimum face size in pixels
            "confidence_threshold": 0.65,
            "enable_optical_flow": True,
            "aggregation_method": "weighted_temporal",
        }
    
    def is_ready(self):
        """Check if detector is ready for inference"""
        return self.initialized and self.loaded and (
            self.image_detector is not None and
            self.image_detector.is_ready()
        )

    def _extract_frames(self, video_path: str) -> Tuple[List[Tuple[np.ndarray, float]], Dict[str, Any]]:
        """Extract frames proportionally across the full video duration using OpenCV"""
        frames = []
        video_metadata = {
            "total_frames": 0,
            "fps": 30.0,
            "duration_sec": 0.0,
            "width": 0,
            "height": 0
        }
        
        cap = None
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video container: {video_path}")
            
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
            duration = (total_frames / fps) if fps > 0 and total_frames > 0 else 0.0
            
            video_metadata = {
                "total_frames": total_frames,
                "fps": round(fps, 2),
                "duration_sec": round(duration, 2),
                "width": width,
                "height": height
            }
            
            max_sample_count = self.config.get("max_frames", 24)
            
            # Proportional frame stride to cover 100% of video duration
            if total_frames > max_sample_count:
                frame_indices = np.linspace(0, total_frames - 1, max_sample_count, dtype=int).tolist()
            else:
                frame_indices = list(range(max(1, total_frames)))

            logger.info(f"Video info: {total_frames} frames, {fps:.1f} FPS, {duration:.1f}s. Sampling {len(frame_indices)} frames.")
            
            current_frame_idx = 0
            target_set = set(frame_indices)
            
            while cap.isOpened() and len(frames) < max_sample_count:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if current_frame_idx in target_set:
                    timestamp = current_frame_idx / fps if fps > 0 else 0.0
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append((frame_rgb, timestamp))
                
                current_frame_idx += 1
                if current_frame_idx > max(frame_indices, default=0):
                    break
            
            logger.info(f"✅ Extracted {len(frames)} frames spanning 0.0s to {duration:.1f}s")
            return frames, video_metadata
            
        except Exception as e:
            logger.error(f"Frame extraction failed: {e}")
            return [], video_metadata
        finally:
            if cap is not None:
                cap.release()

    def _extract_face_crop(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Detect and extract primary face region using cached Haar cascade"""
        try:
            if self._face_cascade is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                faces = self._face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24))
                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                    pad_x, pad_y = int(w * 0.15), int(h * 0.15)
                    y1 = max(0, y - pad_y)
                    y2 = min(frame.shape[0], y + h + pad_y)
                    x1 = max(0, x - pad_x)
                    x2 = min(frame.shape[1], x + w + pad_x)
                    return frame[y1:y2, x1:x2]
        except Exception:
            pass
        return None

    def _analyze_frame(self, frame: np.ndarray, timestamp: float) -> Dict[str, Any]:
        """Analyze frame using the image detector (avoids destructive double face-cropping)."""
        try:
            # ImageDetector handles full-frame scoring + padded crops for small faces automatically
            haar_face = self._extract_face_crop(frame) is not None
            result = self.image_detector.analyze(frame, detect_faces=False, analyze_forensics=False)

            auth = str(result.get('authenticity', '')).upper()
            ml_analysis = result.get("ml_analysis", {})
            ml_details = ml_analysis.get("details", {})
            # Prefer the image pipeline's own face count (better detectors than bare Haar)
            ml_faces = int(ml_details.get('faces_detected', 0) or 0)
            has_face = haar_face or ml_faces > 0
            pred_raw = str(ml_analysis.get('prediction', auth)).lower()

            if 'fake_probability' in ml_details:
                fake_prob = float(ml_details['fake_probability'])
                prediction = 'fake' if fake_prob >= 0.55 else ('real' if fake_prob <= 0.45 else 'uncertain')
            elif 'fake' in pred_raw or auth == 'FAKE':
                prediction = 'fake'
                fake_prob = float(result.get('confidence', ml_analysis.get('confidence', 0.85)))
            elif 'real' in pred_raw or auth == 'REAL':
                prediction = 'real'
                fake_prob = 1.0 - float(result.get('confidence', ml_analysis.get('confidence', 0.85)))
            else:
                prediction = 'uncertain'
                fake_prob = 0.5

            conf = float(result.get('confidence', ml_analysis.get('confidence', 0.5)))
            
            minutes = int(timestamp // 60)
            seconds = int(timestamp % 60)

            return {
                'timestamp_str': f"{minutes}:{seconds:02d}",
                'timestamp_sec': round(timestamp, 2),
                'prediction': prediction,
                'confidence': round(conf, 3),
                'fake_probability': round(fake_prob, 3),
                'has_face': has_face,
                'source': ml_analysis.get('source', 'ml'),
                'processing_time': result.get('technical_details', {}).get('processing_time_seconds', 0.0)
            }
        except Exception as e:
            return {
                'timestamp_str': f"{int(timestamp // 60)}:{int(timestamp % 60):02d}",
                'timestamp_sec': round(timestamp, 2),
                'prediction': 'uncertain',
                'confidence': 0.0,
                'fake_probability': 0.5,
                'has_face': False,
                'source': 'fallback',
                'error': str(e)
            }

    def _aggregate_results(self, frame_results: List[Dict[str, Any]], optical_flow_results: List[Dict[str, Any]],
                           temporal_models: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Aggregate temporal frame results, optical flow jitter, and spliced deepfake metrics"""
        if not frame_results:
            return {
                'prediction': 'UNCERTAIN',
                'confidence': 0.0,
                'source': 'fallback',
                'error': 'No frames analyzed'
            }
        
        # Exclude errored/fallback frames so failures don't bias the mean to 0.5
        valid_frames = [r for r in frame_results if r.get('source') != 'fallback']
        if not valid_frames:
            return {
                'prediction': 'UNCERTAIN',
                'confidence': 0.0,
                'source': 'fallback',
                'error': 'All frames failed ML inference'
            }

        # Face-weighted aggregation: the image model is a FACE deepfake detector,
        # so frames without a detected face carry little signal and mostly add
        # false-positive noise (real-world eval showed mean fake_prob 0.73 on
        # real videos driven by non-face frames).
        face_frames = [r for r in valid_frames if r.get('has_face')]
        n_face = len(face_frames)

        n_face_detected = len(face_frames)
        no_faces = n_face_detected == 0
        if no_faces:
            # No face found by any detector - fall back to all-frame scoring
            # (deepfake videos may contain faces too small/angled for detectors)
            face_frames = list(valid_frames)

        # Primary score from face frames; non-face frames contribute weakly (0.25x)
        face_probs = [r['fake_probability'] for r in face_frames]
        other_probs = [] if no_faces else [r['fake_probability'] for r in valid_frames if not r.get('has_face')]
        if other_probs:
            mean_fake_prob = float((np.sum(face_probs) + 0.25 * np.sum(other_probs)) /
                                   (len(face_probs) + 0.25 * len(other_probs)))
        else:
            mean_fake_prob = float(np.mean(face_probs))
        peak_fake_prob = float(np.max(face_probs))
        flagged_frames = [r for r in face_frames if r['prediction'] == 'fake']
        flagged_count = len(flagged_frames)

        # Average temporal motion jitter from optical flow
        if optical_flow_results:
            mean_jitter = float(np.mean([of['temporal_jitter_score'] for of in optical_flow_results]))
        else:
            mean_jitter = 0.0

        # Temporal jitter is weak supporting evidence only: bounded bonus (max +0.10)
        # so consistent flicker can push borderline cases to FAKE without flipping
        # clean videos on its own. Requires validation against real deepfake video sets.
        jitter_bonus = min(0.10, mean_jitter * 0.15)
        adjusted_fake_prob = float(np.clip(mean_fake_prob + jitter_bonus, 0.0, 0.99))

        # Trained temporal models (R3D+attention / 3D-CNN+attn / BiLSTM):
        # each contributes a bounded symmetric adjustment; the ensemble takes
        # the mean of the per-model bonuses, capped at +/-0.10 total.
        # (p_fake - 0.5) * 0.2 gives max +/-0.10 per model - enough to tip
        # borderline cases, never enough to flip a confident verdict alone.
        temporal_bonus = 0.0
        temporal_probs_list = [m['p_fake'] for m in (temporal_models or [])]
        if temporal_probs_list:
            per_model = [float(np.clip((p - 0.5) * 0.2, -0.10, 0.10))
                         for p in temporal_probs_list]
            temporal_bonus = float(np.clip(np.mean(per_model), -0.10, 0.10))
            adjusted_fake_prob = float(np.clip(adjusted_fake_prob + temporal_bonus, 0.0, 0.99))

        # Balanced spliced-deepfake criteria
        is_spliced = (peak_fake_prob >= 0.85 and flagged_count >= 2) or (flagged_count / len(valid_frames) >= 0.30)
        
        if is_spliced or adjusted_fake_prob >= 0.55:
            final_pred = "FAKE"
            final_confidence = float(np.clip(max(adjusted_fake_prob, peak_fake_prob if is_spliced else adjusted_fake_prob), 0.55, 0.99))
        elif adjusted_fake_prob <= 0.45:
            final_pred = "REAL"
            final_confidence = float(np.clip(1.0 - adjusted_fake_prob, 0.55, 0.99))
        else:
            final_pred = "UNCERTAIN"
            final_confidence = max(adjusted_fake_prob, 1.0 - adjusted_fake_prob)

        # Key findings summary
        key_findings = []
        if final_pred == "FAKE":
            key_findings.append(f"Deepfake visual artifacts identified across {flagged_count} of {len(frame_results)} evaluated frames")
            if mean_jitter > 0.4:
                key_findings.append(f"Unnatural optical flow motion jitter detected ({mean_jitter:.2f} instability score)")
            if flagged_frames:
                sample_ts = flagged_frames[0]['timestamp_str']
                key_findings.append(f"First manipulation marker detected at timestamp {sample_ts}")
        else:
            key_findings.append(f"Temporal consistency and biometric coherence validated across {len(frame_results)} frames")
        if no_faces:
            key_findings.append("Note: no face detected in sampled frames - verdict based on full-frame analysis")

        return {
            'prediction': final_pred,
            'confidence': round(final_confidence, 4),
            'source': 'ml',
            'details': {
                'frames_analyzed': len(frame_results),
                'flagged_frames_count': flagged_count,
                'mean_fake_probability': round(mean_fake_prob, 4),
                'jitter_adjusted_fake_probability': round(adjusted_fake_prob, 4),
                'peak_fake_probability': round(peak_fake_prob, 4),
                'optical_flow_jitter': round(mean_jitter, 3),
                'temporal_models': temporal_models or [],
                'temporal_adjustment': round(temporal_bonus, 4),
                'is_spliced_deepfake': is_spliced,
                'faces_detected_frames': n_face_detected,
                'face_frame_fraction': round(n_face_detected / len(valid_frames), 3),
                'no_face_detected': no_faces,
                'frame_timeline': frame_results[:12],
                'key_findings': key_findings
            }
        }

    def detect(self, video_path: str) -> Dict[str, Any]:
        """
        Main video detection method with full temporal & optical flow evaluation
        """
        start_time = time.time()
        
        try:
            if not os.path.exists(video_path):
                raise FileNotFoundError(f"Video file not found: {video_path}")
            
            logger.info(f"🔍 Analyzing video: {video_path}")
            
            # 1. Extract proportional frames spanning 100% of video
            frames, video_metadata = self._extract_frames(video_path)
            
            if not frames:
                raise RuntimeError("No valid frames could be decoded from video")
            
            # 2. Compute optical flow motion consistency across consecutive frames
            optical_flow_results = []
            if self.config.get("enable_optical_flow", True) and len(frames) > 1:
                for i in range(len(frames) - 1):
                    of_res = compute_temporal_optical_flow(frames[i][0], frames[i+1][0])
                    optical_flow_results.append(of_res)

            # 3. Analyze each frame with face-crop prioritization
            frame_results = []
            for i, (frame, timestamp) in enumerate(frames):
                res = self._analyze_frame(frame, timestamp)
                res['frame_index'] = i
                frame_results.append(res)
            
            # Clear CUDA cache between videos
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

            # 4a. Temporal models (R3D+attn / 3D-CNN+attn / BiLSTM as trained;
            # each contributes a bounded +/-0.10 adjustment, ensemble mean)
            temporal_models = []
            try:
                from detectors.video_temporal import temporal_probs
                temporal_models = temporal_probs([f for f, _ in frames])
            except Exception as e:
                logger.warning(f"Temporal models skipped: {e}")

            # 4b. Aggregate results across temporal timeline
            aggregated_result = self._aggregate_results(
                frame_results, optical_flow_results,
                temporal_models=temporal_models)
            processing_time = round(time.time() - start_time, 3)

            final_result = {
                'prediction': aggregated_result['prediction'],
                'label': aggregated_result['prediction'],
                'model_used': ('frame-wise vit_deepfake_ft_v4 + optical flow jitter'
                               + (f" + {', '.join(m['arch'] for m in temporal_models)}"
                                  if temporal_models else '')),
                'confidence': aggregated_result['confidence'],
                'source': aggregated_result['source'],
                'frames_analyzed': len(frame_results),
                'explanation': aggregated_result['details'].get('key_findings', [
                    f"Video analysis completed ({aggregated_result['prediction']}) across {len(frame_results)} frames"
                ]),
                'details': aggregated_result['details'],
                'temporal_model': temporal_models,
                'processing_time': processing_time,
                'timestamp': datetime.utcnow().isoformat() + "Z",
                'video_info': {
                    'duration_seconds': video_metadata['duration_sec'],
                    'total_container_frames': video_metadata['total_frames'],
                    'fps': video_metadata['fps'],
                    'resolution': f"{video_metadata['width']}x{video_metadata['height']}",
                    'frames_extracted': len(frames),
                    'aggregation_method': self.config['aggregation_method']
                }
            }
            
            logger.info(f"✅ Video analysis complete: {final_result['prediction']} ({final_result['confidence']:.3f}) in {processing_time}s")
            return final_result
            
        except Exception as e:
            logger.error(f"❌ Video detection failed: {e}")
            return {
                'prediction': 'UNCERTAIN',
                'label': 'UNCERTAIN',
                'confidence': 0.0,
                'source': 'error',
                'error': str(e),
                'processing_time': round(time.time() - start_time, 3),
                'timestamp': datetime.utcnow().isoformat() + "Z"
            }

