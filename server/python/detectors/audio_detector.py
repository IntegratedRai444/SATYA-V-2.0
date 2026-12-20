"""
Audio Deepfake Detector - REAL HUGGING FACE MODELS ONLY
Fine-tuned Wav2Vec2 audio deepfake classification + Acoustic Spectral Forensics
"""

import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Safe Hugging Face Cache Setup
try:
    _user_cache = os.path.expanduser('~/.cache/huggingface')
    os.makedirs(_user_cache, exist_ok=True)
    os.environ['HF_HOME'] = _user_cache
    os.environ['TRANSFORMERS_CACHE'] = os.path.join(_user_cache, 'transformers')
    os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(_user_cache, 'hub')
except Exception as _e:
    logger.warning(f"Could not initialize default HF cache: {_e}")

# Load .env file at module level for HF_TOKEN
try:
    from dotenv import load_dotenv
    load_dotenv()
    load_dotenv('../../.env')
except Exception as _e:
    logger.warning(f"Could not load .env file: {_e}")

# Clean up any bogus HF_TOKEN values (never poison process env with 'test')
_raw_hf_token = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HUGGINGFACE_API_KEY") or "").strip()
if _raw_hf_token.lower() in ("test", "none", "null", "dummy", "placeholder"):
    for _k in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGINGFACE_API_KEY"):
        os.environ.pop(_k, None)
    logger.info("Cleared placeholder HF_TOKEN from environment")
elif _raw_hf_token:
    logger.info(f"HF_TOKEN configured ({_raw_hf_token[:6]}...)")

# Try to import torch
try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError as e:
    logger.warning(f"PyTorch not available: {e}")
    TORCH_AVAILABLE = False
    torch = None

# Try to import transformers
try:
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    TRANSFORMERS_AVAILABLE = True
    logger.info("✅ Transformers available for Hugging Face audio models")
except ImportError as e:
    logger.warning(f"Transformers not available: {e}")
    TRANSFORMERS_AVAILABLE = False

# Try to load librosa for acoustic forensics
try:
    import librosa
    LIBROSA_AVAILABLE = True
    logger.info("✅ Librosa available for acoustic spectral forensics")
except ImportError as e:
    logger.info("ℹ️ Librosa optional package not installed - using Scipy / Soundfile for audio decoding")
    LIBROSA_AVAILABLE = False


def _get_prediction_reason(prediction: str, confidence: float, modality: str = "audio") -> str:
    """Generate human-readable reason for prediction"""
    if prediction == "inconclusive" or prediction == "uncertain":
        return f"Medium confidence ({confidence:.2f}) - uncertain authenticity"
    elif "fake" in prediction.lower():
        return f"Confidence ({confidence:.2f}) - synthetic voice / deepfake acoustic artifacts detected"
    else:
        return f"Confidence ({confidence:.2f}) - authentic human vocal tract dynamics detected"


def _load_audio_safe(audio_input: Any, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Load audio from file path or numpy array safely"""
    if isinstance(audio_input, np.ndarray):
        audio = audio_input.astype(np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1)
        max_val = np.max(np.abs(audio)) if len(audio) > 0 else 1.0
        return (audio / (max_val or 1.0)), target_sr

    if LIBROSA_AVAILABLE and isinstance(audio_input, (str, Path)):
        try:
            return librosa.load(str(audio_input), sr=target_sr)
        except Exception:
            pass

    # Fallback to scipy.io.wavfile
    try:
        from scipy.io import wavfile
        from scipy import signal
        sr, data = wavfile.read(audio_input)
        data = data.astype(np.float32)
        if data.ndim > 1:
            data = np.mean(data, axis=-1)
        max_val = np.max(np.abs(data)) if len(data) > 0 else 1.0
        data = data / (max_val or 1.0)
        if sr != target_sr and len(data) > 0:
            num_samples = int(len(data) * target_sr / sr)
            data = signal.resample(data, num_samples)
        return data, target_sr
    except Exception:
        pass

    # Fallback to standard wave module
    try:
        import wave
        with wave.open(str(audio_input), 'rb') as wf:
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            frames = wf.readframes(n_frames)
            data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            return data, sr
    except Exception as e:
        logger.error(f"Failed to load audio file {audio_input}: {e}")
        return np.zeros(target_sr, dtype=np.float32), target_sr


def analyze_spectral_forensics(audio: np.ndarray, sr: int = 16000) -> Dict[str, Any]:
    """
    Perform deep acoustic spectral forensics on audio waveform with Voice Activity filtering:
    1. Zero Crossing Rate (ZCR) variance
    2. Spectral rolloff standard deviation
    3. MFCC variability across frequency bands
    4. Spectral flatness
    """
    if not LIBROSA_AVAILABLE:
        return {"naturalness_score": 0.5, "reliability": "low"}
    
    try:
        if len(audio) == 0:
            return {"naturalness_score": 0.5, "reliability": "low"}
        
        # Voice Activity Filtering (filter out low-energy room silence to prevent false positive flags)
        try:
            rms = librosa.feature.rms(y=audio)[0]
            active_mask = rms > (np.mean(rms) * 0.25)
            if np.any(active_mask):
                hop_len = len(audio) // len(rms)
                active_indices = np.where(active_mask)[0]
                active_audio = np.concatenate([
                    audio[idx * hop_len : min(len(audio), (idx + 1) * hop_len)] 
                    for idx in active_indices[:1500]
                ])
            else:
                active_audio = audio
        except Exception:
            active_audio = audio

        if len(active_audio) < int(0.5 * sr):
            active_audio = audio

        # 1. Zero crossing rate variance
        zcr = librosa.feature.zero_crossing_rate(active_audio)
        zcr_var = float(np.var(zcr))
        
        # 2. Spectral rolloff standard deviation
        rolloff = librosa.feature.spectral_rolloff(y=active_audio, sr=sr)
        rolloff_std = float(np.std(rolloff))
        
        # 3. MFCC variability
        mfccs = librosa.feature.mfcc(y=active_audio, sr=sr, n_mfcc=13)
        mfcc_var = float(np.mean(np.var(mfccs, axis=1)))
        
        # 4. Spectral flatness
        flatness = float(np.mean(librosa.feature.spectral_flatness(y=active_audio)))
        
        # Score calculation - updated for TTS detection
        # TTS characteristics: low ZCR variance, low rolloff std, high MFCC variance, very low flatness
        score = 0.0
        # Low ZCR variance indicates synthetic speech (TTS is too uniform)
        if zcr_var < 0.0001:
            score += 0.25  # Very low ZCR variance = likely TTS
        elif zcr_var < 0.001:
            score += 0.15  # Moderately low
        else:
            score += 0.05  # Natural speech has higher ZCR variance

        # Low rolloff std indicates synthetic speech
        if rolloff_std < 100:
            score += 0.25  # Very low spectral variation = TTS
        elif rolloff_std < 300:
            score += 0.15
        else:
            score += 0.05

        # High MFCC variance can indicate TTS artifacts
        if mfcc_var > 120:
            score += 0.25  # Very high MFCC variance = TTS artifacts
        elif mfcc_var > 60:
            score += 0.15
        else:
            score += 0.05

        # Very low spectral flatness indicates tonal/TTS-like speech
        if flatness < 0.0001:
            score += 0.25  # Very tonal = TTS
        elif flatness < 0.001:
            score += 0.15
        else:
            score += 0.05

        return {
            "tts_artifact_score": score,
            "naturalness_score": score,  # Legacy alias (higher = more synthetic/TTS artifacts)
            "zcr_variance": zcr_var,
            "rolloff_std": rolloff_std,
            "mfcc_variance": mfcc_var,
            "spectral_flatness": flatness,
            "reliability": "high"
        }
    except Exception as e:
        logger.warning(f"Spectral forensics calculation error: {e}")
        return {"naturalness_score": 0.5, "error": str(e), "reliability": "low"}


def _extract_audio_chunks(audio: np.ndarray, sr: int = 16000, chunk_duration: float = 3.5, overlap_duration: float = 1.0) -> List[Dict[str, Any]]:
    """Split long audio into overlapping temporal windows for linear memory and timeline precision"""
    chunk_samples = int(chunk_duration * sr)
    overlap_samples = int(overlap_duration * sr)
    step_samples = max(chunk_samples - overlap_samples, int(1.0 * sr))
    
    if len(audio) <= chunk_samples:
        return [{"audio": audio, "start_sec": 0.0, "end_sec": round(len(audio) / sr, 2)}]
        
    chunks = []
    start = 0
    while start < len(audio):
        end = min(len(audio), start + chunk_samples)
        chunk_slice = audio[start:end]
        if len(chunk_slice) < int(0.75 * sr):
            break
        # Pad chunk if shorter than chunk_samples
        if len(chunk_slice) < chunk_samples:
            chunk_slice = np.pad(chunk_slice, (0, chunk_samples - len(chunk_slice)))
            
        chunks.append({
            "audio": chunk_slice,
            "start_sec": round(start / sr, 2),
            "end_sec": round(end / sr, 2)
        })
        start += step_samples
        if end >= len(audio):
            break
            
    return chunks


# Fine-tuned Audio Deepfake Models on Hugging Face
AUDIO_MODEL_CANDIDATES = [
    "abhishtagatya/wav2vec2-base-960h-itw-deepfake",
    "Hemgg/Deepfake-audio-detection"
]

HF_AUDIO_MODEL = None
HF_AUDIO_EXTRACTOR = None
HF_AUDIO_MODEL_LOADED = False


def load_audio_deepfake_model():
    """Lazy-load pretrained fine-tuned audio deepfake classification model."""
    global HF_AUDIO_MODEL, HF_AUDIO_EXTRACTOR, HF_AUDIO_MODEL_LOADED

    if HF_AUDIO_MODEL is not None and HF_AUDIO_EXTRACTOR is not None:
        return HF_AUDIO_MODEL, HF_AUDIO_EXTRACTOR, True

    token = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HUGGINGFACE_API_KEY") or "").strip()
    if token.lower() in ("test", "none", "null", "dummy", "placeholder"):
        token = None

    if TRANSFORMERS_AVAILABLE and TORCH_AVAILABLE:
        for model_name in AUDIO_MODEL_CANDIDATES:
            try:
                logger.info(f"Loading pretrained audio deepfake model: {model_name}")
                extractor_kwargs = {"token": token} if token else {}
                model_kwargs = {"token": token} if token else {}
                # Some fine-tuned Wav2Vec2 repos omit preprocessor_config.json; fall back cleanly to wav2vec2-base
                try:
                    extractor = AutoFeatureExtractor.from_pretrained(model_name, **extractor_kwargs)
                except OSError:
                    extractor = AutoFeatureExtractor.from_pretrained("facebook/wav2vec2-base", **extractor_kwargs)
                model = AutoModelForAudioClassification.from_pretrained(model_name, **model_kwargs)

                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model.to(device)
                model.eval()

                HF_AUDIO_EXTRACTOR = extractor
                HF_AUDIO_MODEL = model
                HF_AUDIO_MODEL_LOADED = True

                logger.info(f"✅ Audio deepfake model loaded: {model_name} (device: {device})")
                return model, extractor, True
            except Exception as e:
                logger.warning(f"Failed to load audio model {model_name}: {e}")
                continue

    HF_AUDIO_MODEL_LOADED = False
    logger.warning("⚠️ Audio ML model unavailable - using Acoustic Spectral Forensics fallback")
    return None, None, False


# Lazy-loaded on first inference (do NOT block startup or eat RAM on import)
HF_AUDIO_MODEL = None
HF_AUDIO_EXTRACTOR = None
HF_AUDIO_MODEL_LOADED = False


def hugging_face_audio_inference(audio_path_or_array: Any) -> Dict[str, Any]:
    """Real inference using sliding-window chunked Wav2Vec2 + Spectral Forensics"""
    start_time = time.time()
    
    try:
        # Ensure ML model is lazy-loaded on first call
        if HF_AUDIO_MODEL is None or HF_AUDIO_EXTRACTOR is None:
            load_audio_deepfake_model()

        audio, sr = _load_audio_safe(audio_path_or_array, target_sr=16000)
        total_duration = round(len(audio) / sr, 2)
        
        # Run spectral forensics as supplementary metadata
        spectral_info = analyze_spectral_forensics(audio, sr)
        
        if not HF_AUDIO_MODEL_LOADED or HF_AUDIO_MODEL is None or HF_AUDIO_EXTRACTOR is None:
            # Fall back to acoustic spectral forensic analysis
            artifact_score = spectral_info.get("tts_artifact_score", spectral_info.get("naturalness_score", 0.5))
            if artifact_score >= 0.65:
                pred = "likely_fake"
                confidence = float(np.clip(artifact_score, 0.55, 0.85))
            elif artifact_score <= 0.30:
                pred = "likely_real"
                confidence = float(np.clip(1.0 - artifact_score, 0.55, 0.85))
            else:
                pred = "uncertain"
                confidence = 0.50

            return {
                'prediction': pred,
                'confidence': confidence,
                'source': 'forensic_spectral',
                'reliability': 'low',
                'reason': _get_prediction_reason(pred, confidence, 'audio'),
                'model_used': 'Acoustic Spectral Forensics Engine (ML fallback)',
                'details': {
                    'spectral_forensics': spectral_info,
                    'audio_length': total_duration,
                    'segments_evaluated': 1
                },
                'processing_time': time.time() - start_time
            }
        
        # Split audio into sliding temporal chunks
        chunks = _extract_audio_chunks(audio, sr=16000, chunk_duration=3.5, overlap_duration=1.0)
        device = next(HF_AUDIO_MODEL.parameters()).device
        id2label = getattr(HF_AUDIO_MODEL.config, 'id2label', {0: 'bona-fide', 1: 'spoof'})

        # Resolve fake/real class indices robustly from id2label
        fake_idx = None
        real_idx = None
        for idx, lbl in id2label.items():
            l = str(lbl).lower()
            idx_int = int(idx)
            if any(t in l for t in ('spoof', 'fake', 'synthetic', 'generated', 'aivoice', 'deepfake')):
                fake_idx = idx_int
            elif any(t in l for t in ('bona', 'real', 'human', 'authentic', 'genuine')):
                real_idx = idx_int
        if fake_idx is None:
            fake_idx = 1 if len(id2label) > 1 else 0
        if real_idx is None:
            real_idx = 0 if fake_idx != 0 else 1
        
        chunk_results = []
        
        for c in chunks:
            inputs = HF_AUDIO_EXTRACTOR(c["audio"], sampling_rate=16000, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = HF_AUDIO_MODEL(**inputs)
                logits = outputs.logits
                probabilities = F.softmax(logits, dim=-1)[0]
                
            fake_prob = float(probabilities[fake_idx].item()) if fake_idx < probabilities.shape[0] else 0.5
            real_prob = float(probabilities[real_idx].item()) if real_idx < probabilities.shape[0] else (1.0 - fake_prob)
            is_chunk_fake = fake_prob >= 0.55
            conf_val = max(fake_prob, real_prob)
            
            chunk_results.append({
                "start": f"{int(c['start_sec'] // 60)}:{int(c['start_sec'] % 60):02d}",
                "end": f"{int(c['end_sec'] // 60)}:{int(c['end_sec'] % 60):02d}",
                "start_sec": c["start_sec"],
                "end_sec": c["end_sec"],
                "verdict": "FLAGGED (AI SYNTHETIC)" if is_chunk_fake else "AUTHENTIC HUMAN",
                "is_fake": is_chunk_fake,
                "fake_probability": round(fake_prob, 3),
                "confidence": round(conf_val, 3)
            })
            
        all_fake_probs = [c["fake_probability"] for c in chunk_results]
        mean_fake_prob = float(np.mean(all_fake_probs))
        peak_fake_prob = float(np.max(all_fake_probs))
        flagged_count = sum(1 for c in chunk_results if c["is_fake"])
        n_chunks = len(chunk_results)

        # Balanced aggregation (avoid letting 1 noisy chunk flip an entire real recording)
        is_spliced_fake = (peak_fake_prob >= 0.85 and flagged_count >= 2) or (n_chunks == 1 and peak_fake_prob >= 0.55)
        if mean_fake_prob >= 0.55 or is_spliced_fake:
            safe_pred = "likely_fake"
            overall_conf = max(mean_fake_prob, peak_fake_prob if is_spliced_fake else mean_fake_prob)
        elif mean_fake_prob <= 0.45:
            safe_pred = "likely_real"
            overall_conf = 1.0 - mean_fake_prob
        else:
            safe_pred = "uncertain"
            overall_conf = max(mean_fake_prob, 1.0 - mean_fake_prob)

        source = 'ml'
        reason = _get_prediction_reason(safe_pred, overall_conf, 'audio')

        # Short audio check
        if total_duration < 2.0:
            overall_conf = float(np.clip(overall_conf * 0.85, 0.50, 0.80))

        processing_time = time.time() - start_time

        return {
            'prediction': safe_pred,
            'confidence': round(overall_conf, 4),
            'source': source,
            'reliability': 'high' if overall_conf >= 0.75 else 'medium' if overall_conf >= 0.55 else 'low',
            'reason': reason,
            'model_used': f"Hugging Face - {getattr(HF_AUDIO_MODEL.config, 'name_or_path', 'Wav2Vec2 Deepfake Detector')}",
            'details': {
                'model': str(getattr(HF_AUDIO_MODEL.config, 'name_or_path', 'wav2vec2')),
                'device': str(device),
                'id2label': id2label,
                'audio_length': total_duration,
                'chunks_evaluated': n_chunks,
                'flagged_segments': flagged_count,
                'mean_fake_probability': round(mean_fake_prob, 4),
                'peak_fake_probability': round(peak_fake_prob, 4),
                'segment_timeline': chunk_results,
                'spectral_forensics': spectral_info
            },
            'processing_time': processing_time
        }
        
    except Exception as e:
        logger.error(f"Audio deepfake inference failed: {e}")
        return {
            'prediction': 'uncertain',
            'confidence': 0.0,
            'error': str(e),
            'source': 'fallback',
            'processing_time': time.time() - start_time
        }


class AudioDetector:
    """
    Audio deepfake detector using real fine-tuned Wav2Vec2 + Spectral Forensics
    """

    def __init__(self, config: Optional[Dict] = None):
        """Initialize audio detector with real ML models."""
        self.config = config or self._default_config()
        self.version = "2.2.0-REAL-WAV2VEC2"
        self.model_loaded = HF_AUDIO_MODEL_LOADED
        self.model = HF_AUDIO_MODEL
        self.extractor = HF_AUDIO_EXTRACTOR
        self.initialized = True
        self.loaded = True
        logger.info(f"✅ AudioDetector initialized (Wav2Vec2 ML loaded: {self.model_loaded})")

    def _default_config(self) -> Dict[str, Any]:
        return {
            "sample_rate": 16000,
            "duration": 3.0,
            "confidence_threshold": 0.6,
        }

    def is_ready(self) -> bool:
        return self.initialized and self.loaded

    def get_model_status(self) -> Dict[str, Any]:
        return {
            "status": "healthy" if self.loaded else "unhealthy",
            "models_loaded": ["wav2vec2_deepfake_classifier"] if self.model_loaded else ["spectral_forensics"],
            "total_models_found": 1 if self.model_loaded else 0,
            "model_loaded": self.model_loaded
        }

    def detect(self, audio_input: Any, sample_rate: int = 16000) -> Dict[str, Any]:
        """Main audio deepfake detection method"""
        start_time = time.time()
        
        try:
            if isinstance(audio_input, str) and not os.path.exists(audio_input):
                return {
                    'prediction': 'unavailable',
                    'confidence': 0.0,
                    'source': 'disabled',
                    'reason': 'Audio file not found',
                    'audio_status': 'error',
                    'processing_time': time.time() - start_time,
                    'timestamp': datetime.utcnow().isoformat()
                }
            
            logger.info("🔍 Analyzing audio with real deepfake detector...")
            result = hugging_face_audio_inference(audio_input)
            
            pred = result.get('prediction', 'uncertain').lower()
            prediction_label = "FAKE" if "fake" in pred else "REAL" if "real" in pred else "UNCERTAIN"
            
            return {
                'prediction': prediction_label,
                'confidence': result.get('confidence', 0.5),
                'source': result.get('source', 'ml'),
                'model_used': result.get('model_used', 'Wav2Vec2 Deepfake Detector'),
                'reason': result.get('reason', 'Audio analysis completed'),
                'details': result.get('details', {}),
                'processing_time': result.get('processing_time', time.time() - start_time),
                'timestamp': datetime.utcnow().isoformat()
            }
        except Exception as e:
            logger.error(f"❌ Audio detection failed: {e}")
            return {
                'prediction': 'UNCERTAIN',
                'confidence': 0.0,
                'source': 'error',
                'reason': f'Audio detection error: {str(e)}',
                'error': str(e),
                'processing_time': time.time() - start_time,
                'timestamp': datetime.utcnow().isoformat()
            }
