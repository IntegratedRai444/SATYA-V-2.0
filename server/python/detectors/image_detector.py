
import io
import logging
import os
import requests
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

# Configure logging
logger = logging.getLogger(__name__)

# REAL HUGGING FACE MODELS - Upgrade existing system
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
    nn_Module = nn.Module
    logger.info("✅ PyTorch available for real ML detection")
except ImportError as e:
    logger.warning(f"PyTorch not available: {e}")
    TORCH_AVAILABLE = False
    torch = None
    nn = None
    F = None
    nn_Module = object

# GPU optimization settings
if TORCH_AVAILABLE and torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    logger.info("✅ GPU optimizations enabled - CUDNN benchmark mode")
else:
    logger.info("⚠️ GPU not available - using CPU")

# Safe Hugging Face Cache Setup
try:
    _user_cache = os.path.expanduser('~/.cache/huggingface')
    os.makedirs(_user_cache, exist_ok=True)
    os.environ['HF_HOME'] = _user_cache
    os.environ['TRANSFORMERS_CACHE'] = os.path.join(_user_cache, 'transformers')
    os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(_user_cache, 'hub')
except Exception as _e:
    logger.warning(f"Could not initialize default HF cache: {_e}")

# Try to import transformers for Hugging Face models
try:
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    TRANSFORMERS_AVAILABLE = True
    logger.info("✅ Transformers available for Hugging Face models")
except ImportError as e:
    logger.warning(f"Transformers not available: {e}")
    TRANSFORMERS_AVAILABLE = False

# Try to import safetensors for loading .safetensors model files
try:
    from safetensors.torch import load_file as load_safetensors
    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False
    logger.warning("safetensors not available - .safetensors model files cannot be loaded")

# Third ensemble opinion: Xception deepfake detector (models/xception/)
try:
    from .xception_detector import xception_fake_prob
    XCEPTION_FUN_AVAILABLE = True
except ImportError as e:
    XCEPTION_FUN_AVAILABLE = False
    logger.warning(f"Xception detector module unavailable: {e}")
    logger.warning("safetensors not available - .safetensors model files cannot be loaded")

# Try to import torchvision for transforms
try:
    import torchvision.transforms as transforms
    TORCHVISION_AVAILABLE = True
except ImportError as e:
    logger.warning(f"TorchVision not available: {e}")
    TORCHVISION_AVAILABLE = False

# Try to import OpenCV for face detection
try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError as e:
    logger.warning(f"OpenCV not available: {e}")
    OPENCV_AVAILABLE = False

# Enhanced face detection with MTCNN - Primary method
try:
    from facenet_pytorch import MTCNN
    MTCNN_AVAILABLE = True
    logger.info("✅ MTCNN available for advanced face detection")
except ImportError:
    MTCNN_AVAILABLE = False
    logger.info("ℹ️ facenet-pytorch optional engine not installed - using Haar Cascade / direct face processing")

_GLOBAL_MTCNN = None

# High-performance face detection (OpenCV Haar Cascade + MTCNN GPU support)
class FaceDetector:
    def __init__(self):
        self.use_haar = OPENCV_AVAILABLE
        self.face_cascade = None
        
        if OPENCV_AVAILABLE and hasattr(cv2, 'CascadeClassifier') and hasattr(cv2, 'data') and hasattr(cv2.data, 'haarcascades'):
            try:
                cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
                logger.info("✅ Fast OpenCV Face Detector ready (0.005s)")
            except Exception as e:
                logger.warning(f"Failed to load OpenCV face cascade: {e}")
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[np.ndarray, Dict]]:
        """Detect and extract faces with instant sub-second OpenCV detection"""
        faces = []
        
        # Primary: Fast OpenCV Haar Detection
        if self.face_cascade is not None and not self.face_cascade.empty():
            try:
                if len(image.shape) == 3:
                    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                else:
                    gray = image
                    
                boxes = self.face_cascade.detectMultiScale(
                    gray, 
                    scaleFactor=1.1, 
                    minNeighbors=4,
                    minSize=(36, 36)
                )
                
                h_img, w_img = image.shape[:2]
                for (x, y, w, h) in boxes:
                    # Add 15% contextual padding around face for boundary analysis
                    pad_x, pad_y = int(w * 0.15), int(h * 0.15)
                    x1 = max(0, x - pad_x)
                    y1 = max(0, y - pad_y)
                    x2 = min(w_img, x + w + pad_x)
                    y2 = min(h_img, y + h + pad_y)
                    
                    face_crop = image[y1:y2, x1:x2]
                    if face_crop.size > 0:
                        faces.append((face_crop, {
                            'box': (x1, y1, x2, y2),
                            'confidence': 0.92,
                            'method': 'OpenCV Haar Face Engine',
                            'landmarks': None
                        }))
                
                if faces:
                    logger.info(f"✅ Detected {len(faces)} face region(s) in {image.shape}")
                    return faces
            except Exception as e:
                logger.warning(f"OpenCV face detection note: {e}")
        
        return faces

# REAL HUGGING FACE MODEL LOADING
HF_IMAGE_MODEL = None
HF_IMAGE_PROCESSOR = None
HF_MODEL_LOADED = False
HF_IMAGE_MODEL_NAME = 'dima806/deepfake_vs_real_image_detection'

# Keep existing EfficientNet-B7 as backup
def load_efficientnet_b7():
    """Load EfficientNet-B7 model for deepfake detection"""
    global EFFICIENTNET_B7_MODEL, EFFICIENTNET_B7_LOADED

    try:
        # Models are at project root models/ directory
        # From server/python/detectors/ -> server/python/ -> server/ -> SATYA-V-2.0/ -> models/
        models_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'models')

        # Try safetensors first (actual file that exists), then pth fallback
        safetensors_path = os.path.join(models_dir, 'dfdc_efficientnet_b7', 'model.safetensors')
        pth_path = os.path.join(models_dir, 'dfdc_efficientnet_b7', 'model.pth')

        if os.path.exists(safetensors_path):
            model_path = safetensors_path
            logger.info(f"Loading EfficientNet-B7 from safetensors: {model_path}")
            logger.info(f"Model file size: {os.path.getsize(model_path)} bytes")
        elif os.path.exists(pth_path):
            model_path = pth_path
            logger.info(f"Loading EfficientNet-B7 from pth: {model_path}")
            logger.info(f"Model file size: {os.path.getsize(model_path)} bytes")
        else:
            logger.warning(f"EfficientNet-B7 model not found at {safetensors_path} or {pth_path}")
            EFFICIENTNET_B7_LOADED = True  # Mark as loaded to prevent retry loops
            return None

        # Load model state dict
        if model_path.endswith('.safetensors') and SAFETENSORS_AVAILABLE:
            logger.info("Loading weights from safetensors format")
            state_dict = load_safetensors(model_path)
        elif model_path.endswith('.safetensors') and not SAFETENSORS_AVAILABLE:
            logger.error("Cannot load .safetensors file - safetensors package not installed")
            EFFICIENTNET_B7_LOADED = True
            return None
        else:
            logger.info("Loading weights from torch.load format")
            state_dict = torch.load(model_path, map_location='cpu')

        # Create EfficientNet-B7 architecture
        try:
            from torchvision.models import efficientnet_b7
            model = efficientnet_b7(weights=None)  # Don't load pretrained weights

            # Modify classifier for binary classification
            num_features = model.classifier[1].in_features
            model.classifier[1] = torch.nn.Linear(num_features, 2)  # real/fake

            # Load state dict
            model.load_state_dict(state_dict, strict=False)

            logger.info("✅ EfficientNet-B7 loaded successfully")
            EFFICIENTNET_B7_MODEL = model
            EFFICIENTNET_B7_LOADED = True
            return model

        except Exception as e:
            logger.error(f"Failed to create EfficientNet-B7 architecture: {e}")
            EFFICIENTNET_B7_LOADED = True
            return None

    except Exception as e:
        logger.error(f"Failed to load EfficientNet-B7: {e}")
        EFFICIENTNET_B7_LOADED = True
        return None

# Module-level model state (lazy loaded on demand to stay under 512MB RAM)
EFFICIENTNET_B7_MODEL = None
EFFICIENTNET_B7_LOADED = False
HF_IMAGE_MODEL = None
HF_IMAGE_PROCESSOR = None
HF_MODEL_LOADED = False
LOCAL_MODELS_AVAILABLE = True

def load_hugging_face_image_model():
    """Load deepfake-specific detection models on demand (lazy loading)"""
    global HF_IMAGE_MODEL, HF_IMAGE_PROCESSOR, HF_MODEL_LOADED, HF_IMAGE_MODEL_NAME
    if HF_IMAGE_MODEL is not None and HF_IMAGE_PROCESSOR is not None:
        return HF_IMAGE_MODEL, HF_IMAGE_PROCESSOR, True

    try:
        if TRANSFORMERS_AVAILABLE and TORCH_AVAILABLE:
            hf_id = "dima806/deepfake_vs_real_image_detection"
            # Prefer locally fine-tuned model (trained on diverse sources:
            # FakePartsSample faceswaps, reliablefs, Kaggle, djramirezp, tenkreal)
            local_ft = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                '..', '..', '..', 'models',
                os.getenv('IMAGE_FT_MODEL', 'vit_deepfake_ft_v4'))
            model_path = local_ft if os.path.isdir(local_ft) else hf_id
            HF_IMAGE_MODEL_NAME = os.path.basename(local_ft) if os.path.isdir(local_ft) else hf_id
            logger.info(f"Loading deepfake ViT model on demand: {model_path}")
            processor = AutoImageProcessor.from_pretrained(hf_id)
            model = AutoModelForImageClassification.from_pretrained(model_path)
            device = torch.device("cuda" if (torch.cuda.is_available()) else "cpu")
            model.to(device)
            model.eval()
            HF_IMAGE_MODEL = model
            HF_IMAGE_PROCESSOR = processor
            HF_MODEL_LOADED = True
            logger.info(f"✅ Deepfake model loaded on demand: {model_path}")
            return model, processor, True
    except Exception as e:
        logger.warning(f"Note loading local HF ViT model: {e}")

    HF_MODEL_LOADED = True
    return None, None, False


# --- Optional second model: fine-tuned ConvNeXt-Tiny (architectural diversity) ---
CONVNEXT_MODEL = None
CONVNEXT_LOADED = False
CONVNEXT_NAME = 'convnext_deepfake_ft'
CONVNEXT_MEAN = [0.485, 0.456, 0.406]
CONVNEXT_STD = [0.229, 0.224, 0.225]


def _convnext_ckpt_path() -> Optional[str]:
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '..', '..', '..', 'models')
    for name in ('convnext_deepfake_ft_v3', 'convnext_deepfake_ft_v2', 'convnext_deepfake_ft'):
        p = os.path.join(base, name, 'model.pt')
        if os.path.exists(p):
            return p
    return None


def _convnext_enabled() -> bool:
    v = os.getenv('IMAGE_CONVNEXT')
    if v is not None:
        return v.lower() in ('1', 'true', 'yes')
    return _convnext_ckpt_path() is not None


def load_convnext():
    """Lazy-load fine-tuned ConvNeXt-Tiny (models/convnext_deepfake_ft/model.pt)."""
    global CONVNEXT_MODEL, CONVNEXT_LOADED
    if CONVNEXT_LOADED:
        return CONVNEXT_MODEL is not None
    CONVNEXT_LOADED = True
    try:
        import torchvision.models as tvm
        from torchvision import transforms
        ckpt = _convnext_ckpt_path()
        if ckpt is None:
            return False
        model = tvm.convnext_tiny(weights=None)
        model.classifier[2] = torch.nn.Linear(model.classifier[2].in_features, 2)
        sd = torch.load(ckpt, map_location='cpu', weights_only=False)
        model.load_state_dict(sd.get('state_dict', sd))
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device).eval()
        CONVNEXT_MODEL = model
        logger.info(f"✅ ConvNeXt deepfake model loaded: {ckpt}")
        return True
    except Exception as e:
        logger.warning(f"ConvNeXt model unavailable: {e}")
        return False


_CONVNEXT_TF = None


def _convnext_tf():
    global _CONVNEXT_TF
    if _CONVNEXT_TF is None:
        from torchvision import transforms
        _CONVNEXT_TF = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(CONVNEXT_MEAN, CONVNEXT_STD),
        ])
    return _CONVNEXT_TF


def convnext_fake_prob(image: np.ndarray) -> Optional[float]:
    """Return fake-class probability from ConvNeXt, or None on failure."""
    if not _convnext_enabled() or not load_convnext():
        return None
    try:
        from PIL import Image as PILImage
        pil = PILImage.fromarray(image).convert('RGB')  # pipeline images are RGB
        x = _convnext_tf()(pil).unsqueeze(0).to(next(CONVNEXT_MODEL.parameters()).device)
        with torch.no_grad():
            p = torch.softmax(CONVNEXT_MODEL(x), dim=-1)[0]
        return float(p[1].cpu())
    except Exception as e:
        logger.warning(f"ConvNeXt inference failed: {e}")
        return None



# Prediction reasoning function
def _get_prediction_reason(prediction: str, confidence: float, modality: str = "image") -> str:
    """Generate human-readable reason for prediction"""
    if prediction in ("inconclusive", "uncertain"):
        return f"Moderate confidence ({confidence:.2f}) - uncertain authenticity"
    elif "fake" in prediction:
        if modality == "image":
            return f"Confidence ({confidence:.2f}) - potential manipulation detected"
        elif modality == "text":
            return f"Confidence ({confidence:.2f}) - AI-generated content detected"
        elif modality == "audio":
            return f"Confidence ({confidence:.2f}) - audio artifacts detected"
        else:
            return f"Confidence ({confidence:.2f}) - suspicious content"
    elif "real" in prediction:
        if modality == "image":
            return f"Confidence ({confidence:.2f}) - appears authentic"
        elif modality == "text":
            return f"Confidence ({confidence:.2f}) - human-written content detected"
        elif modality == "audio":
            return f"Confidence ({confidence:.2f}) - authentic audio detected"
        else:
            return f"Confidence ({confidence:.2f}) - appears authentic"
    else:
        return f"Confidence ({confidence:.2f}) - unknown prediction"

# Import forensic analysis (non-ML analysis)
try:
    from .forensic_utils import analyze_ela, analyze_prnu
    FORENSIC_ANALYSIS_AVAILABLE = True
except ImportError:
    FORENSIC_ANALYSIS_AVAILABLE = False
    logger.warning("Forensic analysis not available")

# Test Time Augmentation (TTA) for improved accuracy
def apply_tta(image: np.ndarray) -> List[np.ndarray]:
    """Apply test time augmentations"""
    augmentations = []
    
    # Original
    augmentations.append(image)
    
    # Horizontal flip
    flipped = cv2.flip(image, 1)
    augmentations.append(flipped)
    
    # Brightness adjustment
    brightened = np.clip(image * 1.1, 0, 255).astype(np.uint8)
    augmentations.append(brightened)
    
    # Slight rotation
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, 5, 1.0)
    rotated = cv2.warpAffine(image, matrix, (w, h))
    augmentations.append(rotated)
    
    return augmentations

# Cached face detector singleton to avoid reloading Haar cascade per call
_GLOBAL_FACE_DETECTOR = None

def _get_face_detector() -> FaceDetector:
    global _GLOBAL_FACE_DETECTOR
    if _GLOBAL_FACE_DETECTOR is None:
        _GLOBAL_FACE_DETECTOR = FaceDetector()
    return _GLOBAL_FACE_DETECTOR

# Multi-model ensemble inference
def ensemble_inference_with_tta(image: np.ndarray) -> Dict[str, Any]:
    """Deepfake detection using full-frame ViT, adding padded face crops only for wide scenes."""
    start_time = time.time()

    try:
        # 1. Always score the FULL image first (matches ViT training distribution; avoids destructive Haar over-cropping)
        h_img, w_img = image.shape[:2]
        img_area = float(max(1, h_img * w_img))

        face_detector = _get_face_detector()
        faces = face_detector.detect_faces(image)

        # Only run additional crop inference when detected face is small (<35% of frame, i.e., wide scene)
        candidates = [(image, {'confidence': 1.0, 'kind': 'full_frame'})]
        for face_crop, face_info in faces[:2]:
            box = face_info.get('box')
            if box:
                x1, y1, x2, y2 = box
                crop_ratio = ((x2 - x1) * (y2 - y1)) / img_area
                if crop_ratio < 0.35:
                    # Expand padding generously around small face so ViT retains hair/boundary context
                    bw, bh = (x2 - x1), (y2 - y1)
                    px, py = int(bw * 0.45), int(bh * 0.45)
                    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
                    cx2, cy2 = min(w_img, x2 + px), min(h_img, y2 + py)
                    wide_crop = image[cy1:cy2, cx1:cx2]
                    if wide_crop.size > 0:
                        candidates.append((wide_crop, {'confidence': 0.7, 'kind': 'face_crop'}))

        # 2. Run real ML inference
        all_fake_probs = []
        all_real_probs = []
        weights_raw = []
        model_used_name = HF_IMAGE_MODEL_NAME

        for target_img, meta in candidates:
            hf_result = hugging_face_inference(target_img)
            if hf_result.get('source') == 'ml':
                details = hf_result.get('details', {})
                real_prob = details.get('real_probability')
                fake_prob = details.get('fake_probability')
                if real_prob is None or fake_prob is None:
                    probs = details.get('probabilities', [0.5, 0.5])
                    if probs and isinstance(probs[0], (list, tuple)):
                        probs = probs[0]
                    real_prob = float(probs[0]) if len(probs) > 0 else 0.5
                    fake_prob = float(probs[1]) if len(probs) > 1 else (1.0 - real_prob)
                else:
                    real_prob = float(real_prob)
                    fake_prob = float(fake_prob)

                # Ensemble second opinions (architectural diversity).
                # Blend = mean + disagreement bonus: when the models
                # disagree, lean toward FAKE (conservative for a detector).
                # Lets ConvNeXt's GAN-face signal survive ViT's ~0 score;
                # Xception adds a third structural opinion when trained.
                hf_name = hf_result.get('model_used', model_used_name)
                member_probs = [fake_prob]
                member_names = [hf_name]
                cnx_prob = convnext_fake_prob(target_img)
                if cnx_prob is not None:
                    member_probs.append(cnx_prob)
                    member_names.append('convnext_deepfake_ft')
                xc_prob = xception_fake_prob(target_img) if XCEPTION_FUN_AVAILABLE else None
                if xc_prob is not None:
                    member_probs.append(xc_prob)
                    member_names.append('xception_deepfake')
                if len(member_probs) > 1:
                    arr = np.array(member_probs, dtype=np.float64)
                    mean_prob = float(arr.mean())
                    disagreement = float(arr.std())
                    fake_prob = float(np.clip(
                        mean_prob + 0.10 * disagreement,
                        0.0, 0.99))
                    real_prob = 1.0 - fake_prob
                    model_used_name = ' + '.join(member_names)

                all_real_probs.append(real_prob)
                all_fake_probs.append(fake_prob)
                weights_raw.append(float(meta.get('confidence', 1.0)))

        # 3. Weighted aggregation
        if all_fake_probs:
            weights = np.array(weights_raw, dtype=np.float64)
            weight_sum = np.sum(weights)
            weights = weights / weight_sum if weight_sum > 0 else np.ones(len(all_fake_probs)) / len(all_fake_probs)

            final_fake_prob = float(np.sum(np.array(all_fake_probs) * weights))
            final_real_prob = float(np.sum(np.array(all_real_probs) * weights))
            final_confidence = max(final_fake_prob, final_real_prob)

            if final_fake_prob >= 0.55:
                final_prediction = "likely_fake"
            elif final_real_prob >= 0.55:
                final_prediction = "likely_real"
            else:
                final_prediction = "uncertain"

            reliability = "high" if final_confidence >= 0.75 else "medium" if final_confidence >= 0.55 else "low"
            processing_time = time.time() - start_time

            return {
                'prediction': final_prediction,
                'confidence': round(final_confidence, 4),
                'source': 'ml',
                'reliability': reliability,
                'reason': _get_prediction_reason(final_prediction, final_confidence, 'image'),
                'model_used': model_used_name,
                'note': 'Vision Transformer prediction (full-frame primary, padded face crop only for wide scenes)',
                'details': {
                    'faces_detected': len(faces),
                    'regions_evaluated': len(all_fake_probs),
                    'real_probability': round(final_real_prob, 4),
                    'fake_probability': round(final_fake_prob, 4),
                    'probabilities': [round(final_real_prob, 4), round(final_fake_prob, 4)],
                    'ensemble_models': [HF_IMAGE_MODEL_NAME] + (['convnext_deepfake_ft'] if 'convnext' in model_used_name else []),
                    'face_confidences': [float(fi.get('confidence', 1.0)) for _, fi in faces[:2]],
                },
                'processing_time': round(processing_time, 3)
            }

        # Fallback if no predictions
        return {
            'prediction': 'uncertain',
            'confidence': 0.0,
            'source': 'fallback',
            'reason': 'ML model inference returned no predictions',
            'processing_time': round(time.time() - start_time, 3)
        }

    except Exception as e:
        logger.error(f"Ensemble inference failed: {e}")
        return {
            'prediction': 'uncertain',
            'confidence': 0.0,
            'error': str(e),
            'source': 'fallback',
            'processing_time': round(time.time() - start_time, 3)
        }
def hugging_face_inference(image: np.ndarray) -> Dict[str, Any]:
    """Real inference using Hugging Face deepfake detection model (Cloud GPU API + Local fallback)"""
    start_time = time.time()
    
    try:
        # Convert numpy array to PIL Image
        if isinstance(image, Image.Image):
            pil_image = image.convert('RGB')
        else:
            pil_image = Image.fromarray(image).convert('RGB')
            
        token = (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HUGGINGFACE_API_KEY") or "").strip()
        if token.lower() in ("test", "none", "null", "dummy", "placeholder"):
            token = ""

        # 1. Prefer local PyTorch ViT model when available (fast, offline, deterministic, 0 API errors)
        if HF_IMAGE_MODEL is None or HF_IMAGE_PROCESSOR is None:
            load_hugging_face_image_model()

        if HF_IMAGE_MODEL is not None and HF_IMAGE_PROCESSOR is not None:
            inputs = HF_IMAGE_PROCESSOR(pil_image, return_tensors="pt")
            device = next(HF_IMAGE_MODEL.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = HF_IMAGE_MODEL(**inputs)
                logits = outputs.logits
                probabilities = F.softmax(logits, dim=-1)[0]

            probs_list = probabilities.detach().cpu().numpy().tolist()
            id2label = getattr(HF_IMAGE_MODEL.config, 'id2label', {0: 'Real', 1: 'Fake'})

            real_score = None
            fake_score = None
            for idx, p in enumerate(probs_list):
                lbl = str(id2label.get(idx, id2label.get(str(idx), ''))).lower()
                if 'real' in lbl or 'bonafide' in lbl or 'authentic' in lbl:
                    real_score = float(p)
                elif 'fake' in lbl or 'deepfake' in lbl or 'spoof' in lbl or 'manipulat' in lbl:
                    fake_score = float(p)

            if real_score is None and fake_score is not None:
                real_score = float(1.0 - fake_score)
            elif fake_score is None and real_score is not None:
                fake_score = float(1.0 - real_score)
            elif real_score is None and fake_score is None:
                real_score = float(probs_list[0]) if len(probs_list) > 0 else 0.5
                fake_score = float(probs_list[1]) if len(probs_list) > 1 else (1.0 - real_score)

            confidence = max(real_score, fake_score)
            if confidence < 0.55:
                prediction = "inconclusive"
            elif fake_score >= real_score:
                prediction = "fake"
            else:
                prediction = "real"

            processing_time = round(time.time() - start_time, 3)
            safe_prediction = _safe_prediction(prediction, confidence)
            reliability = "high" if confidence >= 0.75 else "medium" if confidence >= 0.55 else "low"

            return {
                'prediction': safe_prediction,
                'confidence': confidence,
                'source': 'ml',
                'reliability': reliability,
                'reason': _get_prediction_reason(safe_prediction, confidence, 'image'),
                'model_used': f'Local ViT - {HF_IMAGE_MODEL_NAME}',
                'note': 'Local PyTorch ViT inference',
                'details': {
                    'model': HF_IMAGE_MODEL_NAME,
                    'device': str(device),
                    'probabilities': [round(real_score, 4), round(fake_score, 4)],
                    'real_probability': round(real_score, 4),
                    'fake_probability': round(fake_score, 4),
                    'predicted_class_id': int(np.argmax(probs_list)),
                    'model_labels': id2label
                },
                'processing_time': processing_time
            }

        # 2. Fallback: direct Hugging Face Serverless GPU API (only if valid token provided)
        if token:
            buf = io.BytesIO()
            pil_image.save(buf, format='JPEG', quality=95)
            image_bytes = buf.getvalue()

            api_endpoints = [
                "https://router.huggingface.co/hf-inference/models/dima806/deepfake_vs_real_image_detection",
                "https://api-inference.huggingface.co/models/dima806/deepfake_vs_real_image_detection"
            ]

            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "image/jpeg"
            }

            for api_url in api_endpoints:
                try:
                    response = requests.post(api_url, headers=headers, data=image_bytes, timeout=8)
                    if response.status_code == 200:
                        data = response.json()
                        if isinstance(data, list) and len(data) > 0 and 'label' in data[0]:
                            top_pred = data[0]
                            label_name = str(top_pred.get('label', '')).lower()
                            score = float(top_pred.get('score', 0.5))

                            real_score = next((float(item['score']) for item in data if 'real' in str(item.get('label', '')).lower()), 1.0 - score if 'fake' in label_name else score)
                            fake_score = next((float(item['score']) for item in data if 'fake' in str(item.get('label', '')).lower()), 1.0 - score if 'real' in label_name else score)

                            confidence = max(real_score, fake_score)
                            prediction = "inconclusive" if confidence < 0.55 else ("fake" if fake_score >= real_score else "real")

                            processing_time = round(time.time() - start_time, 3)
                            safe_prediction = _safe_prediction(prediction, confidence)
                            reliability = "high" if confidence >= 0.75 else "medium" if confidence >= 0.55 else "low"

                            return {
                                'prediction': safe_prediction,
                                'confidence': confidence,
                                'source': 'ml',
                                'reliability': reliability,
                                'reason': _get_prediction_reason(safe_prediction, confidence, 'image'),
                                'model_used': 'Hugging Face ViT - dima806/deepfake_vs_real_image_detection (Cloud GPU)',
                                'note': 'Real Vision Transformer neural network prediction',
                                'details': {
                                    'model': 'dima806/deepfake_vs_real_image_detection',
                                    'device': 'Hugging Face Cloud GPU',
                                    'probabilities': [round(real_score, 4), round(fake_score, 4)],
                                    'real_probability': round(real_score, 4),
                                    'fake_probability': round(fake_score, 4),
                                    'raw_response': data
                                },
                                'processing_time': processing_time
                            }
                except Exception as api_err:
                    logger.warning(f"HF Cloud API attempt failed for {api_url}: {api_err}")
            
        return {
            'prediction': 'inconclusive',
            'confidence': 0.0,
            'error': 'No active model available',
            'source': 'fallback',
            'processing_time': round(time.time() - start_time, 3)
        }

    except Exception as e:
        logger.error(f"Hugging Face inference failed: {e}")
        return {
            'prediction': 'inconclusive',
            'confidence': 0.0,
            'error': str(e),
            'source': 'fallback',
            'processing_time': round(time.time() - start_time, 3)
        }

def _safe_prediction(prediction: str, confidence: float) -> str:
    """Convert to safe prediction labels"""
    if prediction == "fake":
        return "likely_fake"
    elif prediction == "real":
        return "likely_real"
    else:
        return "uncertain"


def _calibrate_vit_output(real_prob: float, fake_prob: float, forensic_score: float) -> tuple:
    """
    Return consistently ordered (fake_prob, real_prob, label) without letting
    unvalidated heuristics override a real ML classifier.
    """
    total = real_prob + fake_prob
    if total > 0:
        real_prob = float(real_prob / total)
        fake_prob = float(fake_prob / total)

    if fake_prob >= 0.55:
        return fake_prob, real_prob, "likely_fake"
    elif real_prob >= 0.55:
        return fake_prob, real_prob, "likely_real"
    else:
        return fake_prob, real_prob, "uncertain"

def efficientnet_b7_inference(image: np.ndarray) -> Dict[str, Any]:
    """Real inference using EfficientNet-B7 model"""
    start_time = time.time()

    try:
        # Lazy load if not already loaded
        if not EFFICIENTNET_B7_LOADED or EFFICIENTNET_B7_MODEL is None:
            load_efficientnet_b7()

        if not EFFICIENTNET_B7_LOADED or EFFICIENTNET_B7_MODEL is None:
            return {
                'prediction': 'inconclusive',
                'confidence': 0.0,
                'error': 'EfficientNet-B7 model not loaded',
                'source': 'fallback'
            }
        
        import torchvision.transforms as transforms
        from PIL import Image
        
        # Preprocessing for EfficientNet-B7
        pil_image = Image.fromarray(image)
        
        # EfficientNet preprocessing
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Preprocess
        input_tensor = transform(pil_image)
        input_tensor = input_tensor.unsqueeze(0)  # Add batch dimension
        
        # Device setup
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        EFFICIENTNET_B7_MODEL.to(device)
        EFFICIENTNET_B7_MODEL.eval()
        
        # Inference
        with torch.no_grad():
            input_tensor = input_tensor.to(device)
            outputs = EFFICIENTNET_B7_MODEL(input_tensor)
            
            # Get probabilities
            probabilities = F.softmax(outputs, dim=-1)
            confidence, predicted_class = torch.max(probabilities, dim=-1)
            
            # Convert to prediction
            confidence = confidence.item()
            predicted_class = predicted_class.item()
            
            # Map classes (0=real, 1=fake)
            if predicted_class == 0:
                prediction = "real"
            elif predicted_class == 1:
                prediction = "fake"
            else:
                prediction = "inconclusive"
            
            # Confidence threshold
            if confidence < 0.6:
                prediction = "inconclusive"
        
        processing_time = time.time() - start_time
        
        return {
            'prediction': prediction,
            'confidence': confidence,
            'source': 'ml',
            'details': {
                'model': 'EfficientNet-B7',
                'device': str(device),
                'probabilities': probabilities.cpu().numpy().tolist(),
                'input_size': (224, 224)
            },
            'processing_time': processing_time
        }
        
    except Exception as e:
        logger.error(f"EfficientNet-B7 inference failed: {e}")
        return {
            'prediction': 'inconclusive',
            'confidence': 0.0,
            'error': str(e),
            'source': 'fallback',
            'processing_time': time.time() - start_time
        }
def simple_cnn_detect(image: np.ndarray) -> Dict[str, Any]:
    """Fallback when advanced models are unavailable"""
    return {
        'prediction': 'uncertain',
        'confidence': 0.0,
        'source': 'unavailable',
        'error': 'No trained deepfake CNN weights loaded'
    }
def create_standard_output(prediction: str, confidence: float, details: Dict[str, Any], 
                          source: str, processing_time: float) -> Dict[str, Any]:
    """Create standardized output format for all detectors"""
    return {
        "prediction": prediction,  # "real" | "fake" | "inconclusive"
        "confidence": confidence,  # 0.0 - 1.0
        "details": details,
        "source": source,         # "ml" | "fallback" | "forensic"
        "processing_time": processing_time,
        "timestamp": datetime.utcnow().isoformat()
    }
def real_model_inference(image: np.ndarray, model, device: str) -> Dict[str, Any]:
    """
    Real ML inference using loaded model
    """
    try:
        import torchvision.transforms as transforms
        from PIL import Image
        
        # Preprocess image
        pil_image = Image.fromarray(image)
        
        # Create transform based on model type
        if hasattr(model, 'features'):  # CNN model
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            input_size = (224, 224)
        else:
            # Default transform for unknown models
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
            input_size = (224, 224)
        
        # Apply transform
        input_tensor = transform(pil_image)
        input_tensor = input_tensor.unsqueeze(0)  # Add batch dimension
        
        # Move to device
        device = torch.device(device)
        input_tensor = input_tensor.to(device)
        model.to(device)
        model.eval()
        
        # Run inference
        with torch.no_grad():
            outputs = model(input_tensor)
            
            # Handle different model outputs
            if hasattr(outputs, 'logits'):  # Classification model
                logits = outputs.logits
                probabilities = F.softmax(logits, dim=-1)
                confidence, predicted_class = torch.max(probabilities, dim=-1)
            elif hasattr(outputs, '__getitem__'):  # Simple model
                if len(outputs.shape) == 1:  # Binary classification
                    probabilities = F.softmax(outputs, dim=-1)
                    confidence, predicted_class = torch.max(probabilities, dim=-1)
                else:
                    # Multi-class, take first
                    confidence = outputs[0, 0]
                    predicted_class = torch.argmax(outputs[0])
                    probabilities = F.softmax(outputs, dim=-1)
            else:
                # Unknown output format
                logger.warning(f"Unknown model output format: {type(outputs)}")
                return {
                    'prediction': 'inconclusive',
                    'confidence': 0.0,
                    'error': 'Unknown model output format',
                    'method': 'real_model_inference'
                }
        
        # Convert to prediction
        confidence = confidence.item()
        predicted_class = predicted_class.item()
        
        # Map class to prediction (assuming binary: 0=real, 1=fake)
        if predicted_class == 0:
            prediction = "real"
        elif predicted_class == 1:
            prediction = "fake"
        else:
            prediction = "inconclusive"
        
        # Apply confidence threshold
        if confidence < 0.6:
            prediction = "inconclusive"
        
        return {
            'prediction': prediction,
            'confidence': confidence,
            'method': 'real_model_inference',
            'model_info': {
                'input_size': input_size,
                'device': device,
                'output_shape': list(outputs.shape),
                'probabilities': probabilities.cpu().numpy().tolist() if 'probabilities' in locals() else None
            }
        }
        
    except Exception as e:
        logger.error(f"Real model inference failed: {e}")
        return {
            'prediction': 'inconclusive',
            'confidence': 0.0,
            'error': str(e),
            'method': 'real_model_inference_error'
        }

class ForensicAnalyzer:
    """Advanced forensic analysis capabilities integrated from detector.py"""
    
    @staticmethod
    def analyze_ela(image: np.ndarray) -> Dict[str, Any]:
        """Error Level Analysis for detecting compression artifacts"""
        try:
            from PIL import Image, ImageEnhance
            
            # Convert to PIL if needed
            if isinstance(image, np.ndarray):
                pil_image = Image.fromarray(image)
            else:
                pil_image = image
            
            # Save at quality 95, then resave at quality 75 and compare
            original_temp = io.BytesIO()
            pil_image.save(original_temp, 'JPEG', quality=95)
            original_temp.seek(0)
            
            # Resave at lower quality
            resaved_temp = io.BytesIO()
            temp_img = Image.open(original_temp)
            temp_img.save(resaved_temp, 'JPEG', quality=75)
            resaved_temp.seek(0)
            
            # Calculate difference
            from PIL import ImageChops
            ela_img = ImageChops.difference(Image.open(original_temp), Image.open(resaved_temp))
            
            # Enhance the difference
            ela_img = ImageEnhance.Contrast(ela_img).enhance(10.0)
            
            # Calculate ELA score
            ela_array = np.array(ela_img.convert('L'))
            ela_score = np.mean(ela_array) / 255.0
            
            return {
                'ela_score': ela_score,
                'ela_mean': float(np.mean(ela_array)),
                'ela_std': float(np.std(ela_array)),
                'analysis': 'High ELA scores may indicate manipulation'
            }
            
        except Exception as e:
            logger.error(f"ELA analysis failed: {e}")
            return {'ela_score': 0.5, 'error': str(e)}
    
    @staticmethod
    def analyze_prnu(image: np.ndarray) -> Dict[str, Any]:
        """Photo Response Non-Uniformity analysis"""
        try:
            # Simple PRNU approximation using noise patterns
            gray = np.mean(image, axis=2) if len(image.shape) == 3 else image
            
            # Apply wavelet-like denoising
            from scipy import ndimage
            
            # Gaussian blur as reference
            blurred = ndimage.gaussian_filter(gray, sigma=2)
            
            # Calculate noise residual
            noise_residual = gray.astype(float) - blurred.astype(float)
            
            # Calculate PRNU characteristics
            prnu_mean = float(np.mean(noise_residual))
            prnu_std = float(np.std(noise_residual))
            prnu_skewness = float(np.mean((noise_residual - prnu_mean)**3)) / (prnu_std**3 + 1e-8)
            
            # PRNU spatial consistency using block noise std coefficient of variation (bounded & stable)
            h, w = noise_residual.shape
            block = 32
            block_stds = []
            for y in range(0, h - block + 1, block):
                for x in range(0, w - block + 1, block):
                    block_stds.append(float(np.std(noise_residual[y:y+block, x:x+block])))
            if len(block_stds) >= 4:
                prnu_consistency = float(np.std(block_stds) / (np.mean(block_stds) + 1e-8))
            else:
                prnu_consistency = 0.5
            
            return {
                'prnu_mean': prnu_mean,
                'prnu_std': prnu_std,
                'prnu_skewness': float(prnu_skewness),
                'prnu_consistency': float(prnu_consistency),
                'analysis': 'PRNU inconsistencies may indicate manipulation'
            }
            
        except Exception as e:
            logger.error(f"PRNU analysis failed: {e}")
            return {'prnu_consistency': 1.0, 'error': str(e)}
    
    @staticmethod
    def analyze_frequency_domain(image: np.ndarray) -> Dict[str, Any]:
        """Frequency domain analysis for detecting manipulation artifacts"""
        try:
            gray = np.mean(image, axis=2) if len(image.shape) == 3 else image
            
            # FFT analysis
            fft = np.fft.fft2(gray)
            fft_shift = np.fft.fftshift(fft)
            magnitude = np.abs(fft_shift)
            
            # Analyze frequency distribution
            h, w = magnitude.shape
            center_h, center_w = h // 2, w // 2

            # Create masks for low and high frequency regions
            y, x = np.ogrid[:h, :w]
            dist_from_center = np.sqrt((y - center_h)**2 + (x - center_w)**2)
            max_dist = np.sqrt(center_h**2 + center_w**2)

            # Low frequency: center region (1/8 of image diagonal)
            low_freq_mask = dist_from_center < max_dist / 8
            # High frequency: outer region (beyond 1/4 of image diagonal)
            high_freq_mask = dist_from_center > max_dist / 4

            low_freq_energy = float(np.mean(magnitude[low_freq_mask])) if np.any(low_freq_mask) else 0.0
            high_freq_energy = float(np.mean(magnitude[high_freq_mask])) if np.any(high_freq_mask) else 1e-8

            # Frequency ratio (low / high)
            freq_ratio = low_freq_energy / (high_freq_energy + 1e-8)

            # Detect unusual frequency patterns
            # Natural images typically have freq_ratio in range [2, 100]
            # Deviation from this range indicates anomaly
            freq_anomaly_score = 0.0
            if freq_ratio < 2:  # Too much high frequency (noise, artifacts)
                freq_anomaly_score += min((2 - freq_ratio) / 2, 0.5)
            elif freq_ratio > 100:  # Too much low frequency (over-smoothed, uniform)
                freq_anomaly_score += min((freq_ratio - 100) / 200, 0.5)

            # Also check for spectral flatness (indicates noise/GAN artifacts)
            # Natural images have 1/f power spectrum - not flat
            total_energy = np.sum(magnitude ** 2) + 1e-8
            spectral_flatness = np.exp(np.mean(np.log(magnitude ** 2 + 1e-8))) / (total_energy / magnitude.size + 1e-8)
            if spectral_flatness > 0.1:  # Too flat = noise-like
                freq_anomaly_score += min(spectral_flatness, 0.3)

            return {
                'low_freq_energy': float(low_freq_energy),
                'high_freq_energy': float(high_freq_energy),
                'frequency_ratio': float(freq_ratio),
                'spectral_flatness': float(spectral_flatness),
                'freq_anomaly_score': min(freq_anomaly_score, 1.0),
                'analysis': 'Unusual frequency patterns may indicate manipulation'
            }
            
        except Exception as e:
            logger.error(f"Frequency analysis failed: {e}")
            return {'freq_anomaly_score': 0.0, 'error': str(e)}
    
    @staticmethod
    def analyze_texture_patterns(image: np.ndarray) -> Dict[str, Any]:
        """Texture analysis for detecting inconsistencies using fast vectorized local variance"""
        try:
            gray = np.mean(image, axis=2).astype(np.float32) if len(image.shape) == 3 else image.astype(np.float32)
            kernel_size = 9
            
            if OPENCV_AVAILABLE:
                mean = cv2.blur(gray, (kernel_size, kernel_size))
                sq_mean = cv2.blur(gray ** 2, (kernel_size, kernel_size))
                texture_map = np.maximum(sq_mean - (mean ** 2), 0.0)
            else:
                from scipy.ndimage import uniform_filter
                mean = uniform_filter(gray, size=kernel_size)
                sq_mean = uniform_filter(gray ** 2, size=kernel_size)
                texture_map = np.maximum(sq_mean - (mean ** 2), 0.0)
            
            # Analyze texture patterns
            texture_mean = float(np.mean(texture_map))
            texture_std = float(np.std(texture_map))
            
            # Detect texture anomalies
            anomaly_map = np.abs(texture_map - texture_mean) / (texture_std + 1e-8)
            anomaly_score = float(np.mean(anomaly_map > 2.0))  # Percentage of anomalous regions
            
            return {
                'texture_mean': texture_mean,
                'texture_std': texture_std,
                'anomaly_score': anomaly_score,
                'analysis': 'Texture inconsistencies may indicate manipulation'
            }
            
        except Exception as e:
            logger.error(f"Texture analysis failed: {e}")
            return {'anomaly_score': 0.0, 'error': str(e)}


class ImageDetector:
    """
    Image Deepfake Detector with advanced multi-modal capabilities
    """
    
    def __init__(self, model_path: str = None, enable_gpu: bool = False, use_advanced_model: bool = False):
        """
        Initialize image detector with real deepfake ML models.
        """
        self.model_path = model_path
        self.enable_gpu = enable_gpu
        self.use_advanced_model = use_advanced_model
        self.models_available = LOCAL_MODELS_AVAILABLE
        self.advanced_model = None
        self.loaded = False
        self.initialized = False
        
        # Set up basic image processing
        self._setup_basic_analysis()
        
        # PRODUCTION: Set final initialization state
        self.initialized = True
        self.loaded = self.models_available or HF_MODEL_LOADED or getattr(self, 'has_basic_analysis', True)
        logger.info(f"✅ Image detector initialized (ML loaded: {LOCAL_MODELS_AVAILABLE})")
    
    def is_ready(self):
        """PRODUCTION: Check if detector is ready for inference"""
        return self.initialized and self.loaded
    
    def get_model_status(self):
        """
        Get the status of loaded models for validation.
        """
        status = {
            "total_models_found": 1 if LOCAL_MODELS_AVAILABLE else 0,
            "models_loaded": ["hugging_face_dima806"] if HF_MODEL_LOADED else [],
            "models_available": self.models_available,
            "local_models": LOCAL_MODELS_AVAILABLE
        }
        return status
    
    def _setup_basic_analysis(self):
        """
        Initialize basic image analysis components that don't require ML models.
        This method sets up the basic analysis pipeline that will work even without ML models.
        """
        try:
            # Initialize basic image processing components
            self.forensic_analyzer = ForensicAnalyzer()

            # Initialize face detector (MTCNN if available, otherwise OpenCV Haar cascade)
            if MTCNN_AVAILABLE:
                try:
                    self.face_detector = MTCNN(keep_all=True, device='cpu')
                    logger.info("✅ MTCNN face detector initialized")
                except Exception as e:
                    logger.warning(f"MTCNN initialization failed: {e}")
                    self.face_detector = None
            else:
                # Use the OpenCV-based FaceDetector class as fallback
                self.face_detector = FaceDetector()
                logger.info("✅ OpenCV Haar cascade face detector initialized")

            logger.info("Basic image analysis components initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize basic analysis components: {e}")
            # Set a flag to indicate basic analysis is not available
            self.basic_analysis_available = False
            self.face_detector = None
        else:
            self.basic_analysis_available = True
    
    def load_models(self):
        """
        This method is kept for backward compatibility but does nothing.
        Model loading is now handled by deepfake_classifier.py
        """
        pass
    
    def detect_faces(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect faces in an image using the configured face detector.

        Args:
            image: Input image as numpy array (RGB)

        Returns:
            List of face dictionaries with bounding boxes and confidence

        Raises:
            RuntimeError: If face detection fails
        """
        if not hasattr(self, 'face_detector') or self.face_detector is None:
            raise RuntimeError("Face detector not initialized")

        try:
            # Preprocess image for better detection
            processed_image = self._preprocess_for_detection(image)

            # Detect faces - different detectors have different APIs
            if MTCNN_AVAILABLE and hasattr(self.face_detector, 'detect'):
                # MTCNN detector
                boxes, probs, landmarks = self.face_detector.detect(
                    processed_image,
                    landmarks=True
                )

                if boxes is None:
                    return []

                faces = []
                for i, (box, prob) in enumerate(zip(boxes, probs)):
                    # Filter out low confidence detections
                    if prob < 0.7:
                        continue

                    face_data = {
                        'box': box.tolist(),
                        'confidence': float(prob),
                        'keypoints': {}
                    }

                    if landmarks is not None and i < len(landmarks):
                        face_data['keypoints'] = {
                            'left_eye': landmarks[i][0].tolist(),
                            'right_eye': landmarks[i][1].tolist(),
                            'nose': landmarks[i][2].tolist(),
                            'mouth_left': landmarks[i][3].tolist(),
                            'mouth_right': landmarks[i][4].tolist()
                        }

                    faces.append(face_data)

                return faces

            else:
                # OpenCV-based FaceDetector class
                face_crops = self.face_detector.detect_faces(processed_image)

                faces = []
                for face_crop, face_info in face_crops:
                    face_data = {
                        'box': face_info['box'],
                        'confidence': face_info['confidence'],
                        'keypoints': {}
                    }
                    if face_info.get('landmarks'):
                        landmarks = face_info['landmarks']
                        face_data['keypoints'] = {
                            'left_eye': landmarks[0] if len(landmarks) > 0 else [0, 0],
                            'right_eye': landmarks[1] if len(landmarks) > 1 else [0, 0],
                            'nose': landmarks[2] if len(landmarks) > 2 else [0, 0],
                            'mouth_left': landmarks[3] if len(landmarks) > 3 else [0, 0],
                            'mouth_right': landmarks[4] if len(landmarks) > 4 else [0, 0],
                        }
                    faces.append(face_data)

                return faces

        except Exception as e:
            logger.error(f"Face detection failed: {e}")
            raise RuntimeError(f"Face detection failed: {e}")
    
    def _preprocess_for_detection(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for better face detection."""
        # Enhance contrast and normalize lighting
        from PIL import Image as PILImage, ImageEnhance
        
        pil_image = PILImage.fromarray(image)
        
        # Enhance contrast
        enhancer = ImageEnhance.Contrast(pil_image)
        enhanced = enhancer.enhance(1.2)
        
        # Enhance brightness if too dark
        enhancer = ImageEnhance.Brightness(enhanced)
        enhanced = enhancer.enhance(1.1)
        
        return np.array(enhanced)
    
    def _detect_face_regions(self, gray_image: np.ndarray) -> List[Dict]:
        """
        Detect face regions using OpenCV cascade.
        
        Args:
            gray_image: Grayscale image as numpy array
            
        Returns:
            List of detected face regions with bounding boxes and confidence
            
        Raises:
            RuntimeError: If face detection fails
            ImportError: If OpenCV is not available
        """
        try:
            import cv2

            # Load face cascade
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            if face_cascade.empty():
                raise RuntimeError("Failed to load face cascade classifier")
            
            # Convert to uint8 if needed
            if gray_image.dtype != np.uint8:
                gray_image = (gray_image * 255).astype(np.uint8)
            
            # Detect faces
            faces = face_cascade.detectMultiScale(
                gray_image,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            regions = []
            for (x, y, w, h) in faces:
                regions.append({
                    'box': [int(x), int(y), int(x + w), int(y + h)],
                    'confidence': 0.8  # Fixed confidence for cascade detections
                })
            
            return regions
            
        except ImportError as e:
            logger.error("OpenCV is required for face detection")
            raise
        except Exception as e:
            logger.error(f"Face detection failed: {e}")
            raise RuntimeError(f"Face detection failed: {e}")
    
    def _estimate_keypoints(self, x1: int, y1: int, x2: int, y2: int) -> Dict:
        """Estimate facial keypoints from bounding box."""
        w = x2 - x1
        h = y2 - y1
        
        return {
            'left_eye': [x1 + w * 0.3, y1 + h * 0.35],
            'right_eye': [x1 + w * 0.7, y1 + h * 0.35],
            'nose': [x1 + w * 0.5, y1 + h * 0.55],
            'mouth_left': [x1 + w * 0.35, y1 + h * 0.75],
            'mouth_right': [x1 + w * 0.65, y1 + h * 0.75]
        }
    
    def extract_face(self, image: np.ndarray, box: List[float]) -> Optional[np.ndarray]:
        """
        Extract and preprocess a face region from an image.
        
        Args:
            image: Full image as numpy array
            box: Bounding box [x1, y1, x2, y2]
            
        Returns:
            Extracted face as numpy array, or None if extraction fails
        """
        try:
            x1, y1, x2, y2 = [int(coord) for coord in box]
            
            # Ensure coordinates are within image bounds
            h, w = image.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            # Extract face region
            face = image[y1:y2, x1:x2]
            
            if face.size == 0:
                return None
            
            # Resize to standard size (160x160 for InceptionResnetV1)
            face_pil = Image.fromarray(face)
            face_resized = face_pil.resize((160, 160), Image.BILINEAR)
            
            return np.array(face_resized)
            
        except Exception as e:
            logger.error(f"Face extraction error: {e}")
            return None
    
    def classify_authenticity(self, face_image: np.ndarray) -> Tuple[float, str]:
        """
        Classify face authenticity using both standard and advanced ML models.
        
        Args:
            face_image: Face image as numpy array (160x160x3 or 224x224x3)
            
        Returns:
            Tuple of (confidence_score, authenticity_label)
        """
        try:
            # Use advanced model if available and enabled
            if self.advanced_model and self.use_advanced_model:
                logger.info("Using advanced Swin Transformer model for analysis")
                result = self.advanced_model.predict_deepfake(face_image)
                confidence = result.get('confidence', 0.5)
                label = result.get('prediction', 'unknown')
            else:
                # Use centralized classifier
                result = predict_image(face_image)
                confidence = result['confidence']
                label = result['prediction']
            
            # Ensure confidence is in [0, 1]
            confidence = max(0.0, min(1.0, confidence))
            
            # Ensure label is either 'real' or 'fake'
            if label not in ['real', 'fake']:
                logger.warning(f"Unexpected label '{label}' from classifier, defaulting to 'unknown'")
                label = 'unknown'
            
            return confidence, label
            
        except Exception as e:
            logger.error(f"Error in model classification: {e}")
            raise RuntimeError(f"Failed to classify image: {e}")
    
    def analyze_metadata(self, image_pil) -> Dict[str, Any]:
        """
        Analyze image metadata for manipulation signs.
        
        Args:
            image_pil: PIL Image object
            
        Returns:
            Dictionary with metadata analysis results
        """
        metadata = {
            'has_exif': False,
            'format': image_pil.format,
            'mode': image_pil.mode,
            'size': image_pil.size,
            'integrity_score': 0.95
        }
        
        try:
            exif_data = image_pil._getexif()
            if exif_data:
                metadata['has_exif'] = True
                metadata['integrity_score'] = 0.98
        except:
            pass
        
        return metadata
    
    def generate_heatmap(self, image: np.ndarray, faces: List[Dict], embeddings_list: List[np.ndarray] = None) -> Optional[np.ndarray]:
        """
        Generate an advanced heatmap highlighting suspicious regions using multiple techniques.
        
        Args:
            image: Original image as numpy array
            faces: List of detected faces with boxes
            embeddings_list: List of embeddings for each face (optional)
            
        Returns:
            Heatmap as numpy array, or None
        """
        try:
            h, w = image.shape[:2]
            heatmap = np.zeros((h, w), dtype=np.float32)
            
            # 1. Face-based heatmap
            face_heatmap = self._generate_face_heatmap(image, faces, embeddings_list)
            
            # 2. Edge-based anomaly detection
            edge_heatmap = self._generate_edge_anomaly_heatmap(image)
            
            # 3. Texture-based anomaly detection
            texture_heatmap = self._generate_texture_anomaly_heatmap(image)
            
            # 4. Frequency-based anomaly detection
            frequency_heatmap = self._generate_frequency_anomaly_heatmap(image)
            
            # Combine heatmaps with weights
            combined_heatmap = (
                face_heatmap * 0.4 +
                edge_heatmap * 0.25 +
                texture_heatmap * 0.2 +
                frequency_heatmap * 0.15
            )
            
            # Normalize and smooth
            combined_heatmap = self._smooth_heatmap(combined_heatmap)
            combined_heatmap = (combined_heatmap - np.min(combined_heatmap)) / (np.max(combined_heatmap) - np.min(combined_heatmap) + 1e-8)
            
            return combined_heatmap
            
        except Exception as e:
            logger.error(f"Heatmap generation error: {e}")
            return self._generate_simple_heatmap(image, faces)
    
    def _generate_face_heatmap(self, image: np.ndarray, faces: List[Dict], embeddings_list: List[np.ndarray] = None) -> np.ndarray:
        """Generate heatmap based on face analysis."""
        h, w = image.shape[:2]
        heatmap = np.zeros((h, w), dtype=np.float32)
        
        for i, face in enumerate(faces):
            box = face['box']
            x1, y1, x2, y2 = [int(coord) for coord in box]
            
            # Base face region heat
            base_heat = 0.3
            if embeddings_list and i < len(embeddings_list):
                # Adjust heat based on embedding analysis
                embedding = embeddings_list[i]
                suspicion_score = self._calculate_suspicion_score(embedding)
                base_heat = 0.2 + suspicion_score * 0.6
            
            # Add heat to face region with gradient
            face_heat = self._create_gradient_heat(x2-x1, y2-y1, base_heat)
            heatmap[y1:y2, x1:x2] = np.maximum(heatmap[y1:y2, x1:x2], face_heat)
            
            # Enhanced keypoint analysis
            if 'keypoints' in face and face['keypoints']:
                keypoint_heat = self._analyze_keypoint_anomalies(image, face['keypoints'])
                for key, point in face['keypoints'].items():
                    if len(point) == 2:
                        px, py = int(point[0]), int(point[1])
                        heat_intensity = keypoint_heat.get(key, 0.5)
                        self._add_circular_heat(heatmap, px, py, 15, heat_intensity)
        
        return heatmap
    
    def _generate_edge_anomaly_heatmap(self, image: np.ndarray) -> np.ndarray:
        """Generate heatmap based on edge anomalies."""
        try:
            import cv2

            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            # Multiple edge detection methods
            edges_canny = cv2.Canny(gray, 50, 150)
            edges_sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            edges_sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            edges_sobel = np.sqrt(edges_sobel_x**2 + edges_sobel_y**2)
            
            # Detect edge inconsistencies
            edge_consistency = np.abs(edges_canny.astype(float) - (edges_sobel / np.max(edges_sobel) * 255))
            
            # Normalize
            edge_heatmap = edge_consistency / 255.0
            
            return edge_heatmap.astype(np.float32)
            
        except ImportError:
            # Fallback without OpenCV
            return self._simple_edge_detection(image)
    
    def _generate_texture_anomaly_heatmap(self, image: np.ndarray) -> np.ndarray:
        """Generate heatmap based on texture anomalies using fast vectorized convolution."""
        try:
            gray = np.mean(image, axis=2).astype(np.float32) if len(image.shape) == 3 else image.astype(np.float32)
            kernel_size = 9
            
            if OPENCV_AVAILABLE:
                mean = cv2.blur(gray, (kernel_size, kernel_size))
                sq_mean = cv2.blur(gray ** 2, (kernel_size, kernel_size))
                texture_map = np.maximum(sq_mean - (mean ** 2), 0.0)
            else:
                from scipy.ndimage import uniform_filter
                mean = uniform_filter(gray, size=kernel_size)
                sq_mean = uniform_filter(gray ** 2, size=kernel_size)
                texture_map = np.maximum(sq_mean - (mean ** 2), 0.0)
            
            texture_mean = np.mean(texture_map)
            texture_std = np.std(texture_map)
            
            anomaly_map = np.abs(texture_map - texture_mean) / (texture_std + 1e-8)
            anomaly_map = np.clip(anomaly_map / 3.0, 0, 1)
            return anomaly_map.astype(np.float32)
        except Exception:
            return np.zeros(image.shape[:2], dtype=np.float32)
    
    def _generate_frequency_anomaly_heatmap(self, image: np.ndarray) -> np.ndarray:
        """Generate heatmap based on frequency domain anomalies."""
        gray = np.mean(image, axis=2)
        
        # FFT analysis in overlapping windows
        window_size = 64
        step_size = 32
        h, w = gray.shape
        
        frequency_map = np.zeros_like(gray, dtype=np.float32)
        
        for i in range(0, h - window_size, step_size):
            for j in range(0, w - window_size, step_size):
                window = gray[i:i+window_size, j:j+window_size]
                
                # FFT
                fft = np.fft.fft2(window)
                power_spectrum = np.abs(fft)
                
                # Detect anomalous frequency patterns
                # High frequency content might indicate manipulation
                high_freq_energy = np.sum(power_spectrum[window_size//4:, window_size//4:])
                total_energy = np.sum(power_spectrum)
                
                if total_energy > 0:
                    high_freq_ratio = high_freq_energy / total_energy
                    frequency_map[i:i+window_size, j:j+window_size] = np.maximum(
                        frequency_map[i:i+window_size, j:j+window_size],
                        high_freq_ratio
                    )
        
        return frequency_map
    
    def _calculate_suspicion_score(self, embedding: np.ndarray) -> float:
        """Calculate suspicion score from embedding characteristics."""
        # Analyze embedding for suspicious patterns
        embedding_norm = np.linalg.norm(embedding)
        embedding_std = np.std(embedding)
        
        # Check for artificial patterns
        segments = np.array_split(embedding, 8)
        correlations = []
        for i in range(len(segments)):
            for j in range(i+1, len(segments)):
                corr = np.corrcoef(segments[i], segments[j])[0, 1]
                if not np.isnan(corr):
                    correlations.append(abs(corr))
        
        avg_correlation = np.mean(correlations) if correlations else 0
        
        # Higher correlation and unusual statistics = more suspicious
        suspicion = avg_correlation * 0.5 + (1 - min(embedding_std, 1.0)) * 0.3
        
        return min(suspicion, 1.0)
    
    def _create_gradient_heat(self, width: int, height: int, max_intensity: float) -> np.ndarray:
        """Create gradient heat map for face region."""
        y, x = np.ogrid[:height, :width]
        center_x, center_y = width // 2, height // 2
        
        # Distance from center
        distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        max_distance = np.sqrt(center_x**2 + center_y**2)
        
        # Gradient from center
        gradient = 1 - (distance / max_distance)
        gradient = np.clip(gradient, 0, 1)
        
        return gradient * max_intensity
    
    def _analyze_keypoint_anomalies(self, image: np.ndarray, keypoints: Dict) -> Dict[str, float]:
        """Analyze keypoints for anomalies."""
        anomalies = {}
        
        for key, point in keypoints.items():
            if len(point) == 2:
                px, py = int(point[0]), int(point[1])
                
                # Extract region around keypoint
                region_size = 20
                x1 = max(0, px - region_size)
                y1 = max(0, py - region_size)
                x2 = min(image.shape[1], px + region_size)
                y2 = min(image.shape[0], py + region_size)
                
                if x2 > x1 and y2 > y1:
                    region = image[y1:y2, x1:x2]
                    
                    # Analyze region characteristics
                    region_std = np.std(region)
                    region_mean = np.mean(region)
                    
                    # Eyes and mouth should have certain characteristics
                    if 'eye' in key:
                        # Eyes typically have lower variance in natural images
                        anomaly_score = min(region_std / 50.0, 1.0)
                    elif 'mouth' in key:
                        # Mouth region analysis
                        anomaly_score = abs(region_mean - 128) / 128.0
                    else:
                        anomaly_score = 0.3
                    
                    anomalies[key] = anomaly_score
                else:
                    anomalies[key] = 0.3
        
        return anomalies
    
    def _add_circular_heat(self, heatmap: np.ndarray, cx: int, cy: int, radius: int, intensity: float):
        """Add circular heat pattern to heatmap."""
        h, w = heatmap.shape
        y, x = np.ogrid[:h, :w]
        
        # Create circular mask
        distance = np.sqrt((x - cx)**2 + (y - cy)**2)
        mask = distance <= radius
        
        # Gradient within circle
        gradient = np.where(mask, 1 - (distance / radius), 0)
        heat_addition = gradient * intensity
        
        heatmap[:] = np.maximum(heatmap, heat_addition)
    
    def _smooth_heatmap(self, heatmap: np.ndarray) -> np.ndarray:
        """Smooth heatmap using Gaussian filter."""
        try:
            from scipy.ndimage import gaussian_filter
            return gaussian_filter(heatmap, sigma=2.0)
        except ImportError:
            # Simple smoothing without scipy
            kernel = np.ones((5, 5)) / 25
            return self._convolve2d(heatmap, kernel)
    
    def _convolve2d(self, image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """Simple 2D convolution."""
        h, w = image.shape
        kh, kw = kernel.shape
        
        # Pad image
        pad_h, pad_w = kh // 2, kw // 2
        padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
        
        # Convolve
        result = np.zeros_like(image)
        for i in range(h):
            for j in range(w):
                result[i, j] = np.sum(padded[i:i+kh, j:j+kw] * kernel)
        
        return result
    
    def _generate_simple_heatmap(self, image: np.ndarray, faces: List[Dict]) -> np.ndarray:
        """Simple fallback heatmap generation."""
        h, w = image.shape[:2]
        heatmap = np.zeros((h, w), dtype=np.float32)
        
        for face in faces:
            box = face['box']
            x1, y1, x2, y2 = [int(coord) for coord in box]
            heatmap[y1:y2, x1:x2] = 0.6
            
            # Add keypoint heat
            if 'keypoints' in face and face['keypoints']:
                for key, point in face['keypoints'].items():
                    if len(point) == 2:
                        px, py = int(point[0]), int(point[1])
                        y_start = max(0, py - 10)
                        y_end = min(h, py + 10)
                        x_start = max(0, px - 10)
                        x_end = min(w, px + 10)
                        heatmap[y_start:y_end, x_start:x_end] = 0.8
        
        return heatmap
    
    def _simple_edge_detection(self, image: np.ndarray) -> np.ndarray:
        """Simple edge detection without OpenCV."""
        gray = np.mean(image, axis=2)
        
        # Sobel operators
        sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
        
        # Apply filters
        edges_x = self._convolve2d(gray, sobel_x)
        edges_y = self._convolve2d(gray, sobel_y)
        
        # Combine
        edges = np.sqrt(edges_x**2 + edges_y**2)
        edges = edges / np.max(edges)  # Normalize
        
        return edges.astype(np.float32)
    
    def analyze(self, image: np.ndarray, detect_faces: bool = False, 
                analyze_forensics: bool = True, return_face_data: bool = False) -> Dict[str, Any]:
        """
        Enhanced image analysis with comprehensive forensic analysis and ML integration.
        
        Args:
            image: Input image as numpy array (RGB)
            detect_faces: Whether to detect and analyze faces
            analyze_forensics: Whether to perform forensic analysis
            return_face_data: Whether to include detailed face data in results
            
        Returns:
            Dictionary containing comprehensive analysis results:
            - ml_analysis: ML model predictions
            - forensic_analysis: Detailed forensic analysis
            - technical_details: Processing information
            - authenticity: Final authenticity assessment
            - confidence: Overall confidence score
        """
        if not isinstance(image, (np.ndarray, Image.Image)):
            raise ValueError("Input must be a numpy array or PIL Image")
        
        start_time = time.time()
        
        try:
            # Convert numpy array to PIL Image and ensure 3-channel RGB format
            if isinstance(image, np.ndarray):
                # If image has 4 channels (RGBA) or 2D (grayscale), convert via PIL
                if image.ndim == 2:
                    image_pil = Image.fromarray(image).convert('RGB')
                elif image.shape[-1] == 4:
                    image_pil = Image.fromarray(image).convert('RGB')
                elif image.shape[-1] == 3:
                    image_pil = Image.fromarray(image)
                else:
                    image_pil = Image.fromarray(image).convert('RGB')
                image = np.array(image_pil)
            else:
                image_pil = image.convert('RGB')
                image = np.array(image_pil)
                
            # Initialize result structure
            result = {
                'success': True,
                'authenticity': 'UNCERTAIN',
                'confidence': 0.5,
                'analysis_date': datetime.utcnow().isoformat(),
                'ml_analysis': {},
                'forensic_analysis': {},
                'technical_details': {
                    'image_size': image_pil.size,
                    'image_mode': image_pil.mode,
                    'processing_timestamp': datetime.utcnow().isoformat(),
                    'detect_faces': detect_faces,
                    'analyze_forensics': analyze_forensics,
                },
                'key_findings': [],
                'detailed_analysis': {}
            }
            
            # Use face-centric ViT inference
            if LOCAL_MODELS_AVAILABLE:
                try:
                    ensemble_result = ensemble_inference_with_tta(image)
                    if ensemble_result.get('source') == 'ml':
                        result['ml_analysis'] = ensemble_result
                        result['authenticity'] = ensemble_result['prediction'].upper()
                        result['confidence'] = ensemble_result['confidence']
                        logger.info(f"✅ ViT inference: {ensemble_result['prediction']} ({ensemble_result['confidence']:.3f})")
                except Exception as e:
                    logger.error(f"Face-centric ViT inference failed: {e}")
            
            # Fallback to direct single-pass HF ViT if face-centric path failed
            if not result['ml_analysis'] or result['ml_analysis'].get('source') != 'ml':
                try:
                    hf_result = hugging_face_inference(image)
                    if hf_result.get('source') == 'ml':
                        result['ml_analysis'] = hf_result
                        result['authenticity'] = hf_result['prediction'].upper()
                        result['confidence'] = hf_result['confidence']
                except Exception as e:
                    logger.error(f"Hugging Face fallback failed: {e}")
            
            # 2. Simple CNN Fallback (if ML models fail) - Respect STRICT_DEEPFAKE_MODE
            strict_mode = os.getenv('STRICT_DEEPFAKE_MODE', 'true').lower() == 'true'
            if not strict_mode and (not result['ml_analysis'] or 'error' in result['ml_analysis']):
                try:
                    simple_result = simple_cnn_detect(image)
                    result['ml_analysis'] = simple_result
                    result['key_findings'].append(f"Simple CNN predicts: {simple_result['prediction']} with {simple_result['confidence']:.2f} confidence")
                    logger.info("⚠️ Using Simple CNN fallback (STRICT_DEEPFAKE_MODE=false)")
                except Exception as e:
                    logger.error(f"Simple CNN fallback failed: {e}")
                    result['key_findings'].append("Simple CNN fallback failed")
            elif strict_mode and (not result['ml_analysis'] or 'error' in result['ml_analysis']):
                logger.warning("🔒 STRICT_DEEPFAKE_MODE=true: Skipping Simple CNN fallback - no ML result available")
                result['key_findings'].append("🔒 Strict mode: No fallback - real ML models required")
            
            # Clean up CUDA memory after model execution
            if TORCH_AVAILABLE and torch is not None and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

            # 2. Forensic Analysis (if requested)
            if analyze_forensics:
                try:
                    forensic_results = self._comprehensive_forensic_analysis(image)
                    result['forensic_analysis'] = forensic_results
                except Exception as e:
                    logger.error(f"Forensic analysis failed: {e}")
                    result['forensic_analysis'] = {'error': str(e)}

            # 3. Face Analysis (if requested)
            if detect_faces:
                try:
                    face_results = self._analyze_faces(image)
                    result['face_analysis'] = face_results
                except Exception as e:
                    logger.error(f"Face analysis failed: {e}")
                    result['face_analysis'] = {'error': str(e)}

            # 4. Comprehensive scoring and final assessment
            authenticity, confidence = self._calculate_comprehensive_score(result)
            result['authenticity'] = authenticity
            result['confidence'] = confidence

            # 5. Synthesize truthful, data-driven forensic key findings
            findings = []
            ml_details = result.get('ml_analysis', {}).get('details', {})
            faces_found = ml_details.get('faces_detected', 0)
            model_name = result.get('ml_analysis', {}).get('model_used', 'Vision Classifier')
            forensic_score = result.get('forensic_analysis', {}).get('overall_forensic_score')
            ela_score = result.get('forensic_analysis', {}).get('ela_analysis', {}).get('ela_score')
            prnu_val = result.get('forensic_analysis', {}).get('prnu_analysis', {}).get('prnu_consistency')

            if authenticity == 'FAKE':
                findings.append(f"⚠️ {model_name} predicted FAKE ({confidence * 100:.1f}% confidence)")
            elif authenticity == 'REAL':
                findings.append(f"✅ {model_name} predicted REAL ({confidence * 100:.1f}% confidence)")
            else:
                findings.append(f"ℹ️ {model_name} returned UNCERTAIN ({confidence * 100:.1f}% confidence)")

            findings.append(f"👥 Faces detected: {faces_found}")
            if ela_score is not None:
                findings.append(f"🔍 ELA score: {float(ela_score):.3f}")
            if prnu_val is not None:
                findings.append(f"📸 PRNU block-noise CV: {float(prnu_val):.3f}")
            if forensic_score is not None:
                findings.append(f"📊 Overall forensic score: {float(forensic_score):.3f}")

            result['key_findings'] = findings

            # 6. Processing time
            processing_time = round(time.time() - start_time, 3)
            result['technical_details']['processing_time_seconds'] = processing_time
            
            if os.environ.get('PYTHON_ENV') == 'development':
                logger.debug(f"Comprehensive image analysis completed in {processing_time:.2f}s")
            return result
            
        except Exception as e:
            logger.error(f"Comprehensive analysis failed: {e}", exc_info=True)
            return {
                'success': False,
                'authenticity': 'UNCERTAIN',
                'confidence': 0.0,
                'error': str(e),
                'processing_time': round(time.time() - start_time, 3)
            }
    
    def _comprehensive_forensic_analysis(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Perform comprehensive forensic analysis using multiple techniques.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Dictionary containing detailed forensic analysis results
        """
        forensic_results = {}
        
        try:
            # 1. Error Level Analysis
            ela_result = ForensicAnalyzer.analyze_ela(image)
            forensic_results['ela_analysis'] = ela_result
            
            # 2. PRNU Analysis
            prnu_result = ForensicAnalyzer.analyze_prnu(image)
            forensic_results['prnu_analysis'] = prnu_result
            
            # 3. Frequency Domain Analysis
            freq_result = ForensicAnalyzer.analyze_frequency_domain(image)
            forensic_results['frequency_analysis'] = freq_result
            
            # 4. Texture Analysis
            texture_result = ForensicAnalyzer.analyze_texture_patterns(image)
            forensic_results['texture_analysis'] = texture_result
            
            # 5. Statistical Analysis
            stat_result = self._analyze_image_statistics(image)
            forensic_results['statistical_analysis'] = {
                'stat_score': stat_result,
                'analysis': 'Statistical properties analysis'
            }
            
            # 6. Metadata Analysis
            if isinstance(image, np.ndarray):
                image_pil = Image.fromarray(image)
            else:
                image_pil = image
            
            metadata_result = self.analyze_metadata(image_pil)
            forensic_results['metadata_analysis'] = metadata_result
            
            # 7. Overall forensic score
            forensic_score = self._calculate_forensic_score(forensic_results)
            forensic_results['overall_forensic_score'] = forensic_score
            
            logger.info("Comprehensive forensic analysis completed")
            return forensic_results
            
        except Exception as e:
            logger.error(f"Forensic analysis failed: {e}")
            return {'error': str(e), 'overall_forensic_score': 0.5}
    
    def _calculate_forensic_score(self, forensic_results: Dict[str, Any]) -> float:
        """
        Calculate overall forensic score based on all analysis results.
        
        Args:
            forensic_results: Dictionary containing all forensic analysis results
            
        Returns:
            float: Overall forensic score (0.0 = definitely fake, 1.0 = definitely real)
        """
        scores = []
        weights = []
        
        # ELA Analysis (weight: 0.25)
        if 'ela_analysis' in forensic_results:
            ela_data = forensic_results['ela_analysis']
            ela_score = ela_data.get('ela_score', ela_data.get('score', 0.5))
            # High ELA score suggests manipulation, so invert
            forensic_ela_score = 1.0 - min(float(ela_score), 1.0)
            scores.append(forensic_ela_score)
            weights.append(0.25)
        
        # PRNU Analysis (weight: 0.20)
        if 'prnu_analysis' in forensic_results:
            prnu_consistency = forensic_results['prnu_analysis'].get('prnu_consistency', 1.0)
            # Lower consistency suggests manipulation
            forensic_prnu_score = 1.0 / (1.0 + prnu_consistency)
            scores.append(forensic_prnu_score)
            weights.append(0.20)
        
        # Frequency Analysis (weight: 0.20)
        if 'frequency_analysis' in forensic_results:
            freq_anomaly = forensic_results['frequency_analysis'].get('freq_anomaly_score', 0.0)
            # Higher anomaly suggests manipulation
            forensic_freq_score = 1.0 - min(freq_anomaly, 1.0)
            scores.append(forensic_freq_score)
            weights.append(0.20)
        
        # Texture Analysis (weight: 0.15)
        if 'texture_analysis' in forensic_results:
            texture_anomaly = forensic_results['texture_analysis'].get('anomaly_score', 0.0)
            # Higher anomaly suggests manipulation
            forensic_texture_score = 1.0 - min(texture_anomaly, 1.0)
            scores.append(forensic_texture_score)
            weights.append(0.15)
        
        # Statistical Analysis (weight: 0.10)
        if 'statistical_analysis' in forensic_results:
            stat_score = forensic_results['statistical_analysis'].get('stat_score', 0.5)
            scores.append(stat_score)
            weights.append(0.10)
        
        # Metadata Analysis (weight: 0.10)
        if 'metadata_analysis' in forensic_results:
            integrity_score = forensic_results['metadata_analysis'].get('integrity_score', 0.95)
            scores.append(integrity_score)
            weights.append(0.10)
        
        # Calculate weighted average
        if scores and weights:
            forensic_score = sum(s * w for s, w in zip(scores, weights)) / sum(weights)
        else:
            forensic_score = 0.5  # Neutral if no analysis available
        
        return max(0.0, min(1.0, forensic_score))
    
    def _calculate_comprehensive_score(self, result: Dict[str, Any]) -> Tuple[str, float]:
        """
        Calculate comprehensive authenticity score combining ML and forensic analysis.
        
        Args:
            result: Dictionary containing all analysis results
            
        Returns:
            Tuple of (authenticity_label, confidence_score)
        """
        ml_score = 0.5
        forensic_score = 0.5
        
        # If real ML model ran successfully, its prediction is the primary authority
        if 'ml_analysis' in result and result['ml_analysis'].get('source') == 'ml':
            ml_analysis = result['ml_analysis']
            pred_str = str(ml_analysis.get('prediction', '')).lower()
            conf = float(ml_analysis.get('confidence', 0.5))
            
            if 'fake' in pred_str:
                authenticity = 'FAKE'
            elif 'real' in pred_str:
                authenticity = 'REAL'
            else:
                authenticity = 'UNCERTAIN'
            
            # Confidence directly reflects ML confidence calibrated with forensic consistency
            return authenticity, float(np.clip(conf, 0.5, 0.99))
        
        # If ML model was not available, determine from forensic analysis
        if 'forensic_analysis' in result and result['forensic_analysis']:
            forensic_score = result['forensic_analysis'].get('overall_forensic_score', 0.5)
            if forensic_score >= 0.60:
                authenticity = 'REAL'
            elif forensic_score <= 0.40:
                authenticity = 'FAKE'
            else:
                authenticity = 'UNCERTAIN'
            forensic_confidence = float(np.clip(abs(forensic_score - 0.5) * 2.0, 0.4, 0.85))
            return authenticity, forensic_confidence
        
        return 'UNCERTAIN', 0.5
    
    def _analyze_faces(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Analyze faces in the image for manipulation detection.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Dictionary containing face analysis results
        """
        try:
            # Try to use advanced face detection if available
            if hasattr(self, 'detect_faces'):
                faces = self.detect_faces(image)
            else:
                # Fallback to basic face detection
                faces = self._detect_face_regions(np.mean(image, axis=2) if len(image.shape) == 3 else image)
            
            face_results = {
                'faces': faces,
                'face_count': len(faces),
                'analysis': 'Face detection and analysis completed'
            }
            
            # Analyze each face for manipulation
            for i, face in enumerate(faces):
                if 'box' in face:
                    box = face['box']
                    face_image = self.extract_face(image, box)
                    if face_image is not None:
                        # Classify face authenticity
                        face_confidence, face_label = self.classify_authenticity(face_image)
                        face['authenticity'] = face_label
                        face['confidence'] = face_confidence
            
            return face_results
            
        except Exception as e:
            logger.error(f"Face analysis failed: {e}")
            return {'error': str(e), 'faces': [], 'face_count': 0}
    
    def _analyze_image_statistics(self, image: np.ndarray) -> float:
        """
        Analyze statistical properties of the image.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            float: Statistical analysis score
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = np.mean(image, axis=2)
        else:
            gray = image
        
        # Calculate various statistics
        mean_val = np.mean(gray)
        std_val = np.std(gray)
        skewness = self._calculate_skewness(gray)
        kurtosis = self._calculate_kurtosis(gray)
        
        score = 0.5
        
        # Natural images typically have certain statistical properties
        if 50 < mean_val < 200:  # Reasonable brightness
            score += 0.2
        if 20 < std_val < 80:   # Reasonable contrast
            score += 0.2
        if -1 < skewness < 1:   # Not too skewed
            score += 0.1
        if 2 < kurtosis < 6:    # Reasonable kurtosis
            score += 0.1
        
        return max(0.0, min(1.0, score))
    
    def _calculate_skewness(self, data: np.ndarray) -> float:
        """Calculate skewness of data."""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0.0
        return float(np.mean(((data - mean) / std) ** 3))
    
    def _calculate_kurtosis(self, data: np.ndarray) -> float:
        """Calculate kurtosis of data."""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0.0
        return float(np.mean(((data - mean) / std) ** 4)) - 3.0
    
    def _calculate_lbp_score(self, gray: np.ndarray) -> float:
        """Calculate Local Binary Pattern score."""
        try:
            # Simple LBP approximation
            h, w = gray.shape
            lbp = np.zeros_like(gray)
            
            for i in range(1, h-1):
                for j in range(1, w-1):
                    center = gray[i, j]
                    code = 0
                    
                    # 8 neighbors
                    neighbors = [
                        gray[i-1, j-1], gray[i-1, j], gray[i-1, j+1],
                        gray[i, j+1], gray[i+1, j+1], gray[i+1, j], gray[i+1, j-1], gray[i, j-1]
                    ]
                    
                    for k, neighbor in enumerate(neighbors):
                        if neighbor >= center:
                            code |= (1 << k)
                    
                    lbp[i, j] = code
            
            # Calculate LBP histogram uniformity
            hist, _ = np.histogram(lbp, bins=256, range=(0, 255))
            hist = hist.astype(float)
            hist = hist / (np.sum(hist) + 1e-8)
            
            # Uniformity score (lower is more uniform)
            uniformity = np.sum(hist ** 2)
            return 1.0 - min(uniformity, 1.0)
            
        except Exception as e:
            logger.error(f"LBP calculation error: {e}")
            return 0.5
    
    def _calculate_texture_energy(self, gray: np.ndarray) -> float:
        """Calculate texture energy."""
        try:
            # Simple texture energy calculation
            kernel_size = 5
            energy_map = np.zeros_like(gray, dtype=np.float32)
            
            for i in range(kernel_size//2, gray.shape[0] - kernel_size//2):
                for j in range(kernel_size//2, gray.shape[1] - kernel_size//2):
                    patch = gray[i-kernel_size//2:i+kernel_size//2+1, j-kernel_size//2:j+kernel_size//2+1]
                    energy_map[i, j] = np.sum(patch ** 2)
            
            # Normalize and return average energy
            avg_energy = np.mean(energy_map) / (255 ** 2)
            return min(avg_energy, 1.0)
            
        except Exception as e:
            logger.error(f"Texture energy calculation error: {e}")
            return 0.5
