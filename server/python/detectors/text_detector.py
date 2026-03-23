"""
Text Deepfake Detector - REAL HUGGING FACE MODELS ONLY
Using RoBERTa for AI-generated text detection
"""

import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

# REAL HUGGING FACE MODELS - Upgrade existing system
try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
    logger = logging.getLogger(__name__)
    logger.info("✅ PyTorch available for real text ML detection")
except ImportError as e:
    logger.warning(f"PyTorch not available: {e}")
    TORCH_AVAILABLE = False
    torch = None

# Try to import transformers for Hugging Face models
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
    logger.info("✅ Transformers available for Hugging Face text models")
except ImportError as e:
    logger.warning(f"Transformers not available: {e}")
    TRANSFORMERS_AVAILABLE = False

# HUGGING FACE TEXT MODEL LOADING
HF_TEXT_MODEL = None
HF_TEXT_TOKENIZER = None
HF_TEXT_MODEL_LOADED = False

def load_hugging_face_text_model():
    """Load Hugging Face AI-generated text detection model"""
    try:
        if not TRANSFORMERS_AVAILABLE:
            logger.warning("Transformers not available for Hugging Face text models")
            return None, None, False
        
        model_name = "roberta-base-openai-detector"
        logger.info(f"Loading Hugging Face text model: {model_name}")
        
        # Load tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        
        # Move to device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        
        logger.info(f"✅ Hugging Face text model loaded successfully on {device}")
        logger.info(f"Model labels: {model.config.id2label}")
        
        return model, tokenizer, True
        
    except Exception as e:
        logger.error(f"Failed to load Hugging Face text model: {e}")
        return None, None, False

# Load model at module level
HF_TEXT_MODEL, HF_TEXT_TOKENIZER, HF_TEXT_MODEL_LOADED = load_hugging_face_text_model()

# Prediction reasoning function
def _get_prediction_reason(prediction: str, confidence: float, modality: str) -> str:
    """Generate human-readable reason for prediction"""
    if prediction == "inconclusive":
        return f"Medium confidence ({confidence:.2f}) - uncertain authenticity"
    elif prediction == "fake":
        if modality == "text":
            return f"High confidence ({confidence:.2f}) - AI-generated content detected"
        else:
            return f"High confidence ({confidence:.2f}) - suspicious content"
    elif prediction == "real":
        if modality == "text":
            return f"High confidence ({confidence:.2f}) - human-written content detected"
        else:
            return f"Low confidence ({confidence:.2f}) - appears authentic"
    else:
        return f"Confidence: {confidence:.2f} - unknown prediction"

# HUGGING FACE TEXT INFERENCE - Real ML
def hugging_face_text_inference(text: str) -> Dict[str, Any]:
    """Real inference using Hugging Face AI-generated text detection model"""
    start_time = time.time()
    
    try:
        if not HF_TEXT_MODEL_LOADED or HF_TEXT_MODEL is None or HF_TEXT_TOKENIZER is None:
            return {
                'prediction': 'inconclusive',
                'confidence': 0.0,
                'error': 'Hugging Face text model not loaded',
                'source': 'fallback'
            }
        
        # Tokenize input text
        inputs = HF_TEXT_TOKENIZER(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        
        # Move to device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Run inference
        with torch.no_grad():
            outputs = HF_TEXT_MODEL(**inputs)
            logits = outputs.logits
            probabilities = F.softmax(logits, dim=-1)
            confidence, predicted_class = torch.max(probabilities, dim=-1)
        
        # Convert to prediction
        confidence = confidence.item()
        predicted_class = predicted_class.item()
        
        # Map class to label using model's id2label mapping
        id2label = HF_TEXT_MODEL.config.id2label
        label = id2label.get(predicted_class, 'unknown').lower()
        
        # DEBUG: Print the actual mapping
        logger.info(f"🔍 TEXT DETECTION DEBUG:")
        logger.info(f"   Predicted class: {predicted_class}")
        logger.info(f"   Model label: {label}")
        logger.info(f"   Confidence: {confidence:.3f}")
        logger.info(f"   All labels: {id2label}")
        
        # Map to deepfake detection - CORRECTED LOGIC
        # The roberta-base-openai-detector model outputs:
        # LABEL_0 = "Fake" (AI-generated)
        # LABEL_1 = "Real" (human-written)
        if predicted_class == 0 or label == 'fake':
            prediction = "fake"  # Model detected AI content
        elif predicted_class == 1 or label == 'real':
            prediction = "real"  # Model detected human content
        else:
            prediction = "inconclusive"
        
        # Confidence threshold calibration
        if confidence >= 0.75:
            prediction = prediction  # High confidence - trust the model
        elif confidence <= 0.25:
            prediction = "inconclusive"  # Low confidence - uncertain
        else:
            # Medium confidence - be conservative
            if prediction == "fake":
                prediction = "inconclusive"  # Don't falsely accuse
            else:
                prediction = prediction
        
        processing_time = time.time() - start_time
        
        # Improved output with reasoning
        return {
            'prediction': prediction,
            'confidence': confidence,
            'source': 'ml',
            'reason': _get_prediction_reason(prediction, confidence, 'text'),
            'details': {
                'model': 'Hugging Face - roberta-base-openai-detector',
                'device': str(device),
                'probabilities': probabilities.cpu().numpy().tolist(),
                'predicted_class_id': predicted_class,
                'original_label': label,
                'model_labels': id2label,
                'text_length': len(text)
            },
            'processing_time': processing_time
        }
        
    except Exception as e:
        logger.error(f"Hugging Face text inference failed: {e}")
        return {
            'prediction': 'inconclusive',
            'confidence': 0.0,
            'error': str(e),
            'source': 'fallback',
            'processing_time': time.time() - start_time
        }

class TextDetector:
    """
    Text deepfake detector using Hugging Face models:
    1. Tokenize input text
    2. Use RoBERTa for AI-generated text detection
    3. Return standardized output
    """

    def __init__(self, config: Optional[Dict] = None):
        """Initialize text detector with real ML models only."""
        self.config = config or self._default_config()
        self.version = "2.0.0-HUGGING-FACE"
        
        logger.info("✅ Text Detector initialized with HUGGING FACE MODELS")

    def _default_config(self) -> Dict[str, Any]:
        """Default configuration for text analysis."""
        return {
            "max_length": 512,
            "confidence_threshold": 0.6,
        }

    def _fallback_analysis(self, text: str) -> Dict[str, Any]:
        """Fallback analysis using basic text features"""
        start_time = time.time()
        
        try:
            # Basic text features
            features = {
                'text_length': len(text),
                'word_count': len(text.split()),
                'sentence_count': text.count('.') + text.count('!') + text.count('?'),
                'avg_word_length': sum(len(word) for word in text.split()) / len(text.split()) if text.split() else 0,
                'uppercase_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0,
                'digit_ratio': sum(1 for c in text if c.isdigit()) / len(text) if text else 0,
                'punctuation_ratio': sum(1 for c in text if not c.isalnum() and not c.isspace()) / len(text) if text else 0,
            }
            
            # Simple heuristic (this is fallback, so low confidence)
            confidence = 0.5
            
            # Use simple indicators
            if features['avg_word_length'] > 6 and features['punctuation_ratio'] > 0.1:
                prediction = "fake"  # Unusual patterns might indicate AI generation
            else:
                prediction = "real"
            
            # Fallback confidence cap
            confidence = min(0.6, confidence)
            
            processing_time = time.time() - start_time
            
            return {
                'prediction': prediction,
                'confidence': confidence,
                'source': 'fallback',
                'details': {
                    'method': 'basic_features',
                    'features': features
                },
                'processing_time': processing_time
            }
            
        except Exception as e:
            logger.error(f"Fallback analysis failed: {e}")
            return {
                'prediction': 'inconclusive',
                'confidence': 0.0,
                'error': str(e),
                'source': 'fallback',
                'processing_time': time.time() - start_time
            }

    def detect(self, text: str) -> Dict[str, Any]:
        """
        Main text detection method
        
        Args:
            text: Input text to analyze
            
        Returns:
            Standardized detection result
        """
        start_time = time.time()
        
        try:
            if not text or not text.strip():
                return {
                    'prediction': 'inconclusive',
                    'confidence': 0.0,
                    'source': 'fallback',
                    'error': 'Empty text provided',
                    'processing_time': time.time() - start_time,
                    'timestamp': datetime.utcnow().isoformat()
                }
            
            logger.info(f"Analyzing text ({len(text)} characters)")
            
            # 1. HUGGING FACE REAL MODEL ANALYSIS (Priority 1)
            if HF_TEXT_MODEL_LOADED:
                try:
                    hf_result = hugging_face_text_inference(text)
                    if hf_result.get('source') == 'ml':
                        logger.info("✅ Using Hugging Face model for detection")
                        return hf_result
                except Exception as e:
                    logger.error(f"Hugging Face inference failed: {e}")
            
            # 2. FALLBACK ANALYSIS (Priority 2)
            logger.warning("Using fallback analysis")
            fallback_result = self._fallback_analysis(text)
            
            # Add metadata
            processing_time = time.time() - start_time
            
            final_result = {
                'prediction': fallback_result['prediction'],
                'confidence': fallback_result['confidence'],
                'source': fallback_result['source'],
                'details': fallback_result.get('details', {}),
                'processing_time': processing_time,
                'timestamp': datetime.utcnow().isoformat(),
                'text_info': {
                    'length': len(text),
                    'word_count': len(text.split()),
                    'max_length': self.config['max_length']
                }
            }
            
            logger.info(f"Text analysis completed: {final_result['prediction']} ({final_result['confidence']:.3f}) in {processing_time:.2f}s")
            
            return final_result
            
        except Exception as e:
            logger.error(f"Text detection failed: {e}")
            return {
                'prediction': 'inconclusive',
                'confidence': 0.0,
                'source': 'fallback',
                'error': str(e),
                'processing_time': time.time() - start_time,
                'timestamp': datetime.utcnow().isoformat()
            }
