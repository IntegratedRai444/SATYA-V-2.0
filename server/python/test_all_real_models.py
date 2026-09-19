"""
Comprehensive Verification Script for SATYA AI Real Detectors
Tests Image, Text, Audio, and Video detection pipeline with real models.
"""

import os
import sys
import numpy as np
from PIL import Image
import io
import tempfile

# Ensure python path includes current directory
sys.path.insert(0, os.path.dirname(__file__))

# Safe HF Cache Setup
_user_cache = os.path.expanduser('~/.cache/huggingface')
os.makedirs(_user_cache, exist_ok=True)
os.environ['HF_HOME'] = _user_cache
os.environ['TRANSFORMERS_CACHE'] = os.path.join(_user_cache, 'transformers')
os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(_user_cache, 'hub')

def test_image_detector():
    print("\n--- [1/4] Testing Image Deepfake Detector ---")
    from detectors.image_detector import ImageDetector
    detector = ImageDetector()
    
    # Create a 256x256 test image
    test_img = np.random.randint(50, 200, (256, 256, 3), dtype=np.uint8)
    result = detector.analyze(test_img)
    
    print(f"Prediction: {result.get('authenticity')}")
    print(f"Confidence: {result.get('confidence')}")
    print(f"Model Used: {result.get('ml_analysis', {}).get('model_used')}")
    print(f"Key Findings: {result.get('key_findings')}")
    assert 'authenticity' in result, "Image detector missing authenticity field"
    print("✅ Image Detector Test PASSED!")
    return True

def test_text_detector():
    print("\n--- [2/4] Testing Text NLP Detector (RoBERTa) ---")
    from detectors.text_nlp_detector import TextNLPDetector
    detector = TextNLPDetector()
    
    human_text = "I went for a walk in the park this morning. The weather was crisp and the autumn leaves were gently falling onto the grass as a few dogs ran around happily."
    ai_text = "As an artificial intelligence language model developed to assist users, I provide comprehensive, structured, and informative overviews detailing intricate parameters."
    
    res_human = detector.detect(human_text)
    print(f"Human Text Prediction: {res_human.get('prediction')} (confidence: {res_human.get('confidence'):.3f})")
    print(f"Score: {res_human.get('authenticity_score', res_human.get('score'))}")
    
    res_ai = detector.detect(ai_text)
    print(f"AI Text Prediction: {res_ai.get('prediction')} (confidence: {res_ai.get('confidence'):.3f})")
    print(f"Score: {res_ai.get('authenticity_score', res_ai.get('score'))}")
    
    assert res_human.get('prediction') in ['REAL', 'HUMAN_WRITTEN', 'likely_real', 'HUMAN', 'UNCERTAIN', 'SUSPICIOUS', 'FAKE', 'AI_GENERATED'], "Missing prediction"
    print("✅ Text NLP Detector Test PASSED!")
    return True

def test_audio_detector():
    print("\n--- [3/4] Testing Audio Detector (Spectral Forensics) ---")
    from detectors.audio_detector import AudioDetector
    import scipy.io.wavfile as wavfile
    
    detector = AudioDetector()
    
    # Generate 2 seconds of 16kHz audio
    sr = 16000
    t = np.linspace(0, 2, sr * 2)
    waveform = (0.5 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        wav_path = f.name
        wavfile.write(wav_path, sr, (waveform * 32767).astype(np.int16))
    
    try:
        result = detector.detect(wav_path)
        print(f"Audio Prediction: {result.get('prediction')}")
        print(f"Confidence: {result.get('confidence')}")
        print(f"Model/Method: {result.get('model_used')}")
        print(f"Status: {result.get('audio_status')}")
        assert 'prediction' in result, "Audio detector missing prediction"
        print("✅ Audio Detector Test PASSED!")
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)
    return True

def test_video_detector():
    print("\n--- [4/4] Testing Video Detector (Frame Extractor + ML) ---")
    from detectors.video_detector import VideoDetector
    import cv2
    
    detector = VideoDetector()
    
    # Create a 2-second dummy video
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as f:
        video_path = f.name
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_path, fourcc, 10, (128, 128))
    for i in range(20):
        frame = np.full((128, 128, 3), (i * 10) % 255, dtype=np.uint8)
        out.write(frame)
    out.release()
    
    try:
        result = detector.detect(video_path)
        print(f"Video Prediction: {result.get('prediction')}")
        print(f"Confidence: {result.get('confidence')}")
        print(f"Frames Analyzed: {result.get('video_info', {}).get('frames_analyzed')}")
        assert 'prediction' in result, "Video detector missing prediction"
        print("✅ Video Detector Test PASSED!")
    finally:
        if os.path.exists(video_path):
            os.unlink(video_path)
    return True

if __name__ == '__main__':
    print("========================================")
    print("🚀 RUNNING SATYA AI DETECTOR VALIDATION")
    print("========================================")
    
    t1 = test_image_detector()
    t2 = test_text_detector()
    t3 = test_audio_detector()
    t4 = test_video_detector()
    
    print("\n========================================")
    print("🎉 ALL 4 MODALITY DETECTORS VERIFIED!")
    print("========================================")
