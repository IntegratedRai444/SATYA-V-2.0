#!/usr/bin/env python3
"""
Model Configuration and Path Validation Script
Validates all model paths and ensures proper loading configuration
"""

import os
import sys
from pathlib import Path
import torch
from transformers import AutoConfig, AutoTokenizer
import json

def check_model_path(model_path: Path, model_name: str) -> dict:
    """Check if model path exists and contains valid model files"""
    result = {
        'name': model_name,
        'path': str(model_path),
        'exists': model_path.exists(),
        'files': [],
        'size_mb': 0,
        'valid': False
    }
    
    if model_path.exists():
        files = list(model_path.rglob('*'))
        result['files'] = [f.name for f in files if f.is_file()]
        
        # Calculate total size
        total_size = sum(f.stat().st_size for f in files if f.is_file())
        result['size_mb'] = round(total_size / (1024 * 1024), 2)
        
        # Check for essential model files
        essential_files = ['model.safetensors', 'pytorch_model.bin', 'config.json']
        has_essential = any(ef in result['files'] for ef in essential_files)
        result['valid'] = has_essential and result['size_mb'] > 10  # At least 10MB
    
    return result

def validate_hf_model(model_name: str, cache_dir: Path) -> dict:
    """Validate Hugging Face model in cache"""
    result = {
        'name': model_name,
        'type': 'huggingface',
        'cache_dir': str(cache_dir),
        'valid': False,
        'error': None
    }
    
    try:
        # Check if model exists in cache
        config = AutoConfig.from_pretrained(model_name, cache_dir=str(cache_dir), local_files_only=True)
        result['valid'] = True
        result['config'] = {
            'model_type': getattr(config, 'model_type', 'unknown'),
            'vocab_size': getattr(config, 'vocab_size', 0),
            'hidden_size': getattr(config, 'hidden_size', 0),
        }
    except Exception as e:
        result['error'] = str(e)
        result['valid'] = False
    
    return result

def main():
    """Main validation function"""
    print("=== SatyaAI Model Configuration Validation ===\n")
    
    # Define paths
    base_dir = Path(__file__).parent
    models_dir = base_dir / 'models'
    hf_cache_dir = Path(r'E:\AI\huggingface\hub')
    
    print(f"Base Directory: {base_dir}")
    print(f"Models Directory: {models_dir}")
    print(f"HF Cache Directory: {hf_cache_dir}")
    print()
    
    # Local models to check
    local_models = {
        'DFDC EfficientNet-B7': models_dir / 'dfdc_efficientnet_b7_proper',
        'Xception': models_dir / 'xception',
        'Audio Wav2Vec2': models_dir / 'audio',
        'Text RoBERTa': models_dir / 'text',
        'Video Models': models_dir / 'video',
    }
    
    # Hugging Face models to check
    hf_models = [
        'dima806/deepfake_vs_real_image_detection',
        'facebook/wav2vec2-base',
        'facebook/wav2vec2-large-960h',
        'microsoft/wavlm-base-plus',
        'microsoft/DialoGPT-medium',
        'roberta-base',
        'facebook/timesformer-base-finetuned-k400',
        'google/vit-base-patch16-224',
        'microsoft/beit-base-patch16-224-pt22k'
    ]
    
    print("=== LOCAL MODELS VALIDATION ===")
    local_results = {}
    for name, path in local_models.items():
        result = check_model_path(path, name)
        local_results[name] = result
        
        status = "✅ VALID" if result['valid'] else "❌ INVALID" if result['exists'] else "⚠️ MISSING"
        print(f"{status} {name}")
        print(f"  Path: {result['path']}")
        print(f"  Size: {result['size_mb']} MB")
        print(f"  Files: {len(result['files'])}")
        if result['files']:
            print(f"  Key files: {result['files'][:5]}")
        print()
    
    print("=== HUGGING FACE MODELS VALIDATION ===")
    hf_results = {}
    for model_name in hf_models:
        result = validate_hf_model(model_name, hf_cache_dir)
        hf_results[model_name] = result
        
        status = "✅ VALID" if result['valid'] else "❌ INVALID"
        print(f"{status} {model_name}")
        if result['error']:
            print(f"  Error: {result['error']}")
        elif result['valid']:
            config = result.get('config', {})
            print(f"  Type: {config.get('model_type', 'unknown')}")
            print(f"  Hidden Size: {config.get('hidden_size', 'N/A')}")
        print()
    
    # Generate configuration recommendations
    print("=== CONFIGURATION RECOMMENDATIONS ===")
    
    # Check critical models
    critical_models = {
        'Image Detection': ['DFDC EfficientNet-B7', 'dima806/deepfake_vs_real_image_detection'],
        'Audio Analysis': ['Audio Wav2Vec2', 'facebook/wav2vec2-base', 'microsoft/wavlm-base-plus'],
        'Text Analysis': ['Text RoBERTa', 'microsoft/DialoGPT-medium'],
        'Video Analysis': ['Video Models', 'facebook/timesformer-base-finetuned-k400']
    }
    
    for modality, model_list in critical_models.items():
        print(f"\n{modality}:")
        available = []
        missing = []
        
        for model_name in model_list:
            if model_name in local_results:
                result = local_results[model_name]
                if result['valid']:
                    available.append(model_name)
                else:
                    missing.append(model_name)
            elif model_name in hf_results:
                result = hf_results[model_name]
                if result['valid']:
                    available.append(model_name)
                else:
                    missing.append(model_name)
        
        print(f"  ✅ Available: {available}")
        print(f"  ❌ Missing/Invalid: {missing}")
    
    # Generate .env configuration suggestions
    print("\n=== .ENV CONFIGURATION UPDATES ===")
    
    env_updates = {
        'ENABLE_IMAGE_MODEL': str(any([
            local_results.get('DFDC EfficientNet-B7', {}).get('valid', False), 
            hf_results.get('dima806/deepfake_vs_real_image_detection', {}).get('valid', False)
        ])).lower(),
        
        'ENABLE_AUDIO_MODEL': str(any([
            local_results.get('Audio Wav2Vec2', {}).get('valid', False),
            hf_results.get('facebook/wav2vec2-base', {}).get('valid', False),
            hf_results.get('microsoft/wavlm-base-plus', {}).get('valid', False)
        ])).lower(),
        
        'ENABLE_TEXT_MODEL': str(any([
            local_results.get('Text RoBERTa', {}).get('valid', False),
            hf_results.get('microsoft/DialoGPT-medium', {}).get('valid', False),
            hf_results.get('roberta-base', {}).get('valid', False)
        ])).lower(),
        
        'ENABLE_VIDEO_MODEL': str(any([
            local_results.get('Video Models', {}).get('valid', False),
            hf_results.get('facebook/timesformer-base-finetuned-k400', {}).get('valid', False)
        ])).lower(),
    }
    
    print("Recommended .env settings:")
    for key, value in env_updates.items():
        print(f"  {key}={str(value).lower()}")
    
    print("\n=== VALIDATION COMPLETE ===")
    
    # Summary
    total_local = len(local_results)
    valid_local = sum(1 for r in local_results.values() if r['valid'])
    total_hf = len(hf_results)
    valid_hf = sum(1 for r in hf_results.values() if r['valid'])
    
    print(f"Local Models: {valid_local}/{total_local} valid")
    print(f"Hugging Face Models: {valid_hf}/{total_hf} valid")
    print(f"Overall System Health: {((valid_local + valid_hf) / (total_local + total_hf) * 100):.1f}%")

if __name__ == "__main__":
    main()
