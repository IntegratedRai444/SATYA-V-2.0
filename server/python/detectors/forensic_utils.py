"""
Lightweight Forensic Analysis Utilities

Contains only the functions actually used by image_detector.py:
- analyze_ela: Error Level Analysis
- analyze_prnu: Photo Response Non-Uniformity Analysis

All other functions (FFT, compression, sensor patterns, MesoNet, comprehensive)
were dead code and removed.
"""

import io
import cv2
import numpy as np
import PIL.Image as PILImage
from typing import Union, Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)


def _calculate_mean_diff_score(mean_diff: float) -> float:
    """Calculate score based on mean ELA difference"""
    if mean_diff < 3:
        return 0.95
    elif mean_diff < 8:
        return 0.85 - (mean_diff - 3) * 0.06
    elif mean_diff < 15:
        return 0.55 - (mean_diff - 8) * 0.05
    else:
        return max(0.2, 0.20 - (mean_diff - 15) * 0.01)


def _calculate_std_diff_score(std_diff: float) -> float:
    """Calculate score based on ELA difference standard deviation"""
    if std_diff < 5:
        return 0.9
    elif std_diff < 12:
        return 0.8 - (std_diff - 5) * 0.04
    elif std_diff < 25:
        return 0.48 - (std_diff - 12) * 0.03
    else:
        return max(0.15, 0.15 - (std_diff - 25) * 0.002)


def _calculate_max_diff_score(max_diff: float) -> float:
    """Calculate score based on maximum ELA difference"""
    if max_diff < 50:
        return 0.9
    elif max_diff < 120:
        return 0.8 - (max_diff - 50) * 0.004
    elif max_diff < 200:
        return 0.48 - (max_diff - 120) * 0.003
    else:
        return max(0.2, 0.2 - (max_diff - 200) * 0.001)


def _calculate_distribution_score(ela_diff: np.ndarray) -> float:
    """Calculate score based on ELA difference distribution"""
    hist, _ = np.histogram(ela_diff.flatten(), bins=50, density=True)
    nonzero_pixels = np.sum(ela_diff > 1)
    total_pixels = ela_diff.size
    nonzero_ratio = nonzero_pixels / total_pixels
    
    diff_flat = ela_diff.flatten()
    diff_mean = np.mean(diff_flat)
    diff_std = np.std(diff_flat)
    skewness = np.mean(((diff_flat - diff_mean) / (diff_std + 1e-8)) ** 3)
    
    if nonzero_ratio < 0.1 and abs(skewness) < 1.0:
        return 0.9
    elif nonzero_ratio < 0.3 and abs(skewness) < 2.0:
        return 0.7
    else:
        return 0.4


def _detect_manipulation_indicators(ela_diff: np.ndarray, mean_diff: float) -> Dict:
    """Detect specific manipulation indicators in ELA analysis"""
    indicators = {
        "edge_artifacts": False,
        "block_artifacts": False,
        "compression_inconsistency": False,
        "suspicious_regions": 0
    }
    
    edge_threshold = mean_diff * 2
    edges = cv2.Canny(ela_diff.astype(np.uint8), 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    indicators["edge_artifacts"] = edge_density > 0.15
    
    if ela_diff.shape[0] >= 8 and ela_diff.shape[1] >= 8:
        block_size = 8
        h, w = ela_diff.shape[:2]
        block_variances = []
        
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = ela_diff[i:i+block_size, j:j+block_size]
                block_variances.append(np.var(block))
        
        if block_variances:
            variance_consistency = np.std(block_variances) / (np.mean(block_variances) + 1e-8)
            indicators["block_artifacts"] = variance_consistency > 0.5
    
    diff_regions = ela_diff > edge_threshold
    if np.any(diff_regions):
        labeled, num_features = cv2.connectedComponents(diff_regions.astype(np.uint8))
        region_sizes = []
        for i in range(1, num_features):
            region_size = np.sum(labeled == i)
            region_sizes.append(region_size)
        
        if region_sizes:
            size_variance = np.var(region_sizes)
            indicators["compression_inconsistency"] = size_variance > np.mean(region_sizes) * 2
    
    indicators["suspicious_regions"] = int(np.sum(ela_diff > edge_threshold))
    return indicators


def _analyze_spatial_consistency(block_stds: list, block_positions: list, 
                                h: int, w: int) -> Dict:
    """Analyze spatial consistency of noise patterns"""
    if not block_stds or len(block_positions) < 4:
        return {"score": 0.5, "details": "insufficient_blocks"}
    
    # Create grid of noise levels
    grid_h = max(p[0] for p in block_positions) // 32 + 1
    grid_w = max(p[1] for p in block_positions) // 32 + 1
    noise_grid = np.zeros((grid_h, grid_w))
    
    for (y, x), std in zip(block_positions, block_stds):
        gy, gx = y // 32, x // 32
        if gy < grid_h and gx < grid_w:
            noise_grid[gy, gx] = std
    
    # Calculate spatial gradient
    if grid_h > 1 and grid_w > 1:
        gy, gx = np.gradient(noise_grid)
        gradient_magnitude = np.sqrt(gy**2 + gx**2)
        spatial_variation = np.std(gradient_magnitude)
    else:
        spatial_variation = 0
    
    # Score: lower spatial variation = more consistent = more real
    score = max(0.1, 1.0 - spatial_variation * 10)
    return {"score": float(np.clip(score, 0, 1)), "spatial_variation": float(spatial_variation)}


def _analyze_frequency_consistency(magnitude_spectrum: np.ndarray) -> Dict:
    """Analyze frequency domain consistency"""
    h, w = magnitude_spectrum.shape
    center_y, center_x = h // 2, w // 2
    
    # Radial profile
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((y - center_y)**2 + (x - center_x)**2).astype(int)
    max_r = min(center_y, center_x)
    
    radial_profile = np.zeros(max_r)
    radial_count = np.zeros(max_r)
    
    for i in range(max_r):
        mask = (r == i)
        if np.any(mask):
            radial_profile[i] = np.mean(magnitude_spectrum[mask])
            radial_count[i] = np.sum(mask)
    
    valid = radial_count > 0
    if np.sum(valid) < 10:
        return {"score": 0.5, "details": "insufficient_radial_data"}
    
    profile_valid = radial_profile[valid]
    smoothness = 1.0 / (1.0 + np.std(np.diff(profile_valid)))
    score = float(np.clip(smoothness, 0, 1))
    return {"score": score, "radial_profile": profile_valid.tolist()[:20]}


def _calculate_noise_variance_score(variance: float) -> float:
    """Calculate score based on noise variance"""
    if variance < 0.01:
        return 0.9
    elif variance < 0.1:
        return 0.7 - variance * 2
    else:
        return max(0.2, 0.5 - variance)


def _calculate_anomaly_score(anomalous_count: int, total_blocks: int) -> float:
    """Calculate score based on anomalous blocks ratio"""
    if total_blocks == 0:
        return 0.5
    ratio = anomalous_count / total_blocks
    if ratio < 0.05:
        return 0.9
    elif ratio < 0.15:
        return 0.7 - ratio * 2
    else:
        return max(0.2, 0.4 - ratio)


def analyze_ela(image_input: Union[str, np.ndarray, PILImage.Image], 
                quality_range: Tuple[int, int] = (85, 95), 
                adaptive: bool = True) -> Dict:
    """
    Enhanced Error Level Analysis (ELA)
    Detects JPEG compression artifacts and manipulation traces
    """
    try:
        if isinstance(image_input, str):
            image = PILImage.open(image_input).convert("RGB")
            source = "file"
        elif isinstance(image_input, np.ndarray):
            image = PILImage.fromarray(image_input).convert("RGB")
            source = "numpy"
        elif isinstance(image_input, PILImage.Image):
            image = image_input.convert("RGB")
            source = "pil"
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")
        
        orig_np = np.array(image, dtype=np.float32)
        
        if adaptive:
            quality_scores = {}
            ela_maps = {}
            min_quality, max_quality = quality_range
            
            for quality in range(min_quality, max_quality + 1, 5):
                buffer = io.BytesIO()
                image.save(buffer, "JPEG", quality=quality)
                buffer.seek(0)
                resaved = PILImage.open(buffer)
                resaved_np = np.array(resaved, dtype=np.float32)
                
                ela_diff = np.abs(orig_np - resaved_np)
                mean_diff = np.mean(ela_diff)
                std_diff = np.std(ela_diff)
                
                quality_scores[quality] = {
                    "mean_diff": float(mean_diff),
                    "std_diff": float(std_diff),
                    "max_diff": float(np.max(ela_diff))
                }
                ela_maps[quality] = ela_diff
            
            best_quality = max(quality_scores.keys(), 
                             key=lambda q: quality_scores[q]["std_diff"])
            ela_diff = ela_maps[best_quality]
            best_metrics = quality_scores[best_quality]
        else:
            quality = quality_range[0] if isinstance(quality_range, tuple) else quality_range
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=quality)
            buffer.seek(0)
            resaved = PILImage.open(buffer)
            resaved_np = np.array(resaved, dtype=np.float32)
            ela_diff = np.abs(orig_np - resaved_np)
            best_metrics = {
                "mean_diff": float(np.mean(ela_diff)),
                "std_diff": float(np.std(ela_diff)),
                "max_diff": float(np.max(ela_diff))
            }
            best_quality = quality
        
        ela_enhanced = np.clip(ela_diff * 10, 0, 255).astype(np.uint8)
        
        mean_diff = best_metrics["mean_diff"]
        std_diff = best_metrics["std_diff"]
        max_diff = best_metrics["max_diff"]
        
        score_factors = {
            "mean_diff_score": _calculate_mean_diff_score(mean_diff),
            "std_diff_score": _calculate_std_diff_score(std_diff),
            "max_diff_score": _calculate_max_diff_score(max_diff),
            "distribution_score": _calculate_distribution_score(ela_diff)
        }
        
        final_score = (
            score_factors["mean_diff_score"] * 0.3 +
            score_factors["std_diff_score"] * 0.3 +
            score_factors["max_diff_score"] * 0.2 +
            score_factors["distribution_score"] * 0.2
        )
        
        manipulation_indicators = _detect_manipulation_indicators(ela_diff, mean_diff)
        
        return {
            "score": float(np.clip(final_score, 0, 1)),
            "ela_map": {
                "enhanced": ela_enhanced.tolist(),
                "raw_diff": ela_diff.tolist(),
                "shape": ela_diff.shape
            },
            "quality_analysis": {
                "best_quality": best_quality,
                "quality_scores": quality_scores if adaptive else {best_quality: best_metrics},
                "adaptive_used": adaptive
            },
            "manipulation_indicators": manipulation_indicators,
            "score_factors": score_factors,
            "metadata": {
                "method": "enhanced_error_level_analysis",
                "input_source": source,
                "image_shape": orig_np.shape,
                "analysis_quality": best_quality
            }
        }

    except Exception as e:
        logger.error(f"ELA analysis failed: {e}")
        return {"score": 0.5, "error": str(e)}


def analyze_prnu(image_input: Union[str, np.ndarray, PILImage.Image], 
                  block_size: int = 64, 
                  advanced: bool = True) -> Dict:
    """
    Advanced PRNU (Photo Response Non-Uniformity) Analysis
    Detects camera sensor noise fingerprint inconsistencies
    """
    try:
        if isinstance(image_input, str):
            image = PILImage.open(image_input).convert("RGB")
            image_np = np.array(image, dtype=np.float32)
        elif isinstance(image_input, np.ndarray):
            image_np = image_input.astype(np.float32)
        elif isinstance(image_input, PILImage.Image):
            image_np = np.array(image_input.convert("RGB"), dtype=np.float32)
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")
        
        if len(image_np.shape) == 3:
            gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
        else:
            gray = image_np.astype(np.float32)

        if advanced:
            denoised_1 = cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)
            denoised_2 = cv2.medianBlur(gray.astype(np.uint8), 5).astype(np.float32)
            denoised_3 = cv2.GaussianBlur(gray, (3, 3), 0.5)
            
            denoised = (denoised_1 + denoised_2 + denoised_3) / 3.0
            noise_residual = gray - denoised
            
            fft_noise = np.fft.fft2(noise_residual)
            fft_shift = np.fft.fftshift(fft_noise)
            magnitude_spectrum = np.abs(fft_shift)
            
        else:
            denoised = cv2.medianBlur(gray.astype(np.uint8), 5).astype(np.float32)
            noise_residual = gray - denoised
            magnitude_spectrum = None

        h, w = gray.shape
        block_stds = []
        block_means = []
        block_entropies = []
        block_positions = []

        for i in range(0, h - block_size, block_size // 2):
            for j in range(0, w - block_size, block_size // 2):
                block_noise = noise_residual[i : i + block_size, j : j + block_size]
                
                block_std = np.std(block_noise)
                block_mean = np.mean(np.abs(block_noise))
                
                hist, _ = np.histogram(block_noise, bins=32, density=True)
                hist = hist[hist > 0]
                block_entropy = -np.sum(hist * np.log2(hist + 1e-10))
                
                block_stds.append(block_std)
                block_means.append(block_mean)
                block_entropies.append(block_entropy)
                block_positions.append((i, j))

        noise_variance = np.var(block_stds)
        noise_mean = np.mean(block_stds)
        noise_std = np.std(block_stds)
        
        spatial_consistency = _analyze_spatial_consistency(
            block_stds, block_positions, h, w
        )
        
        freq_consistency = None
        if advanced and magnitude_spectrum is not None:
            freq_consistency = _analyze_frequency_consistency(magnitude_spectrum)
        
        anomaly_threshold = noise_mean + 2 * noise_std
        anomalous_blocks = [
            (pos, std) for pos, std in zip(block_positions, block_stds)
            if std > anomaly_threshold
        ]
        
        consistency_scores = {
            "variance_score": _calculate_noise_variance_score(noise_variance),
            "spatial_score": spatial_consistency["score"],
            "frequency_score": freq_consistency["score"] if freq_consistency else 0.5,
            "anomaly_score": _calculate_anomaly_score(len(anomalous_blocks), len(block_stds))
        }
        
        final_score = (
            consistency_scores["variance_score"] * 0.3 +
            consistency_scores["spatial_score"] * 0.3 +
            consistency_scores["frequency_score"] * 0.2 +
            consistency_scores["anomaly_score"] * 0.2
        )

        return {
            "score": float(np.clip(final_score, 0, 1)),
            "noise_analysis": {
                "global_std": float(noise_std),
                "global_mean": float(noise_mean),
                "variance": float(noise_variance),
                "block_count": len(block_stds)
            },
            "spatial_analysis": spatial_consistency,
            "frequency_analysis": freq_consistency,
            "anomaly_detection": {
                "anomalous_blocks": len(anomalous_blocks),
                "anomaly_ratio": len(anomalous_blocks) / len(block_stds),
                "anomaly_positions": anomalous_blocks[:10]
            },
            "consistency_scores": consistency_scores,
            "metadata": {
                "method": "advanced_prnu_analysis",
                "block_size": block_size,
                "advanced_mode": advanced,
                "image_shape": gray.shape
            }
        }

    except Exception as e:
        logger.error(f"PRNU analysis failed: {e}")
        return {"score": 0.5, "error": str(e)}
