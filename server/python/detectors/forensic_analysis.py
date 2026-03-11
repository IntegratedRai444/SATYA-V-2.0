"""
Forensic Analysis Module for Image Deepfake Detection
Implements advanced ELA, PRNU, and comprehensive forensic techniques

Features:
- Error Level Analysis (ELA) with adaptive quality testing
- Photo Response Non-Uniformity (PRNU) analysis
- Noise pattern analysis
- Compression artifact detection
- Statistical anomaly detection
- MesoNet CNN for deepfake classification
"""

import io
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional, Union
from datetime import datetime

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image as PILImage

logger = logging.getLogger(__name__)


def analyze_ela(image_input: Union[str, np.ndarray, PILImage.Image], 
                quality_range: Tuple[int, int] = (85, 95), 
                adaptive: bool = True) -> Dict:
    
    try:
        # Handle different input types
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
        
        # Convert to numpy for analysis
        orig_np = np.array(image, dtype=np.float32)
        
        # Adaptive quality testing if enabled
        if adaptive:
            quality_scores = {}
            ela_maps = {}
            min_quality, max_quality = quality_range
            
            for quality in range(min_quality, max_quality + 1, 5):
                # Resave at specified quality
                buffer = io.BytesIO()
                image.save(buffer, "JPEG", quality=quality)
                buffer.seek(0)
                resaved = PILImage.open(buffer)
                resaved_np = np.array(resaved, dtype=np.float32)
                
                # Calculate ELA difference
                ela_diff = np.abs(orig_np - resaved_np)
                
                # Calculate metrics
                mean_diff = np.mean(ela_diff)
                std_diff = np.std(ela_diff)
                
                # Store results
                quality_scores[quality] = {
                    "mean_diff": float(mean_diff),
                    "std_diff": float(std_diff),
                    "max_diff": float(np.max(ela_diff))
                }
                ela_maps[quality] = ela_diff
            
            # Find optimal quality (highest variance indicates manipulation)
            best_quality = max(quality_scores.keys(), 
                             key=lambda q: quality_scores[q]["std_diff"])
            ela_diff = ela_maps[best_quality]
            best_metrics = quality_scores[best_quality]
            
        else:
            # Single quality analysis (backward compatibility)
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
        
        # Enhanced ELA visualization
        ela_enhanced = np.clip(ela_diff * 10, 0, 255).astype(np.uint8)
        
        # Calculate comprehensive score
        mean_diff = best_metrics["mean_diff"]
        std_diff = best_metrics["std_diff"]
        max_diff = best_metrics["max_diff"]
        
        # Advanced scoring with multiple factors
        score_factors = {
            "mean_diff_score": _calculate_mean_diff_score(mean_diff),
            "std_diff_score": _calculate_std_diff_score(std_diff),
            "max_diff_score": _calculate_max_diff_score(max_diff),
            "distribution_score": _calculate_distribution_score(ela_diff)
        }
        
        # Weighted combination
        final_score = (
            score_factors["mean_diff_score"] * 0.3 +
            score_factors["std_diff_score"] * 0.3 +
            score_factors["max_diff_score"] * 0.2 +
            score_factors["distribution_score"] * 0.2
        )
        
        # Detect manipulation indicators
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
    
    Args:
        image_input: Path to image file, numpy array, or PIL Image
        block_size: Size of blocks for noise analysis (64, 32, 16 recommended)
        advanced: Whether to use advanced noise analysis techniques

    Returns:
        Dictionary with comprehensive PRNU analysis results
    """
    try:
        # Handle different input types
        if isinstance(image_input, str):
            image = PILImage.open(image_input).convert("RGB")
            image_np = np.array(image, dtype=np.float32)
        elif isinstance(image_input, np.ndarray):
            image_np = image_input.astype(np.float32)
        elif isinstance(image_input, PILImage.Image):
            image_np = np.array(image_input.convert("RGB"), dtype=np.float32)
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")
        
        # Convert to grayscale for noise analysis
        if len(image_np.shape) == 3:
            gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
        else:
            gray = image_np.astype(np.float32)

        # Advanced noise extraction
        if advanced:
            # Multi-scale denoising for better noise extraction
            denoised_1 = cv2.medianBlur(gray.astype(np.uint8), 3).astype(np.float32)
            denoised_2 = cv2.medianBlur(gray.astype(np.uint8), 5).astype(np.float32)
            denoised_3 = cv2.GaussianBlur(gray, (3, 3), 0.5)
            
            # Combine denoising methods
            denoised = (denoised_1 + denoised_2 + denoised_3) / 3.0
            noise_residual = gray - denoised
            
            # Frequency domain analysis
            fft_noise = np.fft.fft2(noise_residual)
            fft_shift = np.fft.fftshift(fft_noise)
            magnitude_spectrum = np.abs(fft_shift)
            
        else:
            # Simple denoising (backward compatibility)
            denoised = cv2.medianBlur(gray.astype(np.uint8), 5).astype(np.float32)
            noise_residual = gray - denoised
            magnitude_spectrum = None

        # Multi-block noise analysis
        h, w = gray.shape
        block_stds = []
        block_means = []
        block_entropies = []
        block_positions = []

        for i in range(0, h - block_size, block_size // 2):  # Overlapping blocks
            for j in range(0, w - block_size, block_size // 2):
                block_noise = noise_residual[i : i + block_size, j : j + block_size]
                
                # Calculate noise statistics
                block_std = np.std(block_noise)
                block_mean = np.mean(np.abs(block_noise))
                
                # Calculate entropy for complexity analysis
                hist, _ = np.histogram(block_noise, bins=32, density=True)
                hist = hist[hist > 0]
                block_entropy = -np.sum(hist * np.log2(hist + 1e-10))
                
                block_stds.append(block_std)
                block_means.append(block_mean)
                block_entropies.append(block_entropy)
                block_positions.append((i, j))

        # Advanced consistency analysis
        noise_variance = np.var(block_stds)
        noise_mean = np.mean(block_stds)
        noise_std = np.std(block_stds)
        
        # Spatial consistency analysis
        spatial_consistency = _analyze_spatial_consistency(
            block_stds, block_positions, h, w
        )
        
        # Frequency domain consistency (if advanced)
        freq_consistency = None
        if advanced and magnitude_spectrum is not None:
            freq_consistency = _analyze_frequency_consistency(magnitude_spectrum)
        
        # Anomaly detection
        anomaly_threshold = noise_mean + 2 * noise_std
        anomalous_blocks = [
            (pos, std) for pos, std in zip(block_positions, block_stds)
            if std > anomaly_threshold
        ]
        
        # Scoring algorithm
        consistency_scores = {
            "variance_score": _calculate_noise_variance_score(noise_variance),
            "spatial_score": spatial_consistency["score"],
            "frequency_score": freq_consistency["score"] if freq_consistency else 0.5,
            "anomaly_score": _calculate_anomaly_score(len(anomalous_blocks), len(block_stds))
        }
        
        # Weighted final score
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
                "anomaly_positions": anomalous_blocks[:10]  # Top 10 anomalies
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


class MesoNet(nn.Module):
    """
    Enhanced MesoNet: Lightweight CNN for deepfake detection
    Based on "MesoNet: a Compact Facial Video Forgery Detection Network"
    
    Improvements:
    - Better initialization
    - Dropout regularization
    - Batch normalization improvements
    - Enhanced feature extraction
    """

    def __init__(self, num_classes=2, dropout_rate=0.5):
        super(MesoNet, self).__init__()
        self.dropout_rate = dropout_rate

        # Enhanced convolutional layers with better architecture
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(8, 8, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm2d(8)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(8, 16, kernel_size=5, padding=2)
        self.bn3 = nn.BatchNorm2d(16)
        self.relu3 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(2, 2)

        self.conv4 = nn.Conv2d(16, 16, kernel_size=5, padding=2)
        self.bn4 = nn.BatchNorm2d(16)
        self.relu4 = nn.ReLU(inplace=True)
        self.pool4 = nn.MaxPool2d(4, 4)

        # Enhanced fully connected layers
        # Assuming input size 256x256, after pooling: 256/2/2/2/4 = 8
        self.fc1 = nn.Linear(16 * 8 * 8, 16)
        self.bn_fc1 = nn.BatchNorm1d(16)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(16, num_classes)
        
        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights using proper initialization strategies"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Enhanced forward pass with better feature extraction
        # Conv block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        # Conv block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        # Conv block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.pool3(x)

        # Conv block 4
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu4(x)
        x = self.pool4(x)

        # Flatten and fully connected layers
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.bn_fc1(x)
        x = self.relu1(x)  # Reuse ReLU activation
        x = self.dropout1(x)
        x = self.fc2(x)

        return x


def create_mesonet(pretrained=False, model_path: Optional[str] = None, 
                  dropout_rate: float = 0.5) -> MesoNet:
    """
    Create enhanced MesoNet model with improved loading and initialization
    
    Args:
        pretrained: Whether to load pretrained weights (if available)
        model_path: Specific path to model weights
        dropout_rate: Dropout rate for regularization

    Returns:
        Enhanced MesoNet model
    """
    model = MesoNet(num_classes=2, dropout_rate=dropout_rate)

    if pretrained:
        try:
            # Try multiple potential model paths
            potential_paths = []
            
            if model_path:
                potential_paths.append(Path(model_path))
            
            # Default paths
            models_dir = Path(__file__).parent.parent / "models"
            potential_paths.extend([
                models_dir / "mesonet_pretrained.pth",
                models_dir / "mesonet" / "mesonet_pretrained.pth",
                models_dir / "forensic" / "mesonet_pretrained.pth"
            ])
            
            model_loaded = False
            for path in potential_paths:
                if path.exists():
                    logger.info(f"Loading MesoNet weights from {path}")
                    state_dict = torch.load(path, map_location="cpu")
                    
                    # Handle different state dict formats
                    if "state_dict" in state_dict:
                        state_dict = state_dict["state_dict"]
                    elif "model" in state_dict:
                        state_dict = state_dict["model"]
                    
                    # Filter out incompatible keys
                    model_dict = model.state_dict()
                    state_dict = {k: v for k, v in state_dict.items() 
                                if k in model_dict and v.size() == model_dict[k].size()}
                    
                    model.load_state_dict(state_dict, strict=False)
                    model_loaded = True
                    logger.info(f"✅ Loaded MesoNet weights from {path}")
                    break
            
            if not model_loaded:
                logger.warning("⚠️ No pretrained MesoNet weights found, using random initialization")
                logger.info(f"Checked paths: {potential_paths}")
                
        except Exception as e:
            logger.warning(f"⚠️ Failed to load pretrained MesoNet weights: {e}")
            logger.info("Using randomly initialized weights")

    return model


# Helper functions for enhanced analysis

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
    # Calculate histogram-based distribution analysis
    hist, _ = np.histogram(ela_diff.flatten(), bins=50, density=True)
    
    # Calculate distribution characteristics
    nonzero_pixels = np.sum(ela_diff > 1)
    total_pixels = ela_diff.size
    nonzero_ratio = nonzero_pixels / total_pixels
    
    # Calculate distribution skewness
    diff_flat = ela_diff.flatten()
    diff_mean = np.mean(diff_flat)
    diff_std = np.std(diff_flat)
    skewness = np.mean(((diff_flat - diff_mean) / (diff_std + 1e-8)) ** 3)
    
    # Score based on distribution characteristics
    if nonzero_ratio < 0.1 and abs(skewness) < 1.0:
        return 0.9  # Clean distribution
    elif nonzero_ratio < 0.3 and abs(skewness) < 2.0:
        return 0.7  # Moderate distribution
    else:
        return 0.4  # Suspicious distribution


def _detect_manipulation_indicators(ela_diff: np.ndarray, mean_diff: float) -> Dict:
    """Detect specific manipulation indicators in ELA analysis"""
    indicators = {
        "edge_artifacts": False,
        "block_artifacts": False,
        "compression_inconsistency": False,
        "suspicious_regions": 0
    }
    
    # Edge artifacts detection
    edge_threshold = mean_diff * 2
    edges = cv2.Canny(ela_diff.astype(np.uint8), 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    indicators["edge_artifacts"] = edge_density > 0.15
    
    # Block artifacts detection (common in JPEG compression)
    if ela_diff.shape[0] >= 8 and ela_diff.shape[1] >= 8:
        # Check for 8x8 block patterns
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
    
    # Compression inconsistency
    diff_regions = ela_diff > edge_threshold
    if np.any(diff_regions):
        region_sizes = []
        labeled, num_features = cv2.connectedComponents(diff_regions.astype(np.uint8))
        
        for i in range(1, num_features):
            region_size = np.sum(labeled == i)
            region_sizes.append(region_size)
        
        if region_sizes:
            size_variance = np.var(region_sizes)
            indicators["compression_inconsistency"] = size_variance > np.mean(region_sizes) * 2
    
    # Count suspicious regions
    indicators["suspicious_regions"] = int(np.sum(ela_diff > edge_threshold))
    
    return indicators


def _analyze_spatial_consistency(block_stds: list, block_positions: list, 
                                h: int, w: int) -> Dict:
    """Analyze spatial consistency of noise patterns"""
    if len(block_stds) < 4:
        return {"score": 0.5, "consistent": True, "pattern": "insufficient_data"}
    
    # Calculate spatial gradients
    positions_array = np.array(block_positions)
    stds_array = np.array(block_stds)
    
    # Calculate spatial correlation
    distances = np.sqrt(np.sum((positions_array[:, None] - positions_array[None, :]) ** 2, axis=2))
    std_diffs = np.abs(stds_array[:, None] - stds_array[None, :])
    
    # Remove self-comparisons (distance = 0)
    mask = distances > 0
    if np.any(mask):
        correlation = np.corrcoef(distances[mask].flatten(), std_diffs[mask].flatten())[0, 1]
        if np.isnan(correlation):
            correlation = 0
    else:
        correlation = 0
    
    # Check for patterns
    consistent = abs(correlation) < 0.3  # Low spatial correlation expected
    
    # Pattern detection
    if abs(correlation) < 0.1:
        pattern = "random_uniform"
        score = 0.9
    elif abs(correlation) < 0.3:
        pattern = "mostly_uniform"
        score = 0.7
    elif correlation > 0.3:
        pattern = "gradient_pattern"
        score = 0.5
    else:
        pattern = "patchy_pattern"
        score = 0.4
    
    return {
        "score": score,
        "consistent": consistent,
        "pattern": pattern,
        "correlation": float(correlation),
        "spatial_variance": float(np.var(stds_array))
    }


def _analyze_frequency_consistency(magnitude_spectrum: np.ndarray) -> Dict:
    """Analyze frequency domain consistency of noise patterns"""
    # Analyze different frequency regions
    h, w = magnitude_spectrum.shape
    center_y, center_x = h // 2, w // 2
    
    # Define frequency regions
    low_freq_mask = np.zeros_like(magnitude_spectrum, dtype=bool)
    mid_freq_mask = np.zeros_like(magnitude_spectrum, dtype=bool)
    high_freq_mask = np.zeros_like(magnitude_spectrum, dtype=bool)
    
    # Create circular masks for frequency regions
    y, x = np.ogrid[:h, :w]
    distance_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    
    max_radius = min(center_x, center_y)
    low_freq_mask = distance_from_center <= max_radius * 0.3
    mid_freq_mask = (distance_from_center > max_radius * 0.3) & (distance_from_center <= max_radius * 0.7)
    high_freq_mask = distance_from_center > max_radius * 0.7
    
    # Calculate energy in each frequency region
    low_freq_energy = np.sum(magnitude_spectrum[low_freq_mask])
    mid_freq_energy = np.sum(magnitude_spectrum[mid_freq_mask])
    high_freq_energy = np.sum(magnitude_spectrum[high_freq_mask])
    total_energy = low_freq_energy + mid_freq_energy + high_freq_energy
    
    if total_energy > 0:
        low_freq_ratio = low_freq_energy / total_energy
        mid_freq_ratio = mid_freq_energy / total_energy
        high_freq_ratio = high_freq_energy / total_energy
    else:
        low_freq_ratio = mid_freq_ratio = high_freq_ratio = 1/3
    
    # Authentic images typically have balanced frequency distribution
    # Manipulated images often show anomalies in frequency distribution
    expected_low = 0.4  # Expected low frequency ratio
    expected_mid = 0.4  # Expected mid frequency ratio
    expected_high = 0.2  # Expected high frequency ratio
    
    deviation = abs(low_freq_ratio - expected_low) + abs(mid_freq_ratio - expected_mid) + abs(high_freq_ratio - expected_high)
    
    # Score based on deviation from expected distribution
    if deviation < 0.2:
        score = 0.9
        pattern = "natural_frequency"
    elif deviation < 0.4:
        score = 0.7
        pattern = "mostly_natural"
    elif deviation < 0.6:
        score = 0.5
        pattern = "suspicious_frequency"
    else:
        score = 0.3
        pattern = "unnatural_frequency"
    
    return {
        "score": score,
        "pattern": pattern,
        "frequency_ratios": {
            "low": float(low_freq_ratio),
            "mid": float(mid_freq_ratio),
            "high": float(high_freq_ratio)
        },
        "deviation": float(deviation)
    }


def _calculate_noise_variance_score(variance: float) -> float:
    """Calculate score based on noise variance"""
    if variance < 0.3:
        return 0.95  # Very consistent noise
    elif variance < 0.8:
        return 0.85 - (variance - 0.3) * 0.3  # Slightly inconsistent
    elif variance < 1.5:
        return 0.7 - (variance - 0.8) * 0.2  # Moderately inconsistent
    elif variance < 3.0:
        return 0.56 - (variance - 1.5) * 0.15  # Highly inconsistent
    else:
        return max(0.2, 0.335 - (variance - 3.0) * 0.05)  # Very inconsistent


def _calculate_anomaly_score(anomalous_count: int, total_blocks: int) -> float:
    """Calculate score based on anomaly detection"""
    anomaly_ratio = anomalous_count / total_blocks if total_blocks > 0 else 0
    
    if anomaly_ratio < 0.05:
        return 0.95  # Very few anomalies
    elif anomaly_ratio < 0.15:
        return 0.85 - (anomaly_ratio - 0.05) * 2  # Few anomalies
    elif anomaly_ratio < 0.3:
        return 0.65 - (anomaly_ratio - 0.15) * 1.5  # Some anomalies
    elif anomaly_ratio < 0.5:
        return 0.425 - (anomaly_ratio - 0.3) * 1  # Many anomalies
    else:
        return max(0.1, 0.225 - (anomaly_ratio - 0.5) * 0.5)  # Very many anomalies


# Additional advanced forensic analysis functions

def analyze_compression_artifacts(image_input: Union[str, np.ndarray, PILImage.Image]) -> Dict:
    """
    Advanced compression artifact analysis
    Detects JPEG compression inconsistencies and double compression artifacts
    
    Args:
        image_input: Path to image file, numpy array, or PIL Image
        
    Returns:
        Dictionary with compression analysis results
    """
    try:
        # Handle different input types
        if isinstance(image_input, str):
            image = PILImage.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            image = PILImage.fromarray(image_input).convert("RGB")
        elif isinstance(image_input, PILImage.Image):
            image = image_input.convert("RGB")
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")
        
        image_np = np.array(image, dtype=np.float32)
        
        # Analyze DCT coefficients for compression artifacts
        if len(image_np.shape) == 3:
            gray = cv2.cvtColor(image_np.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = image_np.astype(np.uint8)
        
        # Block-based DCT analysis
        block_size = 8
        h, w = gray.shape
        dct_coefficients = []
        
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = gray[i:i+block_size, j:j+block_size]
                
                # Apply DCT
                dct_block = cv2.dct(block.astype(np.float32))
                
                # Analyze coefficient distribution
                coeffs = dct_block.flatten()
                dct_coefficients.extend(coeffs)
        
        dct_coefficients = np.array(dct_coefficients)
        
        # Calculate compression indicators
        dct_mean = np.mean(dct_coefficients)
        dct_std = np.std(dct_coefficients)
        dct_zeros = np.sum(dct_coefficients == 0) / len(dct_coefficients)
        
        # Detect double compression artifacts
        # Double compression often shows periodic patterns in DCT coefficients
        hist, _ = np.histogram(dct_coefficients, bins=256, density=True)
        hist_smooth = np.convolve(hist, np.ones(5)/5, mode='same')  # Smooth histogram
        
        # Calculate histogram irregularity
        hist_diff = np.diff(hist_smooth)
        irregularity = np.std(hist_diff)
        
        # Scoring based on compression artifacts
        compression_score = _calculate_compression_score(dct_zeros, irregularity, dct_std)
        
        return {
            "score": compression_score,
            "compression_analysis": {
                "dct_zeros_ratio": float(dct_zeros),
                "histogram_irregularity": float(irregularity),
                "dct_std": float(dct_std),
                "dct_mean": float(dct_mean)
            },
            "artifacts_detected": {
                "double_compression": irregularity > 0.01,
                "high_compression": dct_zeros > 0.3,
                "inconsistent_compression": dct_std > 50
            },
            "metadata": {
                "method": "compression_artifact_analysis",
                "image_shape": gray.shape,
                "blocks_analyzed": len(dct_coefficients) // 64
            }
        }
        
    except Exception as e:
        logger.error(f"Compression artifact analysis failed: {e}")
        return {"score": 0.5, "error": str(e)}


def analyze_sensor_patterns(image_input: Union[str, np.ndarray, PILImage.Image]) -> Dict:
    """
    Advanced sensor pattern analysis
    Detects camera sensor inconsistencies and processing artifacts
    
    Args:
        image_input: Path to image file, numpy array, or PIL Image
        
    Returns:
        Dictionary with sensor pattern analysis results
    """
    try:
        # Handle different input types
        if isinstance(image_input, str):
            image = PILImage.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            image = PILImage.fromarray(image_input).convert("RGB")
        elif isinstance(image_input, PILImage.Image):
            image = image_input.convert("RGB")
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")
        
        image_np = np.array(image, dtype=np.float32)
        
        # Analyze each color channel separately
        channel_patterns = {}
        overall_consistency = 0
        
        for channel_idx, channel_name in enumerate(['R', 'G', 'B']):
            channel = image_np[:, :, channel_idx]
            
            # Calculate channel-specific metrics
            channel_mean = np.mean(channel)
            channel_std = np.std(channel)
            
            # Analyze spatial patterns
            # Divide into blocks and analyze consistency
            block_size = 32
            h, w = channel.shape
            block_means = []
            block_stds = []
            
            for i in range(0, h - block_size, block_size // 2):
                for j in range(0, w - block_size, block_size // 2):
                    block = channel[i:i+block_size, j:j+block_size]
                    block_means.append(np.mean(block))
                    block_stds.append(np.std(block))
            
            # Calculate consistency metrics
            mean_consistency = 1.0 - (np.std(block_means) / (np.mean(block_means) + 1e-8))
            std_consistency = 1.0 - (np.std(block_stds) / (np.mean(block_stds) + 1e-8))
            
            # Analyze frequency domain patterns
            fft_channel = np.fft.fft2(channel)
            fft_shift = np.fft.fftshift(fft_channel)
            magnitude = np.abs(fft_shift)
            
            # Calculate radial frequency profile
            center_y, center_x = h // 2, w // 2
            y, x = np.ogrid[:h, :w]
            r = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            
            # Bin the frequencies
            r_int = r.astype(int)
            tbin = np.bincount(r_int.ravel(), magnitude.ravel())
            nr = np.bincount(r_int.ravel())
            radial_profile = tbin / nr
            
            # Calculate frequency consistency
            freq_consistency = _calculate_frequency_consistency_score(radial_profile)
            
            channel_patterns[channel_name] = {
                "mean": float(channel_mean),
                "std": float(channel_std),
                "mean_consistency": float(mean_consistency),
                "std_consistency": float(std_consistency),
                "frequency_consistency": float(freq_consistency),
                "overall_score": float((mean_consistency + std_consistency + freq_consistency) / 3)
            }
            
            overall_consistency += channel_patterns[channel_name]["overall_score"]
        
        overall_consistency /= 3
        
        # Detect cross-channel inconsistencies
        cross_channel_consistency = _analyze_cross_channel_consistency(channel_patterns)
        
        # Final scoring
        final_score = (overall_consistency * 0.6 + cross_channel_consistency * 0.4)
        
        return {
            "score": float(np.clip(final_score, 0, 1)),
            "channel_analysis": channel_patterns,
            "cross_channel_consistency": float(cross_channel_consistency),
            "sensor_patterns": {
                "consistent_channels": sum(1 for p in channel_patterns.values() if p["overall_score"] > 0.7),
                "inconsistent_channels": sum(1 for p in channel_patterns.values() if p["overall_score"] < 0.5)
            },
            "metadata": {
                "method": "sensor_pattern_analysis",
                "image_shape": image_np.shape,
                "channels_analyzed": 3
            }
        }
        
    except Exception as e:
        logger.error(f"Sensor pattern analysis failed: {e}")
        return {"score": 0.5, "error": str(e)}


def _calculate_compression_score(dct_zeros: float, irregularity: float, dct_std: float) -> float:
    """Calculate compression authenticity score"""
    # High zero ratio + low irregularity = normal compression
    # High irregularity = potential double compression
    # High std = potential manipulation
    
    if dct_zeros > 0.4 and irregularity < 0.005 and dct_std < 30:
        return 0.9  # Normal compression
    elif dct_zeros > 0.3 and irregularity < 0.01 and dct_std < 40:
        return 0.75  # Mostly normal
    elif irregularity > 0.02:
        return 0.4  # Double compression detected
    elif dct_std > 60:
        return 0.5  # High variance - suspicious
    else:
        return 0.65  # Moderate compression


def _calculate_frequency_consistency_score(radial_profile: np.ndarray) -> float:
    """Calculate frequency domain consistency score"""
    if len(radial_profile) < 10:
        return 0.5
    
    # Normalize the profile
    profile_norm = radial_profile / (np.max(radial_profile) + 1e-8)
    
    # Natural images have specific frequency characteristics
    # Check for 1/f-like decay
    frequencies = np.arange(len(profile_norm))
    
    # Fit power law (simplified)
    if len(frequencies) > 2 and len(profile_norm) > 2:
        # Take log of both (avoiding log(0))
        freq_log = np.log(frequencies[1:] + 1)
        profile_log = np.log(profile_norm[1:] + 1e-8)
        
        # Calculate correlation (natural images should have good correlation)
        if len(freq_log) > 1 and len(profile_log) > 1:
            correlation = np.corrcoef(freq_log, profile_log)[0, 1]
            if np.isnan(correlation):
                correlation = 0
            
            # Score based on correlation
            if correlation < -0.7:  # Good negative correlation (1/f decay)
                return 0.9
            elif correlation < -0.5:
                return 0.75
            elif correlation < -0.3:
                return 0.6
            else:
                return 0.4
    
    return 0.5


def _analyze_cross_channel_consistency(channel_patterns: Dict) -> float:
    """Analyze consistency between color channels"""
    if len(channel_patterns) < 2:
        return 0.5
    
    # Extract overall scores
    scores = [p["overall_score"] for p in channel_patterns.values()]
    
    # Calculate variance between channels
    score_variance = np.var(scores)
    score_mean = np.mean(scores)
    
    # Lower variance = more consistent
    if score_variance < 0.01:
        return 0.9
    elif score_variance < 0.05:
        return 0.8
    elif score_variance < 0.1:
        return 0.6
    else:
        return 0.4


# Comprehensive forensic analysis wrapper

def comprehensive_forensic_analysis(image_input: Union[str, np.ndarray, PILImage.Image],
                                 enable_ela: bool = True,
                                 enable_prnu: bool = True,
                                 enable_compression: bool = True,
                                 enable_sensor: bool = True) -> Dict:
    """
    Comprehensive forensic analysis combining multiple techniques
    
    Args:
        image_input: Path to image file, numpy array, or PIL Image
        enable_ela: Enable Error Level Analysis
        enable_prnu: Enable PRNU Analysis
        enable_compression: Enable Compression Artifact Analysis
        enable_sensor: Enable Sensor Pattern Analysis
        
    Returns:
        Dictionary with comprehensive forensic analysis results
    """
    try:
        results = {
            "overall_score": 0.0,
            "techniques_used": [],
            "individual_scores": {},
            "detailed_results": {},
            "recommendations": [],
            "confidence": 0.0,
            "metadata": {
                "method": "comprehensive_forensic_analysis",
                "timestamp": datetime.utcnow().isoformat() if 'datetime' in globals() else None
            }
        }
        
        scores = []
        
        # ELA Analysis
        if enable_ela:
            ela_result = analyze_ela(image_input, adaptive=True)
            results["individual_scores"]["ela"] = ela_result.get("score", 0.5)
            results["detailed_results"]["ela"] = ela_result
            results["techniques_used"].append("ELA")
            scores.append(ela_result.get("score", 0.5))
        
        # PRNU Analysis
        if enable_prnu:
            prnu_result = analyze_prnu(image_input, advanced=True)
            results["individual_scores"]["prnu"] = prnu_result.get("score", 0.5)
            results["detailed_results"]["prnu"] = prnu_result
            results["techniques_used"].append("PRNU")
            scores.append(prnu_result.get("score", 0.5))
        
        # Compression Analysis
        if enable_compression:
            comp_result = analyze_compression_artifacts(image_input)
            results["individual_scores"]["compression"] = comp_result.get("score", 0.5)
            results["detailed_results"]["compression"] = comp_result
            results["techniques_used"].append("Compression")
            scores.append(comp_result.get("score", 0.5))
        
        # Sensor Pattern Analysis
        if enable_sensor:
            sensor_result = analyze_sensor_patterns(image_input)
            results["individual_scores"]["sensor"] = sensor_result.get("score", 0.5)
            results["detailed_results"]["sensor"] = sensor_result
            results["techniques_used"].append("Sensor")
            scores.append(sensor_result.get("score", 0.5))
        
        # Calculate overall score
        if scores:
            results["overall_score"] = float(np.mean(scores))
            results["confidence"] = float(1.0 - np.std(scores) / (np.mean(scores) + 1e-8))
            results["confidence"] = float(np.clip(results["confidence"], 0, 1))
        
        # Generate recommendations
        results["recommendations"] = _generate_forensic_recommendations(results)
        
        return results
        
    except Exception as e:
        logger.error(f"Comprehensive forensic analysis failed: {e}")
        return {
            "overall_score": 0.5,
            "error": str(e),
            "techniques_used": [],
            "metadata": {"method": "comprehensive_forensic_analysis", "status": "failed"}
        }


def _generate_forensic_recommendations(results: Dict) -> list:
    """Generate recommendations based on forensic analysis results"""
    recommendations = []
    
    overall_score = results.get("overall_score", 0.5)
    individual_scores = results.get("individual_scores", {})
    
    if overall_score < 0.3:
        recommendations.append("HIGH SUSPICION: Multiple forensic indicators detected. Image likely manipulated.")
    elif overall_score < 0.5:
        recommendations.append("MODERATE SUSPICION: Some forensic inconsistencies detected. Further investigation recommended.")
    elif overall_score < 0.7:
        recommendations.append("LOW SUSPICION: Minor forensic anomalies detected. Image appears mostly authentic.")
    else:
        recommendations.append("LOW RISK: No significant forensic anomalies detected. Image appears authentic.")
    
    # Technique-specific recommendations
    if individual_scores.get("ela", 1.0) < 0.4:
        recommendations.append("ELA analysis shows strong compression artifacts - possible manipulation.")
    
    if individual_scores.get("prnu", 1.0) < 0.4:
        recommendations.append("PRNU analysis shows inconsistent noise patterns - possible manipulation.")
    
    if individual_scores.get("compression", 1.0) < 0.4:
        recommendations.append("Compression analysis shows double compression artifacts - possible manipulation.")
    
    if individual_scores.get("sensor", 1.0) < 0.4:
        recommendations.append("Sensor pattern analysis shows inconsistencies - possible manipulation or multiple sources.")
    
    return recommendations
