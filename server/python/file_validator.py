"""
PRODUCTION FILE VALIDATOR
Ensures file security and integrity before processing
"""

import logging
import hashlib
import os
from typing import Dict, Any, Optional, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)

class FileValidator:
    """PRODUCTION: Validates files for security and integrity"""
    
    # PRODUCTION: Maximum file sizes (bytes)
    MAX_SIZES = {
        'image': 10 * 1024 * 1024,  # 10MB
        'video': 100 * 1024 * 1024,  # 100MB
        'audio': 50 * 1024 * 1024,   # 50MB
    }
    
    # PRODUCTION: Allowed MIME types
    ALLOWED_MIME_TYPES = {
        'image': [
            'image/jpeg',
            'image/jpg',
            'image/png',
            'image/webp',
            'image/bmp',
            'image/tiff'
        ],
        'video': [
            'video/mp4',
            'video/avi',
            'video/mov',
            'video/wmv',
            'video/webm',
            'video/mkv'
        ],
        'audio': [
            'audio/wav',
            'audio/mp3',
            'audio/m4a',
            'audio/flac',
            'audio/ogg',
            'audio/webm'
        ]
    }
    
    # PRODUCTION: Dangerous file extensions
    DANGEROUS_EXTENSIONS = {
        '.exe', '.bat', '.cmd', '.com', '.pif', '.scr', '.vbs', '.js', '.jar',
        '.app', '.deb', '.pkg', '.dmg', '.rpm', '.msi', '.msm', '.msp',
        '.php', '.asp', '.aspx', '.jsp', '.py', '.rb', '.pl', '.sh'
    }
    
    @staticmethod
    def validate_file(
        file_content: bytes,
        filename: str,
        mime_type: str,
        expected_type: str
    ) -> Dict[str, Any]:
        """
        PRODUCTION: Comprehensive file validation
        
        Args:
            file_content: File bytes
            filename: Original filename
            mime_type: MIME type from upload
            expected_type: Expected file type (image/video/audio)
            
        Returns:
            Validation result with details
        """
        result = {
            "valid": False,
            "errors": [],
            "warnings": [],
            "file_info": {
                "size": len(file_content),
                "filename": filename,
                "mime_type": mime_type,
                "type": expected_type,
                "hash": FileValidator._calculate_hash(file_content)
            }
        }
        
        try:
            # PRODUCTION: 1. Check file size
            max_size = FileValidator.MAX_SIZES.get(expected_type, 0)
            if len(file_content) > max_size:
                result["errors"].append(
                    f"File too large: {len(file_content)} bytes (max: {max_size})"
                )
                return result
            
            # PRODUCTION: 2. Check MIME type
            allowed_types = FileValidator.ALLOWED_MIME_TYPES.get(expected_type, [])
            if mime_type not in allowed_types:
                result["errors"].append(
                    f"Invalid MIME type: {mime_type} (allowed: {allowed_types})"
                )
                return result
            
            # PRODUCTION: 3. Check filename
            filename_lower = filename.lower()
            if any(filename_lower.endswith(ext) for ext in FileValidator.DANGEROUS_EXTENSIONS):
                result["errors"].append(
                    f"Dangerous file extension: {filename}"
                )
                return result
            
            # PRODUCTION: 4. Check file signature (magic bytes)
            detected_type = FileValidator._detect_file_type(file_content)
            if detected_type != expected_type:
                result["errors"].append(
                    f"File signature mismatch: expected {expected_type}, detected {detected_type}"
                )
                return result
            
            # PRODUCTION: 5. Check for embedded threats
            threats = FileValidator._scan_for_threats(file_content)
            if threats:
                result["errors"].extend([f"Threat detected: {threat}" for threat in threats])
                return result
            
            # PRODUCTION: All checks passed
            result["valid"] = True
            result["warnings"] = FileValidator._get_warnings(file_content, expected_type)
            
            logger.info(f"✅ PRODUCTION: File validation passed for {filename}")
            return result
            
        except Exception as e:
            logger.error(f"❌ PRODUCTION: File validation failed: {e}")
            result["errors"].append(f"Validation error: {str(e)}")
            return result
    
    @staticmethod
    def _calculate_hash(content: bytes) -> str:
        """Calculate SHA-256 hash of file content"""
        return hashlib.sha256(content).hexdigest()
    
    @staticmethod
    def _detect_file_type(content: bytes) -> str:
        """Detect file type from magic bytes"""
        if not content:
            return "unknown"
        
        # Image signatures
        image_signatures = {
            b'\xFF\xD8\xFF': 'image',
            b'\x89PNG\r\n\x1a\n': 'image',
            b'RIFF': 'image',  # WEBP
            b'BM': 'image',   # BMP
            b'II*\x00': 'image',  # TIFF
            b'MM\x00*': 'image',  # TIFF
        }
        
        # Video signatures
        video_signatures = {
            b'\x00\x00\x00\x18ftypmp42': 'video',  # MP4
            b'RIFF': 'video',  # AVI
            b'\x1a\x45\xdf\xa3': 'video',  # MKV
        }
        
        # Audio signatures
        audio_signatures = {
            b'RIFF': 'audio',  # WAV
            b'ID3': 'audio',   # MP3
            b'\x00\x00\x00\x20ftypM4A': 'audio',  # M4A
            b'fLaC': 'audio',  # FLAC
            b'OggS': 'audio',  # OGG
        }
        
        # Check signatures
        for sig, file_type in image_signatures.items():
            if content.startswith(sig):
                return file_type
        
        for sig, file_type in video_signatures.items():
            if content.startswith(sig):
                return file_type
        
        for sig, file_type in audio_signatures.items():
            if content.startswith(sig):
                return file_type
        
        return "unknown"
    
    @staticmethod
    def _scan_for_threats(content: bytes) -> list:
        """PRODUCTION: Basic threat scanning"""
        threats = []
        
        # Check for suspicious patterns
        suspicious_patterns = [
            b'<script',
            b'javascript:',
            b'vbscript:',
            b'data:text/html',
            b'eval(',
            b'exec(',
            b'system(',
            b'shell_exec(',
        ]
        
        content_lower = content.lower()
        for pattern in suspicious_patterns:
            if pattern in content_lower:
                threats.append(f"Suspicious pattern: {pattern.decode()}")
        
        # Check for embedded executables
        if b'MZ' in content[:1000]:  # PE header
            threats.append("Embedded executable detected")
        
        return threats
    
    @staticmethod
    def _get_warnings(content: bytes, file_type: str) -> list:
        """Get non-critical warnings"""
        warnings = []
        
        # Check file size warnings
        size_mb = len(content) / (1024 * 1024)
        if size_mb > 50:
            warnings.append(f"Large file: {size_mb:.1f}MB")
        
        # Check for unusual file names
        if len(content) < 1024:
            warnings.append("Very small file")
        
        return warnings

# PRODUCTION: Global validator instance
validator = FileValidator()

def validate_file(file_content: bytes, filename: str, mime_type: str, expected_type: str) -> Dict[str, Any]:
    """Convenience function for file validation"""
    return validator.validate_file(file_content, filename, mime_type, expected_type)
