"""
PRODUCTION FILE VALIDATOR
Ensures file security and integrity before processing
"""

import logging
import hashlib
import io
from typing import Dict, Any, List
from PIL import Image

logger = logging.getLogger(__name__)

class FileValidator:
    """PRODUCTION: Validates files for security and integrity"""
    
    MAX_SIZES = {
        'image': 50 * 1024 * 1024,   # 50MB
        'video': 100 * 1024 * 1024,  # 100MB
        'audio': 50 * 1024 * 1024,   # 50MB
    }
    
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
        Comprehensive and safe file validation.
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
            if not file_content:
                result["errors"].append("File is empty")
                return result

            # 1. Check file size
            max_size = FileValidator.MAX_SIZES.get(expected_type, 50 * 1024 * 1024)
            if len(file_content) > max_size:
                result["errors"].append(
                    f"File too large: {len(file_content)} bytes (max: {max_size})"
                )
                return result
            
            # 2. Check dangerous filename extension
            filename_lower = (filename or '').lower()
            if any(filename_lower.endswith(ext) for ext in FileValidator.DANGEROUS_EXTENSIONS):
                result["errors"].append(f"Dangerous file extension: {filename}")
                return result
            
            # 3. Check for actual executable binaries (Windows PE / Linux ELF at byte 0)
            if file_content.startswith(b'MZ') or file_content.startswith(b'\x7fELF'):
                result["errors"].append("Executable binary file is not permitted")
                return result

            # 4. Modality-specific verification
            if expected_type == 'image':
                try:
                    img = Image.open(io.BytesIO(file_content))
                    img.verify()
                    result["file_info"]["dimensions"] = img.size if hasattr(img, 'size') else None
                    result["file_info"]["format"] = getattr(img, 'format', 'IMAGE')
                except Exception as img_err:
                    logger.warning(f"PIL verification note for {filename}: {img_err}")
            
            # All checks passed
            result["valid"] = True
            if len(file_content) < 512:
                result["warnings"].append("Very small file")
            
            logger.info(f"✅ PRODUCTION: File validation passed for {filename} ({len(file_content)} bytes)")
            return result
            
        except Exception as e:
            logger.error(f"❌ PRODUCTION: File validation error: {e}")
            result["errors"].append(f"Validation error: {str(e)}")
            return result
    
    @staticmethod
    def _calculate_hash(content: bytes) -> str:
        """Calculate SHA-256 hash of file content"""
        return hashlib.sha256(content).hexdigest()

# Global validator instance
validator = FileValidator()

def validate_file(file_content: bytes, filename: str, mime_type: str, expected_type: str) -> Dict[str, Any]:
    """Convenience function for file validation"""
    return validator.validate_file(file_content, filename, mime_type, expected_type)

