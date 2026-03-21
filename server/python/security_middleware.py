"""
PRODUCTION SECURITY MIDDLEWARE
Comprehensive security hardening for SatyaAI API
"""

import logging
import time
import hashlib
import hmac
import jwt
import secrets
from typing import Dict, Any, Optional, List, Callable
from datetime import datetime, timedelta
from fastapi import Request, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response
import ipaddress
from collections import defaultdict, deque

logger = logging.getLogger(__name__)

class SecurityConfig:
    """PRODUCTION: Security configuration settings"""
    
    # Rate limiting
    RATE_LIMIT_REQUESTS = 100  # requests per window
    RATE_LIMIT_WINDOW = 900     # 15 minutes in seconds
    RATE_LIMIT_BURST = 10       # burst capacity
    
    # API quotas
    DAILY_QUOTA_PER_USER = 500
    HOURLY_QUOTA_PER_USER = 50
    
    # IP security
    MAX_REQUESTS_PER_IP_PER_MINUTE = 30
    SUSPICIOUS_IP_THRESHOLD = 100  # requests per hour
    
    # Token security
    JWT_ALGORITHM = "HS256"
    JWT_EXPIRY_HOURS = 24
    TOKEN_REFRESH_THRESHOLD_HOURS = 2
    
    # Request validation
    MAX_REQUEST_SIZE = 50 * 1024 * 1024  # 50MB
    MAX_HEADER_SIZE = 8192  # 8KB
    
    # Blocked patterns
    BLOCKED_USER_AGENTS = [
        "sqlmap", "nikto", "dirb", "nmap", "masscan",
        "python-requests", "curl", "wget"
    ]
    
    SUSPICIOUS_PATHS = [
        "/admin", "/config", "/env", "/.env", "/backup",
        "/database", "/logs", "/tmp", "/proc", "/sys"
    ]

class RateLimiter:
    """PRODUCTION: Advanced rate limiting with multiple windows"""
    
    def __init__(self):
        self.requests = defaultdict(lambda: deque())
        self.user_requests = defaultdict(lambda: deque())
        self.ip_requests = defaultdict(lambda: deque())
        
    def is_allowed(
        self,
        key: str,
        limit: int,
        window: int,
        current_time: Optional[float] = None
    ) -> Dict[str, Any]:
        """Check if request is allowed"""
        if current_time is None:
            current_time = time.time()
        
        request_times = self.requests[key]
        
        # Remove old requests outside window
        while request_times and request_times[0] <= current_time - window:
            request_times.popleft()
        
        # Check limit
        if len(request_times) >= limit:
            return {
                "allowed": False,
                "remaining": 0,
                "reset_time": request_times[0] + window,
                "retry_after": int(request_times[0] + window - current_time)
            }
        
        # Add current request
        request_times.append(current_time)
        
        return {
            "allowed": True,
            "remaining": max(0, limit - len(request_times)),
            "reset_time": current_time + window,
            "retry_after": 0
        }
    
    def cleanup(self, current_time: Optional[float] = None):
        """Clean up old entries"""
        if current_time is None:
            current_time = time.time()
        
        # Clean up entries older than 1 hour
        max_age = 3600
        
        keys_to_remove = []
        for key, times in self.requests.items():
            while times and times[0] <= current_time - max_age:
                times.popleft()
            if not times:
                keys_to_remove.append(key)
        
        for key in keys_to_remove:
            del self.requests[key]

class IPWhitelist:
    """PRODUCTION: IP whitelist management"""
    
    def __init__(self):
        self.whitelisted_ips = set()
        self.blacklisted_ips = set()
        self.suspicious_ips = defaultdict(int)
        
        # Load initial configuration
        self._load_ip_lists()
    
    def _load_ip_lists(self):
        """Load IP whitelist/blacklist from environment"""
        import os
        
        # Load whitelisted IPs
        whitelist_env = os.getenv("WHITELISTED_IPS", "")
        if whitelist_env:
            for ip in whitelist_env.split(","):
                try:
                    self.whitelisted_ips.add(ipaddress.ip_address(ip.strip()))
                except ValueError:
                    logger.warning(f"Invalid IP in whitelist: {ip}")
        
        # Load blacklisted IPs
        blacklist_env = os.getenv("BLACKLISTED_IPS", "")
        if blacklist_env:
            for ip in blacklist_env.split(","):
                try:
                    self.blacklisted_ips.add(ipaddress.ip_address(ip.strip()))
                except ValueError:
                    logger.warning(f"Invalid IP in blacklist: {ip}")
    
    def is_allowed(self, ip_str: str) -> Dict[str, Any]:
        """Check if IP is allowed"""
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            return {"allowed": False, "reason": "invalid_ip"}
        
        # Check blacklist first
        if ip in self.blacklisted_ips:
            return {"allowed": False, "reason": "blacklisted"}
        
        # Check whitelist (if configured)
        if self.whitelisted_ips and ip not in self.whitelisted_ips:
            return {"allowed": False, "reason": "not_whitelisted"}
        
        # Check suspicious activity
        suspicious_count = self.suspicious_ips.get(ip_str, 0)
        if suspicious_count > SecurityConfig.SUSPICIOUS_IP_THRESHOLD:
            return {"allowed": False, "reason": "suspicious_activity"}
        
        return {"allowed": True, "reason": "allowed"}
    
    def mark_suspicious(self, ip_str: str):
        """Mark IP as suspicious"""
        self.suspicious_ips[ip_str] += 1
        
        if self.suspicious_ips[ip_str] > SecurityConfig.SUSPICIOUS_IP_THRESHOLD:
            logger.warning(f"🚨 PRODUCTION: IP {ip_str} exceeded suspicious threshold - consider blacklisting")

class RequestValidator:
    """PRODUCTION: Request validation and sanitization"""
    
    @staticmethod
    def validate_request(request: Request) -> Dict[str, Any]:
        """Validate incoming request"""
        validation_result = {
            "valid": True,
            "warnings": [],
            "errors": [],
            "sanitized_headers": {}
        }
        
        # Check request size
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                size = int(content_length)
                if size > SecurityConfig.MAX_REQUEST_SIZE:
                    validation_result["errors"].append("Request too large")
                    validation_result["valid"] = False
            except ValueError:
                validation_result["warnings"].append("Invalid content-length header")
        
        # Check headers size
        total_header_size = sum(len(k) + len(v) for k, v in request.headers.items())
        if total_header_size > SecurityConfig.MAX_HEADER_SIZE:
            validation_result["errors"].append("Headers too large")
            validation_result["valid"] = False
        
        # Check for blocked user agents
        user_agent = request.headers.get("user-agent", "").lower()
        for blocked in SecurityConfig.BLOCKED_USER_AGENTS:
            if blocked in user_agent:
                validation_result["warnings"].append(f"Suspicious user agent: {blocked}")
        
        # Check for suspicious paths
        path = request.url.path.lower()
        for suspicious in SecurityConfig.SUSPICIOUS_PATHS:
            if suspicious in path:
                validation_result["warnings"].append(f"Suspicious path: {path}")
                break
        
        # Sanitize headers
        for key, value in request.headers.items():
            # Remove potentially sensitive headers from logging
            if key.lower() in ["authorization", "cookie", "x-api-key"]:
                validation_result["sanitized_headers"][key] = "[REDACTED]"
            else:
                validation_result["sanitized_headers"][key] = value
        
        return validation_result

class TokenValidator:
    """PRODUCTION: JWT token validation and management"""
    
    def __init__(self, secret_key: str):
        self.secret_key = secret_key
        self.blacklisted_tokens = set()
        
    def validate_token(self, token: str) -> Dict[str, Any]:
        """Validate JWT token"""
        try:
            # Check if token is blacklisted
            if token in self.blacklisted_tokens:
                return {"valid": False, "reason": "token_blacklisted"}
            
            # Decode token
            payload = jwt.decode(
                token,
                self.secret_key,
                algorithms=[SecurityConfig.JWT_ALGORITHM]
            )
            
            # Check expiry
            exp = payload.get("exp")
            if exp and datetime.fromtimestamp(exp) < datetime.utcnow():
                return {"valid": False, "reason": "token_expired"}
            
            # Check refresh threshold
            iat = payload.get("iat")
            if iat:
                token_age = datetime.utcnow() - datetime.fromtimestamp(iat)
                if token_age > timedelta(hours=SecurityConfig.TOKEN_REFRESH_THRESHOLD_HOURS):
                    return {
                        "valid": True,
                        "needs_refresh": True,
                        "payload": payload
                    }
            
            return {"valid": True, "payload": payload}
            
        except jwt.ExpiredSignatureError:
            return {"valid": False, "reason": "token_expired"}
        except jwt.InvalidTokenError as e:
            return {"valid": False, "reason": f"invalid_token: {str(e)}"}
        except Exception as e:
            return {"valid": False, "reason": f"validation_error: {str(e)}"}
    
    def blacklist_token(self, token: str):
        """Add token to blacklist"""
        self.blacklisted_tokens.add(token)
        
        # Cleanup old tokens (keep only recent ones)
        if len(self.blacklisted_tokens) > 1000:
            # Remove oldest tokens (simplified - in production use timestamp tracking)
            tokens_list = list(self.blacklisted_tokens)
            self.blacklisted_tokens = set(tokens_list[-500:])

class SecurityMiddleware(BaseHTTPMiddleware):
    """PRODUCTION: Comprehensive security middleware"""
    
    def __init__(self, app, secret_key: str):
        super().__init__(app)
        self.rate_limiter = RateLimiter()
        self.ip_whitelist = IPWhitelist()
        self.request_validator = RequestValidator()
        self.token_validator = TokenValidator(secret_key)
        self.security_stats = {
            "requests_blocked": 0,
            "rate_limited": 0,
            "ip_blocked": 0,
            "token_invalid": 0,
            "suspicious_detected": 0
        }
        
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request through security pipeline"""
        start_time = time.time()
        client_ip = self._get_client_ip(request)
        
        try:
            # PRODUCTION: 1. IP Security Check
            ip_check = self.ip_whitelist.is_allowed(client_ip)
            if not ip_check["allowed"]:
                self.security_stats["requests_blocked"] += 1
                if ip_check["reason"] == "suspicious_activity":
                    self.security_stats["ip_blocked"] += 1
                logger.warning(f"🚨 PRODUCTION: IP blocked {client_ip}: {ip_check['reason']}")
                raise HTTPException(status_code=403, detail="Access denied")
            
            # PRODUCTION: 2. Request Validation
            validation = self.request_validator.validate_request(request)
            if not validation["valid"]:
                self.security_stats["requests_blocked"] += 1
                logger.error(f"❌ PRODUCTION: Request validation failed: {validation['errors']}")
                raise HTTPException(status_code=400, detail="Invalid request")
            
            # Log warnings
            if validation["warnings"]:
                self.security_stats["suspicious_detected"] += 1
                logger.warning(f"⚠️ PRODUCTION: Suspicious request: {validation['warnings']}")
            
            # PRODUCTION: 3. Rate Limiting
            rate_limit_key = f"{client_ip}:{request.url.path}"
            rate_check = self.rate_limiter.is_allowed(
                rate_limit_key,
                SecurityConfig.RATE_LIMIT_REQUESTS,
                SecurityConfig.RATE_LIMIT_WINDOW
            )
            
            if not rate_check["allowed"]:
                self.security_stats["rate_limited"] += 1
                logger.warning(f"🚨 PRODUCTION: Rate limited {client_ip}: {rate_check['retry_after']}s")
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded",
                    headers={
                        "X-RateLimit-Limit": str(SecurityConfig.RATE_LIMIT_REQUESTS),
                        "X-RateLimit-Remaining": str(rate_check["remaining"]),
                        "X-RateLimit-Reset": str(rate_check["reset_time"]),
                        "Retry-After": str(rate_check["retry_after"])
                    }
                )
            
            # PRODUCTION: 4. Token Validation (if present)
            auth_header = request.headers.get("authorization")
            if auth_header:
                token = auth_header.replace("Bearer ", "")
                token_check = self.token_validator.validate_token(token)
                
                if not token_check["valid"]:
                    self.security_stats["token_invalid"] += 1
                    logger.warning(f"🚨 PRODUCTION: Invalid token: {token_check['reason']}")
                    raise HTTPException(status_code=401, detail="Invalid token")
                
                # Add token payload to request state
                request.state.user = token_check.get("payload", {})
            
            # PRODUCTION: 5. Add Security Headers
            response = await call_next(request)
            
            # Add security headers
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["X-XSS-Protection"] = "1; mode=block"
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
            response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
            response.headers["Content-Security-Policy"] = "default-src 'self'"
            
            # Add rate limit headers
            response.headers["X-RateLimit-Limit"] = str(SecurityConfig.RATE_LIMIT_REQUESTS)
            response.headers["X-RateLimit-Remaining"] = str(rate_check["remaining"])
            response.headers["X-RateLimit-Reset"] = str(rate_check["reset_time"])
            
            # Log request completion
            processing_time = time.time() - start_time
            logger.info(
                f"✅ PRODUCTION: Request processed - {request.method} {request.url.path} "
                f"from {client_ip} in {processing_time:.3f}s"
            )
            
            return response
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"❌ PRODUCTION: Security middleware error: {e}")
            raise HTTPException(status_code=500, detail="Internal security error")
        finally:
            # Cleanup old rate limit data
            self.rate_limiter.cleanup()
    
    def _get_client_ip(self, request: Request) -> str:
        """Get client IP address"""
        # Check for proxy headers
        forwarded_for = request.headers.get("x-forwarded-for")
        if forwarded_for:
            return forwarded_for.split(",")[0].strip()
        
        real_ip = request.headers.get("x-real-ip")
        if real_ip:
            return real_ip
        
        # Fallback to direct connection
        return request.client.host if request.client else "unknown"
    
    def get_security_stats(self) -> Dict[str, Any]:
        """Get security statistics"""
        return {
            "stats": self.security_stats.copy(),
            "rate_limiter_size": len(self.rate_limiter.requests),
            "blacklisted_tokens": len(self.token_validator.blacklisted_tokens),
            "suspicious_ips": len(self.ip_whitelist.suspicious_ips),
            "whitelisted_ips": len(self.ip_whitelist.whitelisted_ips),
            "blacklisted_ips": len(self.ip_whitelist.blacklisted_ips)
        }

# PRODUCTION: Security utilities
def generate_secure_token(length: int = 32) -> str:
    """Generate cryptographically secure token"""
    return secrets.token_urlsafe(length)

def hash_sensitive_data(data: str, salt: str = None) -> str:
    """Hash sensitive data with HMAC"""
    if salt is None:
        salt = secrets.token_hex(16)
    
    return hmac.new(
        salt.encode(),
        data.encode(),
        hashlib.sha256
    ).hexdigest()

def sanitize_input(input_str: str) -> str:
    """Sanitize user input"""
    if not input_str:
        return ""
    
    # Remove potentially dangerous characters
    dangerous_chars = ["<", ">", "&", '"', "'", "/", "\\", ";", ":", "(", ")", "{", "}"]
    sanitized = input_str
    
    for char in dangerous_chars:
        sanitized = sanitized.replace(char, "")
    
    return sanitized.strip()

# PRODUCTION: Initialize security middleware
def create_security_middleware(app, secret_key: str) -> SecurityMiddleware:
    """Create and return security middleware instance"""
    return SecurityMiddleware(app, secret_key)
