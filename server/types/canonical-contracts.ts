/**
 * 🧠 SATYAAI CANONICAL CONTRACTS
 * 
 * Single source of truth for all API contracts
 * NO MORE DRIFT - THIS IS THE LAW
 */

import { Readable } from 'stream'; // ALIGNMENT FIX: Import Node.js types

// ===== CANONICAL REQUEST CONTRACTS =====

export interface CanonicalUploadRequest {
  file: Buffer | Readable; // ALIGNMENT FIX: Use Node.js compatible types
  media_type: 'image' | 'video' | 'audio';
}

export interface CanonicalPythonRequest {
  file: Buffer | Readable; // ALIGNMENT FIX: Use Node.js compatible types
  job_id: string;
  user_id: string;
  media_type: 'image' | 'video' | 'audio';
}

// ===== CANONICAL RESPONSE CONTRACTS =====

export interface CanonicalPythonResponse {
  success: boolean;
  media_type: string;
  fake_score: number; // 0.0-1.0
  label: 'Deepfake' | 'Authentic' | 'Unknown';
  processing_time: number; // milliseconds
  metadata: {
    model_name?: string;
    model_version?: string;
    [key: string]: unknown;
  };
  error?: string;
}

export interface CanonicalNodeResponse {
  success: boolean;
  data?: {
    id: string;
    type: 'image' | 'video' | 'audio' | 'text'; // CONTRACT SYNC: Added text type for unified endpoints
    filename: string;
    result: {
      confidence: number; // 0.0-1.0
      isAuthentic: boolean; // FIXED: Changed from is_deepfake to isAuthentic for frontend compatibility
      model_name?: string;
      model_version?: string;
      summary?: Record<string, unknown>;
    };
    timestamp: string;
    isDeepfake: boolean; // Kept for backward compatibility
    confidence: number; // Kept for backward compatibility
    status: 'completed' | 'processing' | 'failed';
  };
  error?: CanonicalError;
}

// ===== CANONICAL ERROR CONTRACT =====

export interface CanonicalError {
  code: string;
  message: string;
  details?: unknown;
  statusCode?: number;
  timestamp?: string;
  requestId?: string;
}

export interface CanonicalErrorResponse {
  success: false;
  error: CanonicalError;
}

// ===== STANDARDIZED ERROR RESPONSES =====

export const STANDARD_ERRORS = {
  // Authentication errors
  UNAUTHORIZED: {
    code: 'UNAUTHORIZED',
    message: 'Authentication required',
    statusCode: 401
  },
  FORBIDDEN: {
    code: 'FORBIDDEN',
    message: 'Access denied',
    statusCode: 403
  },
  TOKEN_EXPIRED: {
    code: 'TOKEN_EXPIRED',
    message: 'Session expired. Please log in again.',
    statusCode: 401
  },
  
  // Validation errors
  VALIDATION_ERROR: {
    code: 'VALIDATION_ERROR',
    message: 'Invalid request data',
    statusCode: 400
  },
  INVALID_FILE_TYPE: {
    code: 'INVALID_FILE_TYPE',
    message: 'Unsupported file type',
    statusCode: 400
  },
  FILE_TOO_LARGE: {
    code: 'FILE_TOO_LARGE',
    message: 'File size exceeds maximum limit',
    statusCode: 413
  },
  
  // Rate limiting
  RATE_LIMIT_EXCEEDED: {
    code: 'RATE_LIMIT_EXCEEDED',
    message: 'Too many requests. Please try again later.',
    statusCode: 429
  },
  
  // Service errors
  SERVICE_UNAVAILABLE: {
    code: 'SERVICE_UNAVAILABLE',
    message: 'Service temporarily unavailable',
    statusCode: 503
  },
  ANALYSIS_TIMEOUT: {
    code: 'ANALYSIS_TIMEOUT',
    message: 'Analysis request timed out',
    statusCode: 504
  },
  PYTHON_SERVICE_DOWN: {
    code: 'PYTHON_SERVICE_DOWN',
    message: 'AI service temporarily unavailable',
    statusCode: 503
  },
  
  // Generic errors
  INTERNAL_ERROR: {
    code: 'INTERNAL_ERROR',
    message: 'Internal server error',
    statusCode: 500
  },
  NOT_FOUND: {
    code: 'NOT_FOUND',
    message: 'Resource not found',
    statusCode: 404
  }
} as const;

// ===== CANONICAL HEADER CONTRACTS =====

export interface CanonicalHeaders {
  Authorization: string;
  'x-request-id': string; // FIXED: Use lowercase to match HTTP standards
  'x-user-id': string;
  'x-user-email': string;
}

// ===== CANONICAL TIMEOUT CONTRACTS =====

export const CANONICAL_TIMEOUTS = {
  FRONTEND_ANALYSIS: 15 * 60 * 1000, // 15 minutes - ALIGNED with backend
  NODE_BRIDGE: 15 * 60 * 1000, // 15 minutes
  PYTHON_ML: 15 * 60 * 1000, // 15 minutes
  FRONTEND_UPLOAD: 5 * 60 * 1000, // 5 minutes - ALIGNED for uploads
  FRONTEND_GET: 30 * 1000, // 30 seconds
  IMAGE_INFERENCE: 5 * 60 * 1000, // 5 minutes - ALIGNED with backend
  VIDEO_INFERENCE: 15 * 60 * 1000, // 15 minutes - ALIGNED with backend
  AUDIO_INFERENCE: 10 * 60 * 1000, // 10 minutes - ALIGNED with backend
} as const;

// ===== CANONICAL ROUTE CONTRACTS =====

export const CANONICAL_ROUTES = {
  // Frontend → Node - FIXED: Use Express parameter syntax
  FRONTEND_UPLOAD: '/api/v2/analysis/unified/:type',
  
  // Node → Python - CONTRACT SYNC: Matches unified endpoints
  PYTHON_ANALYZE: '/api/v2/analysis/unified/:media_type', // DRIFT REMOVED: Updated from /analyze to /unified
  
  // Standardized endpoints
  HISTORY: '/api/v2/analysis/history',
  RESULTS: '/api/v2/analysis/results/{id}',
  HEALTH: '/api/v2/health',
} as const;

/**
 * 🚨 CONTRACT VIOLATION DETECTION
 * 
 * These helpers detect if contracts are being violated
 */
export class ContractGuard {
  static validatePythonResponse(response: unknown): response is CanonicalPythonResponse {
    if (!response || typeof response !== 'object') return false;
    
    const r = response as Record<string, unknown>;
    return (
      typeof r.success === 'boolean' &&
      typeof r.media_type === 'string' &&
      typeof r.fake_score === 'number' &&
      typeof r.label === 'string' &&
      typeof r.processing_time === 'number'
    );
  }
  
  static validateNodeResponse(response: unknown): response is CanonicalNodeResponse {
    if (!response || typeof response !== 'object') return false;
    
    const r = response as Record<string, unknown>;
    return (
      typeof r.success === 'boolean' &&
      (r.success === false || !!(r.data && typeof r.data === 'object'))
    );
  }
  
  static validateError(error: unknown): error is CanonicalError {
    if (!error || typeof error !== 'object') return false;
    
    const e = error as Record<string, unknown>;
    return (
      typeof e.code === 'string' &&
      typeof e.message === 'string'
    );
  }
  
  static assertValidPythonResponse(response: unknown): asserts response is CanonicalPythonResponse {
    if (!this.validatePythonResponse(response)) {
      throw new Error('Contract violation: Invalid Python response format');
    }
  }
  
  static assertValidNodeResponse(response: unknown): asserts response is CanonicalNodeResponse {
    if (!response || typeof response !== 'object') {
      throw new Error('Contract violation: Response must be an object');
    }
    
    const r = response as Record<string, unknown>;
    if (typeof r.success !== 'boolean') {
      throw new Error('Contract violation: Invalid Node response format');
    }
  }
  
  static assertValidError(error: unknown): asserts error is CanonicalError {
    if (!this.validateError(error)) {
      throw new Error('Contract violation: Invalid error format');
    }
  }
}
