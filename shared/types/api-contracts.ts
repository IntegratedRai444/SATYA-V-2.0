/**
 * 🧠 SHARED API CONTRACTS
 * 
 * Single source of truth for frontend-backend API contracts
 * Used by both client and server to ensure consistency
 */

// ===== ANALYSIS CONTRACTS =====

export interface AnalysisRequest {
  file: File | Buffer;
  type: 'image' | 'video' | 'audio' | 'text';
  options?: {
    sensitivity?: 'low' | 'medium' | 'high';
    includeDetails?: boolean;
    modelId?: string;
  };
}

export interface AnalysisResponse {
  success: boolean;
  data?: {
    id: string;
    type: 'image' | 'video' | 'audio' | 'text';
    filename: string;
    result: {
      confidence: number; // 0.0-1.0
      isAuthentic: boolean;
      model_name?: string;
      model_version?: string;
      summary?: Record<string, unknown>;
    };
    timestamp: string;
    isDeepfake: boolean; // Backward compatibility
    confidence: number; // Backward compatibility
    status: 'completed' | 'processing' | 'failed';
  };
  error?: {
    code: string;
    message: string;
    details?: unknown;
    statusCode?: number;
    timestamp?: string;
    requestId?: string;
  };
}

export interface JobStartResponse {
  success: boolean;
  data: {
    jobId: string;
    status: string;
    message: string;
  };
  requestId?: string;
}

// ===== AUTHENTICATION CONTRACTS =====

export interface AuthHeaders {
  Authorization: string;
  'x-request-id': string;
  'x-user-id': string;
  'x-user-email': string;
}

export interface AuthenticatedUser {
  id: string;
  email: string;
  role: string;
  email_verified: boolean;
  user_metadata: Record<string, unknown>;
}

// ===== ERROR CONTRACTS =====

export const STANDARD_ERRORS = {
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
  RATE_LIMIT_EXCEEDED: {
    code: 'RATE_LIMIT_EXCEEDED',
    message: 'Too many requests. Please try again later.',
    statusCode: 429
  },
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

// ===== TIMEOUT CONTRACTS =====

export const CANONICAL_TIMEOUTS = {
  FRONTEND_ANALYSIS: 15 * 60 * 1000, // 15 minutes
  NODE_BRIDGE: 15 * 60 * 1000, // 15 minutes
  PYTHON_ML: 15 * 60 * 1000, // 15 minutes
  FRONTEND_UPLOAD: 5 * 60 * 1000, // 5 minutes
  FRONTEND_GET: 30 * 1000, // 30 seconds
  IMAGE_INFERENCE: 5 * 60 * 1000, // 5 minutes
  VIDEO_INFERENCE: 15 * 60 * 1000, // 15 minutes
  AUDIO_INFERENCE: 10 * 60 * 1000, // 10 minutes
} as const;

// ===== ROUTE CONTRACTS =====

export const CANONICAL_ROUTES = {
  // Frontend → Node
  FRONTEND_UPLOAD: '/api/v2/analysis/unified/:type',
  
  // Node → Python
  PYTHON_ANALYZE: '/api/v2/analysis/unified/:media_type',
  
  // Standardized endpoints
  HISTORY: '/api/v2/analysis/history',
  RESULTS: '/api/v2/analysis/results/:id',
  HEALTH: '/api/v2/health',
} as const;

// ===== UTILITY TYPES =====

export type AnalysisStatus = 'processing' | 'completed' | 'failed';
export type MediaType = 'image' | 'video' | 'audio' | 'text';
export type ErrorType = keyof typeof STANDARD_ERRORS;

// ===== VALIDATION HELPERS =====

export const isValidMediaType = (type: string): type is MediaType => {
  return ['image', 'video', 'audio', 'text'].includes(type);
};

export const isValidAnalysisStatus = (status: string): status is AnalysisStatus => {
  return ['processing', 'completed', 'failed'].includes(status);
};

export const createErrorResponse = (
  errorType: ErrorType,
  details?: unknown,
  requestId?: string
) => ({
  success: false as const,
  error: {
    ...STANDARD_ERRORS[errorType],
    details,
    timestamp: new Date().toISOString(),
    requestId
  }
});

export const createSuccessResponse = <T>(data: T) => ({
  success: true as const,
  data
});
