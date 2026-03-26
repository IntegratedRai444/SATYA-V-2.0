/**
 * Standardized Error Response Utility
 * Ensures consistent error format across all API endpoints
 */

export interface ErrorResponse {
  success: false;
  error: string;
  code?: string;
  message?: string;
  details?: Record<string, unknown>;
  requestId?: string;
  timestamp: string;
}

export interface SuccessResponse<T = Record<string, unknown>> {
  success: true;
  data: T;
  message?: string;
  requestId?: string;
  timestamp: string;
}

/**
 * Standard error codes for consistent API responses
 */
export const ERROR_CODES = {
  // Authentication & Authorization
  UNAUTHORIZED: 'UNAUTHORIZED',
  FORBIDDEN: 'FORBIDDEN',
  TOKEN_EXPIRED: 'TOKEN_EXPIRED',
  INVALID_TOKEN: 'INVALID_TOKEN',
  
  // Request Validation
  INVALID_REQUEST: 'INVALID_REQUEST',
  MISSING_REQUIRED_FIELD: 'MISSING_REQUIRED_FIELD',
  INVALID_FILE_TYPE: 'INVALID_FILE_TYPE',
  FILE_TOO_LARGE: 'FILE_TOO_LARGE',
  MISSING_FILE: 'MISSING_FILE',
  
  // Service Availability
  SERVICE_UNAVAILABLE: 'SERVICE_UNAVAILABLE',
  REDIS_UNAVAILABLE: 'REDIS_UNAVAILABLE',
  ML_SERVICE_DOWN: 'ML_SERVICE_DOWN',
  ML_SERVICE_TIMEOUT: 'ML_SERVICE_TIMEOUT',
  ML_SERVICE_CONNECTION_REFUSED: 'ML_SERVICE_CONNECTION_REFUSED',
  ML_SERVICE_NOT_FOUND: 'ML_SERVICE_NOT_FOUND',
  
  // Database & Storage
  DATABASE_ERROR: 'DATABASE_ERROR',
  DATABASE_CONNECTION_FAILED: 'DATABASE_CONNECTION_FAILED',
  STORAGE_ERROR: 'STORAGE_ERROR',
  
  // Processing & Analysis
  ANALYSIS_FAILED: 'ANALYSIS_FAILED',
  ANALYSIS_TIMEOUT: 'ANALYSIS_TIMEOUT',
  INVALID_ANALYSIS_RESULT: 'INVALID_ANALYSIS_RESULT',
  
  // System & Infrastructure
  INTERNAL_SERVER_ERROR: 'INTERNAL_SERVER_ERROR',
  RATE_LIMIT_EXCEEDED: 'RATE_LIMIT_EXCEEDED',
  MAINTENANCE_MODE: 'MAINTENANCE_MODE',
  
  // Generic
  UNKNOWN_ERROR: 'UNKNOWN_ERROR'
} as const;

/**
 * Create standardized error response
 */
export function createErrorResponse(
  code: string,
  message: string,
  details?: Record<string, unknown>,
  requestId?: string
): ErrorResponse {
  return {
    success: false,
    error: message,
    code,
    details,
    requestId,
    timestamp: new Date().toISOString()
  };
}

/**
 * Create standardized success response
 */
export function createSuccessResponse<T>(
  data: T,
  message?: string,
  requestId?: string
): SuccessResponse<T> {
  return {
    success: true,
    data,
    message,
    requestId,
    timestamp: new Date().toISOString()
  };
}

/**
 * Error message mappings for user-friendly responses
 */
export const ERROR_MESSAGES = {
  [ERROR_CODES.UNAUTHORIZED]: 'Authentication required',
  [ERROR_CODES.FORBIDDEN]: 'Access forbidden',
  [ERROR_CODES.TOKEN_EXPIRED]: 'Authentication token has expired',
  [ERROR_CODES.INVALID_TOKEN]: 'Invalid authentication token',
  
  [ERROR_CODES.INVALID_REQUEST]: 'Invalid request format',
  [ERROR_CODES.MISSING_REQUIRED_FIELD]: 'Missing required field',
  [ERROR_CODES.INVALID_FILE_TYPE]: 'Invalid file type',
  [ERROR_CODES.FILE_TOO_LARGE]: 'File size exceeds maximum allowed limit',
  [ERROR_CODES.MISSING_FILE]: 'No file provided',
  
  [ERROR_CODES.SERVICE_UNAVAILABLE]: 'Service temporarily unavailable',
  [ERROR_CODES.REDIS_UNAVAILABLE]: 'Analysis service temporarily unavailable - queue system down',
  [ERROR_CODES.ML_SERVICE_DOWN]: 'ML service is currently down',
  [ERROR_CODES.ML_SERVICE_TIMEOUT]: 'ML service request timed out',
  [ERROR_CODES.ML_SERVICE_CONNECTION_REFUSED]: 'ML service is not running or not accessible',
  [ERROR_CODES.ML_SERVICE_NOT_FOUND]: 'ML service not found at specified URL',
  
  [ERROR_CODES.DATABASE_ERROR]: 'Database operation failed',
  [ERROR_CODES.DATABASE_CONNECTION_FAILED]: 'Database connection failed',
  [ERROR_CODES.STORAGE_ERROR]: 'File storage operation failed',
  
  [ERROR_CODES.ANALYSIS_FAILED]: 'Analysis processing failed',
  [ERROR_CODES.ANALYSIS_TIMEOUT]: 'Analysis processing timed out',
  [ERROR_CODES.INVALID_ANALYSIS_RESULT]: 'Invalid analysis result received',
  
  [ERROR_CODES.INTERNAL_SERVER_ERROR]: 'An unexpected error occurred',
  [ERROR_CODES.RATE_LIMIT_EXCEEDED]: 'Rate limit exceeded',
  [ERROR_CODES.MAINTENANCE_MODE]: 'System is currently under maintenance',
  
  [ERROR_CODES.UNKNOWN_ERROR]: 'An unknown error occurred'
} as const;

/**
 * Get user-friendly error message for a given error code
 */
export function getErrorMessage(code: string, customMessage?: string): string {
  const codeAsKey = code as keyof typeof ERROR_MESSAGES;
  return customMessage || ERROR_MESSAGES[codeAsKey] || ERROR_MESSAGES[ERROR_CODES.UNKNOWN_ERROR];
}

/**
 * Create error response with standard message mapping
 */
export function createStandardErrorResponse(
  code: string,
  customMessage?: string,
  details?: Record<string, unknown>,
  requestId?: string
): ErrorResponse {
  const message = getErrorMessage(code, customMessage);
  return createErrorResponse(code, message, details, requestId);
}
