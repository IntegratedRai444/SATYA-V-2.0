/**
 * Standardized error response utilities for SatyaAI backend
 * Provides consistent error format across all endpoints
 */

import { Request, Response } from 'express';

// Standard error response structure
export interface StandardErrorResponse {
  success: false;
  error: {
    code: string;
    message: string;
    details?: Record<string, unknown>;
    timestamp: string;
    requestId?: string;
    path?: string;
  };
}

// Error codes enumeration
export enum ErrorCodes {
  // Validation errors (400)
  VALIDATION_FAILED = 'VALIDATION_FAILED',
  INVALID_INPUT = 'INVALID_INPUT',
  MISSING_REQUIRED_FIELD = 'MISSING_REQUIRED_FIELD',
  FILE_TOO_LARGE = 'FILE_TOO_LARGE',
  INVALID_FILE_TYPE = 'INVALID_FILE_TYPE',
  
  // Authentication errors (401)
  UNAUTHORIZED = 'UNAUTHORIZED',
  INVALID_TOKEN = 'INVALID_TOKEN',
  TOKEN_EXPIRED = 'TOKEN_EXPIRED',
  MISSING_AUTH_HEADER = 'MISSING_AUTH_HEADER',
  
  // Authorization errors (403)
  FORBIDDEN = 'FORBIDDEN',
  INSUFFICIENT_PERMISSIONS = 'INSUFFICIENT_PERMISSIONS',
  
  // Not found errors (404)
  NOT_FOUND = 'NOT_FOUND',
  RESOURCE_NOT_FOUND = 'RESOURCE_NOT_FOUND',
  USER_NOT_FOUND = 'USER_NOT_FOUND',
  
  // Rate limiting (429)
  RATE_LIMIT_EXCEEDED = 'RATE_LIMIT_EXCEEDED',
  CONCURRENT_JOB_LIMIT_EXCEEDED = 'CONCURRENT_JOB_LIMIT_EXCEEDED',
  
  // Server errors (500)
  INTERNAL_SERVER_ERROR = 'INTERNAL_SERVER_ERROR',
  DATABASE_ERROR = 'DATABASE_ERROR',
  EXTERNAL_SERVICE_ERROR = 'EXTERNAL_SERVICE_ERROR',
  PYTHON_SERVICE_DOWN = 'PYTHON_SERVICE_DOWN',
  
  // Service unavailable (503)
  SERVICE_UNAVAILABLE = 'SERVICE_UNAVAILABLE',
  MAINTENANCE_MODE = 'MAINTENANCE_MODE'
}

// Error message templates
export const ErrorMessages = {
  [ErrorCodes.VALIDATION_FAILED]: 'Request validation failed',
  [ErrorCodes.INVALID_INPUT]: 'Invalid input provided',
  [ErrorCodes.MISSING_REQUIRED_FIELD]: 'Required field is missing',
  [ErrorCodes.FILE_TOO_LARGE]: 'File size exceeds maximum allowed limit',
  [ErrorCodes.INVALID_FILE_TYPE]: 'File type is not supported',
  
  [ErrorCodes.UNAUTHORIZED]: 'Authentication required',
  [ErrorCodes.INVALID_TOKEN]: 'Invalid authentication token',
  [ErrorCodes.TOKEN_EXPIRED]: 'Authentication token has expired',
  [ErrorCodes.MISSING_AUTH_HEADER]: 'Authorization header is required',
  
  [ErrorCodes.FORBIDDEN]: 'Access denied',
  [ErrorCodes.INSUFFICIENT_PERMISSIONS]: 'Insufficient permissions to access this resource',
  
  [ErrorCodes.NOT_FOUND]: 'Resource not found',
  [ErrorCodes.RESOURCE_NOT_FOUND]: 'Requested resource does not exist',
  [ErrorCodes.USER_NOT_FOUND]: 'User not found',
  
  [ErrorCodes.RATE_LIMIT_EXCEEDED]: 'Too many requests, please try again later',
  [ErrorCodes.CONCURRENT_JOB_LIMIT_EXCEEDED]: 'Too many active jobs, please wait for current jobs to complete',
  
  [ErrorCodes.INTERNAL_SERVER_ERROR]: 'An unexpected error occurred',
  [ErrorCodes.DATABASE_ERROR]: 'Database operation failed',
  [ErrorCodes.EXTERNAL_SERVICE_ERROR]: 'External service error',
  [ErrorCodes.PYTHON_SERVICE_DOWN]: 'AI service is temporarily unavailable',
  
  [ErrorCodes.SERVICE_UNAVAILABLE]: 'Service temporarily unavailable',
  [ErrorCodes.MAINTENANCE_MODE]: 'Service is under maintenance'
};

/**
 * Create standardized error response
 */
export function createErrorResponse(
  code: ErrorCodes,
  message?: string,
  details?: Record<string, unknown>,
  req?: Request
): StandardErrorResponse {
  return {
    success: false,
    error: {
      code,
      message: message || ErrorMessages[code] || 'Unknown error occurred',
      details,
      timestamp: new Date().toISOString(),
      requestId: req?.headers['x-request-id'] as string,
      path: req?.path
    }
  };
}

/**
 * Send standardized error response
 */
export function sendErrorResponse(
  res: Response,
  code: ErrorCodes,
  statusCode: number,
  message?: string,
  details?: Record<string, unknown>,
  req?: Request
): Response {
  const errorResponse = createErrorResponse(code, message, details, req);
  return res.status(statusCode).json(errorResponse);
}

/**
 * Common error response helpers
 */
export const ErrorHelpers = {
  // Validation errors (400)
  badRequest: (res: Response, code: ErrorCodes, message?: string, details?: Record<string, unknown>, _req?: Request) => 
    sendErrorResponse(res, code, 400, message, details, _req),
    
  // Authentication errors (401)
  unauthorized: (res: Response, code: ErrorCodes, message?: string, details?: Record<string, unknown>, _req?: Request) => 
    sendErrorResponse(res, code, 401, message, details, _req),
    
  // Authorization errors (403)
  forbidden: (res: Response, code: ErrorCodes, message?: string, details?: Record<string, unknown>, _req?: Request) => 
    sendErrorResponse(res, code, 403, message, details, _req),
    
  // Not found errors (404)
  notFound: (res: Response, code: ErrorCodes, message?: string, details?: Record<string, unknown>, _req?: Request) => 
    sendErrorResponse(res, code, 404, message, details, _req),
    
  // Rate limiting (429)
  tooManyRequests: (res: Response, code: ErrorCodes, message?: string, details?: Record<string, unknown>, _req?: Request) => 
    sendErrorResponse(res, code, 429, message, details, _req),
    
  // Server errors (500)
  internalServerError: (res: Response, code: ErrorCodes, message?: string, details?: Record<string, unknown>, _req?: Request) => 
    sendErrorResponse(res, code, 500, message, details, _req),
    
  // Service unavailable (503)
  serviceUnavailable: (res: Response, code: ErrorCodes, message?: string, details?: Record<string, unknown>, _req?: Request) => 
    sendErrorResponse(res, code, 503, message, details, _req)
};

/**
 * Convert unknown error to standardized error
 */
export function normalizeError(error: unknown): { code: ErrorCodes; message: string; details?: Record<string, unknown> } {
  if (error instanceof Error) {
    // Handle specific error types
    if (error.message.includes('validation') || error.message.includes('invalid')) {
      return { code: ErrorCodes.VALIDATION_FAILED, message: error.message };
    }
    
    if (error.message.includes('unauthorized') || error.message.includes('auth')) {
      return { code: ErrorCodes.UNAUTHORIZED, message: error.message };
    }
    
    if (error.message.includes('forbidden') || error.message.includes('permission')) {
      return { code: ErrorCodes.FORBIDDEN, message: error.message };
    }
    
    if (error.message.includes('not found')) {
      return { code: ErrorCodes.NOT_FOUND, message: error.message };
    }
    
    if (error.message.includes('rate limit')) {
      return { code: ErrorCodes.RATE_LIMIT_EXCEEDED, message: error.message };
    }
    
    if (error.message.includes('database')) {
      return { code: ErrorCodes.DATABASE_ERROR, message: error.message };
    }
    
    if (error.message.includes('python') || error.message.includes('ai service')) {
      return { code: ErrorCodes.PYTHON_SERVICE_DOWN, message: error.message };
    }
    
    // Default to internal server error
    return { 
      code: ErrorCodes.INTERNAL_SERVER_ERROR, 
      message: process.env.NODE_ENV === 'production' ? 'An unexpected error occurred' : error.message,
      details: process.env.NODE_ENV === 'development' ? { stack: error.stack } : undefined
    };
  }
  
  // Handle non-Error objects
  return { 
    code: ErrorCodes.INTERNAL_SERVER_ERROR, 
    message: 'An unexpected error occurred' 
  };
}

export default {
  ErrorCodes,
  ErrorMessages,
  createErrorResponse,
  sendErrorResponse,
  ErrorHelpers,
  normalizeError
};
