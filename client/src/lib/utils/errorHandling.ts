/**
 * Standardized error handling utilities for the SatyaAI frontend
 * Provides consistent error types, formatting, and handling patterns
 */

// Base error class for application errors
export class AppError extends Error {
  constructor(
    message: string,
    public code: string,
    public statusCode: number = 500,
    public details?: Record<string, unknown>
  ) {
    super(message);
    this.name = 'AppError';
  }
}

// Specific error types
export class NetworkError extends AppError {
  constructor(message: string = 'Network error occurred') {
    super(message, 'NETWORK_ERROR', 0);
    this.name = 'NetworkError';
  }
}

export class ValidationError extends AppError {
  constructor(message: string, public fieldErrors?: Record<string, string[]>) {
    super(message, 'VALIDATION_ERROR', 400, { fieldErrors });
    this.name = 'ValidationError';
  }
}

export class AuthenticationError extends AppError {
  constructor(message: string = 'Authentication failed') {
    super(message, 'AUTH_ERROR', 401);
    this.name = 'AuthenticationError';
  }
}

export class AuthorizationError extends AppError {
  constructor(message: string = 'Access denied') {
    super(message, 'AUTHORIZATION_ERROR', 403);
    this.name = 'AuthorizationError';
  }
}

export class NotFoundError extends AppError {
  constructor(message: string = 'Resource not found') {
    super(message, 'NOT_FOUND', 404);
    this.name = 'NotFoundError';
  }
}

export class TimeoutError extends AppError {
  constructor(message: string = 'Request timed out') {
    super(message, 'TIMEOUT_ERROR', 408);
    this.name = 'TimeoutError';
  }
}

export class RateLimitError extends AppError {
  constructor(message: string = 'Too many requests') {
    super(message, 'RATE_LIMIT_ERROR', 429);
    this.name = 'RateLimitError';
  }
}

export class ServerError extends AppError {
  constructor(message: string = 'Server error occurred') {
    super(message, 'SERVER_ERROR', 500);
    this.name = 'ServerError';
  }
}

// Error type guards
export const isAppError = (error: unknown): error is AppError => {
  return error instanceof AppError;
};

export const isNetworkError = (error: unknown): error is NetworkError => {
  return error instanceof NetworkError;
};

export const isValidationError = (error: unknown): error is ValidationError => {
  return error instanceof ValidationError;
};

export const isAuthenticationError = (error: unknown): error is AuthenticationError => {
  return error instanceof AuthenticationError;
};

export const isServerError = (error: unknown): error is ServerError => {
  return error instanceof ServerError;
};

// Error parsing utilities
export const parseError = (error: unknown): AppError => {
  if (isAppError(error)) {
    return error;
  }

  if (error instanceof Error) {
    // Handle common error patterns
    if (error.message.includes('Network Error') || error.message.includes('fetch')) {
      return new NetworkError(error.message);
    }
    
    if (error.message.includes('timeout')) {
      return new TimeoutError(error.message);
    }

    if (error.message.includes('401') || error.message.includes('Unauthorized')) {
      return new AuthenticationError(error.message);
    }

    if (error.message.includes('403') || error.message.includes('Forbidden')) {
      return new AuthorizationError(error.message);
    }

    if (error.message.includes('404') || error.message.includes('Not Found')) {
      return new NotFoundError(error.message);
    }

    if (error.message.includes('429') || error.message.includes('rate limit')) {
      return new RateLimitError(error.message);
    }

    if (error.message.includes('500') || error.message.includes('Server Error')) {
      return new ServerError(error.message);
    }

    // Default to generic server error
    return new ServerError(error.message);
  }

  // Handle string errors
  if (typeof error === 'string') {
    return new ServerError(error);
  }

  // Handle unknown error types
  return new ServerError('An unexpected error occurred');
};

// Error formatting utilities
export const formatErrorMessage = (error: AppError): string => {
  return error.message;
};

export const getErrorDetails = (error: AppError): Record<string, unknown> => {
  return {
    code: error.code,
    statusCode: error.statusCode,
    message: error.message,
    details: error.details,
    stack: error.stack,
  };
};

// Error handling hooks and utilities
export const handleError = (error: unknown, context?: string): AppError => {
  const parsedError = parseError(error);
  
  // Log error with context
  if (context) {
    console.error(`[${context}] ${parsedError.code}: ${parsedError.message}`, parsedError);
  } else {
    console.error(`${parsedError.code}: ${parsedError.message}`, parsedError);
  }

  return parsedError;
};

export const createErrorHandler = (context: string) => {
  return (error: unknown): AppError => handleError(error, context);
};

// Toast notification helper
export const showErrorToast = (error: AppError, toastFn: (message: string) => void) => {
  toastFn(formatErrorMessage(error));
};

export const showErrorToastWithDetails = (error: AppError, toastFn: (message: string, options?: { duration?: number }) => void) => {
  const message = formatErrorMessage(error);
  const duration = error.statusCode >= 500 ? 5000 : 3000; // Longer duration for server errors
  
  toastFn(message, { duration });
};

// React Query error handling
export const handleQueryError = (error: unknown, queryKey?: string[]): AppError => {
  const context = queryKey ? `Query: ${queryKey.join('.')}` : 'Query';
  return handleError(error, context);
};

// Form error handling
export const handleFormError = (error: unknown): AppError => {
  const parsedError = parseError(error);
  
  // If it's already a validation error, return as-is
  if (isValidationError(parsedError)) {
    return parsedError;
  }

  // Convert other errors to validation errors for forms
  if (parsedError.statusCode === 400) {
    return new ValidationError(parsedError.message);
  }

  return parsedError;
};

// Export all error types and utilities
export const ErrorTypes = {
  AppError,
  NetworkError,
  ValidationError,
  AuthenticationError,
  AuthorizationError,
  NotFoundError,
  TimeoutError,
  RateLimitError,
  ServerError,
};

export const ErrorUtils = {
  parse: parseError,
  format: formatErrorMessage,
  getDetails: getErrorDetails,
  handle: handleError,
  createHandler: createErrorHandler,
  showToast: showErrorToast,
  showToastWithDetails: showErrorToastWithDetails,
  handleQuery: handleQueryError,
  handleForm: handleFormError,
};
