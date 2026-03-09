/**
 * Standardized logging utilities for SatyaAI backend
 * Provides consistent logging format and levels across all modules
 */

import { logger as winstonLogger } from '../config/logger';

// Standardized log levels
export enum LogLevel {
  ERROR = 'error',
  WARN = 'warn',
  INFO = 'info',
  DEBUG = 'debug',
  HTTP = 'http'
}

// Standardized log context interface
export interface LogContext {
  requestId?: string;
  userId?: string;
  module?: string;
  function?: string;
  duration?: number;
  error?: Error;
  [key: string]: unknown;
}

/**
 * Standardized logger with consistent formatting
 */
export class StandardLogger {
  constructor(private module: string) {}

  /**
   * Log error with standardized format
   */
  error(message: string, context: LogContext = {}): void {
    winstonLogger.error(message, {
      module: this.module,
      ...context,
      error: context.error ? {
        message: context.error.message,
        stack: context.error.stack,
        name: context.error.name
      } : undefined
    });
  }

  /**
   * Log warning with standardized format
   */
  warn(message: string, context: LogContext = {}): void {
    winstonLogger.warn(message, {
      module: this.module,
      ...context
    });
  }

  /**
   * Log info with standardized format
   */
  info(message: string, context: LogContext = {}): void {
    winstonLogger.info(message, {
      module: this.module,
      ...context
    });
  }

  /**
   * Log debug with standardized format
   */
  debug(message: string, context: LogContext = {}): void {
    winstonLogger.debug(message, {
      module: this.module,
      ...context
    });
  }

  /**
   * Log HTTP request with standardized format
   */
  http(message: string, context: LogContext = {}): void {
    winstonLogger.http(message, {
      module: this.module,
      ...context
    });
  }

  /**
   * Log performance metrics
   */
  performance(operation: string, duration: number, context: LogContext = {}): void {
    this.info(`Performance: ${operation}`, {
      operation,
      duration,
      ...context
    });
  }

  /**
   * Log user action
   */
  userAction(action: string, userId: string, context: LogContext = {}): void {
    this.info(`User Action: ${action}`, {
      action,
      userId,
      ...context
    });
  }

  /**
   * Log system event
   */
  system(event: string, context: LogContext = {}): void {
    this.info(`System Event: ${event}`, {
      event,
      ...context
    });
  }

  /**
   * Log security event
   */
  security(event: string, context: LogContext = {}): void {
    this.warn(`Security Event: ${event}`, {
      event,
      ...context
    });
  }
}

/**
 * Create a standardized logger instance for a module
 */
export function createLogger(module: string): StandardLogger {
  return new StandardLogger(module);
}

/**
 * Performance monitoring decorator
 */
export function logPerformance(module: string, operation?: string) {
  return function (target: Record<string, unknown>, propertyName: string, descriptor: PropertyDescriptor) {
    const method = descriptor.value;
    const logger = createLogger(module);

    descriptor.value = async function (...args: unknown[]) {
      const start = Date.now();
      const operationName = operation || `${module}.${propertyName}`;
      
      try {
        const result = await method.apply(this, args);
        const duration = Date.now() - start;
        
        logger.performance(operationName, duration, {
          function: propertyName,
          args: args.length
        });
        
        return result;
      } catch (error) {
        const duration = Date.now() - start;
        
        logger.error(`Performance: ${operationName} failed`, {
          function: propertyName,
          duration,
          error: error as Error
        });
        
        throw error;
      }
    };
  };
}

/**
 * Request logging middleware helper
 */
export function logRequest(module: string) {
  const logger = createLogger(module);
  
  return (message: string, context: LogContext = {}) => {
    logger.http(message, context);
  };
}

/**
 * Error logging helper
 */
export function logError(module: string) {
  const logger = createLogger(module);
  
  return (message: string, error: Error, context: LogContext = {}) => {
    logger.error(message, { ...context, error });
  };
}

// Pre-configured loggers for common modules
export const loggers = {
  auth: createLogger('AUTH'),
  analysis: createLogger('ANALYSIS'),
  websocket: createLogger('WEBSOCKET'),
  database: createLogger('DATABASE'),
  python: createLogger('PYTHON'),
  middleware: createLogger('MIDDLEWARE'),
  routes: createLogger('ROUTES'),
  services: createLogger('SERVICES'),
  system: createLogger('SYSTEM')
};

export default {
  StandardLogger,
  createLogger,
  logPerformance,
  logRequest,
  logError,
  loggers,
  LogLevel
};
