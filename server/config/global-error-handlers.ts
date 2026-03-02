/**
 * GLOBAL PROMISE SAFETY: Single authoritative error handlers
 * 
 * Prevents duplicate handlers and ensures consistent error reporting
 * across the entire application.
 */

import logger from './logger';

// GLOBAL PROMISE SAFETY: Single handler prevents duplicate logging
process.on('unhandledRejection', (reason: unknown, promise: Promise<unknown>) => {
  logger.error('GLOBAL UNHANDLED REJECTION', {
    reason: reason instanceof Error ? reason.message : String(reason),
    stack: reason instanceof Error ? reason.stack : undefined,
    promise: promise.toString?.() || 'unknown',
    timestamp: new Date().toISOString(),
    component: 'global-error-handler'
  });
});

// GLOBAL PROMISE SAFETY: Single handler prevents duplicate logging  
process.on('uncaughtException', (error: Error) => {
  logger.error('GLOBAL UNCAUGHT EXCEPTION', {
    error: error.message,
    stack: error.stack,
    timestamp: new Date().toISOString(),
    component: 'global-error-handler'
  });
  
  // Graceful shutdown after uncaught exception
  process.exit(1);
});

export default {
  setup: () => {
    logger.info('Global error handlers initialized', {
      component: 'global-error-handler'
    });
  }
};
