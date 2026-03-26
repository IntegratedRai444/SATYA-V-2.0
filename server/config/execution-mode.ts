/**
 * Execution Mode Configuration
 * 
 * CRITICAL: This file controls the entire system execution strategy
 * 
 * DEV MODE: Direct Python execution, no Redis, fast synchronous response
 * PRODUCTION MODE: Redis queue, async job processing, scalable
 */

import { logger } from './logger';

export type ExecutionMode = 'development' | 'production';

export interface ExecutionConfig {
  mode: ExecutionMode;
  useRedis: boolean;
  useQueue: boolean;
  directPython: boolean;
  maxConcurrency: number;
  timeoutMs: number;
  retryAttempts: number;
}

/**
 * Get execution configuration based on environment
 */
export function getExecutionConfig(): ExecutionConfig {
  const nodeEnv = process.env.NODE_ENV || 'development';
  const forceMode = process.env.FORCE_EXECUTION_MODE as ExecutionMode;
  
  // Allow override via environment variable
  const mode = forceMode || nodeEnv;
  
  logger.info(`🎯 Execution Mode: ${mode.toUpperCase()}`);
  
  if (mode === 'development') {
    return {
      mode: 'development',
      useRedis: false,           // DEV: No Redis
      useQueue: false,           // DEV: No queue
      directPython: true,        // DEV: Direct Python calls
      maxConcurrency: 1,         // DEV: Single thread
      timeoutMs: 60000,          // DEV: 1 minute timeout
      retryAttempts: 1,           // DEV: No retries
    };
  }
  
  // PRODUCTION MODE
  return {
    mode: 'production',
    useRedis: true,              // PROD: Use Redis
    useQueue: true,              // PROD: Use queue
    directPython: false,         // PROD: No direct calls
    maxConcurrency: 3,          // PROD: Multiple workers
    timeoutMs: 600000,           // PROD: 10 minutes
    retryAttempts: 3,            // PROD: Retry logic
  };
}

/**
 * Check if we're in development mode
 */
export function isDevelopmentMode(): boolean {
  return getExecutionConfig().mode === 'development';
}

/**
 * Check if we're in production mode
 */
export function isProductionMode(): boolean {
  return getExecutionConfig().mode === 'production';
}

/**
 * Get appropriate timeout for current mode
 */
export function getExecutionTimeout(): number {
  return getExecutionConfig().timeoutMs;
}

/**
 * Get max concurrency for current mode
 */
export function getMaxConcurrency(): number {
  return getExecutionConfig().maxConcurrency;
}

/**
 * Execution mode validation
 */
export function validateExecutionConfig(): boolean {
  const config = getExecutionConfig();
  
  // Validate configuration consistency
  if (config.mode === 'development' && (config.useRedis || config.useQueue)) {
    logger.error('❌ Development mode cannot use Redis or queue');
    return false;
  }
  
  if (config.mode === 'production' && config.directPython) {
    logger.error('❌ Production mode cannot use direct Python calls');
    return false;
  }
  
  logger.info('✅ Execution configuration validated');
  return true;
}

// Export singleton instance
export const executionConfig = getExecutionConfig();
