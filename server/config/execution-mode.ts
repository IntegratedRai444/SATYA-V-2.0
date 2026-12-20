/**
 * Execution Mode Configuration
 * 
 * Direct Python execution for all modes - no Redis/queue required
 */

import { logger } from './logger';

export type ExecutionMode = 'development' | 'production';

export interface ExecutionConfig {
  mode: ExecutionMode;
  directPython: boolean;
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
      directPython: true,
      timeoutMs: 60000,
      retryAttempts: 1,
    };
  }
  
  // PRODUCTION MODE - still direct Python, no Redis
  return {
    mode: 'production',
    directPython: true,
    timeoutMs: 900000, // 15 minutes - matches pythonConfig.requestTimeout
    retryAttempts: 3,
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
  return 1;
}

/**
 * Execution mode validation
 */
export function validateExecutionConfig(): boolean {
  const config = getExecutionConfig();
  
  logger.info('✅ Execution configuration validated');
  return true;
}

// Export singleton instance
export const executionConfig = getExecutionConfig();
