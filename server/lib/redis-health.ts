import redisConnection, { Redis } from './redis';
import { logger } from '../config/logger';

export interface RedisHealthStatus {
  available: boolean;
  error?: string;
  latency?: number;
}

let redisHealthStatus: RedisHealthStatus = {
  available: false
};

/**
 * Check Redis health and connectivity using existing connection
 */
export async function checkRedisHealth(): Promise<RedisHealthStatus> {
  const startTime = Date.now();
  
  try {
    const redis = await redisConnection.getClient();
    if (!redis) {
      throw new Error('Redis client not available');
    }
    
    // Test connection with ping
    const result = await redis.ping();
    const latency = Date.now() - startTime;
    
    if (result === 'PONG') {
      redisHealthStatus = {
        available: true,
        latency
      };
      
      logger.info('Redis health check passed', {
        latency: `${latency}ms`
      });
      
      return redisHealthStatus;
    } else {
      throw new Error('Redis ping returned unexpected result');
    }
    
  } catch (error) {
    const errorMessage = error instanceof Error ? error.message : 'Unknown Redis error';
    redisHealthStatus = {
      available: false,
      error: errorMessage
    };
    
    logger.error('Redis health check failed', {
      error: errorMessage
    });
    
    return redisHealthStatus;
  }
}

/**
 * Get current Redis health status
 */
export function getRedisHealthStatus(): RedisHealthStatus {
  return redisHealthStatus;
}

/**
 * Start Redis health monitoring
 */
export function startRedisHealthMonitoring(intervalMs: number = 30000) {
  logger.info('Starting Redis health monitoring', { interval: `${intervalMs}ms` });
  
  // Initial check
  checkRedisHealth();
  
  // Periodic checks
  setInterval(checkRedisHealth, intervalMs);
}

/**
 * Reset Redis health status (called after successful connection)
 */
export function setRedisHealthy() {
  redisHealthStatus = {
    available: true
  };
  logger.info('Redis marked as healthy');
}
