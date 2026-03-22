/**
 * Redis Connection Module
 * 
 * Provides a singleton Redis connection using ioredis
 * Configured for production with proper error handling and logging
 */

import Redis, { Redis as RedisInstance } from 'ioredis';
import { logger } from '../config/logger';

// Redis configuration
const REDIS_CONFIG = {
  host: process.env.REDIS_HOST || '127.0.0.1',
  port: parseInt(process.env.REDIS_PORT || '6379', 10),
  password: process.env.REDIS_PASSWORD || undefined,
  db: parseInt(process.env.REDIS_DB || '0', 10),
  retryDelayOnFailover: 100,
  maxRetriesPerRequest: 3,
  lazyConnect: true,
  keepAlive: 30000,
  connectTimeout: 10000,
  commandTimeout: 5000,
  // Enable auto-reconnection
  enableReadyCheck: true,
  maxLoadingTimeout: 5000,
  // Connection pooling
  family: 4,
  // Performance settings
  enableOfflineQueue: true,
  // Health check
  healthCheckInterval: 30000,
};

class RedisConnection {
  private static instance: RedisInstance | null = null;
  private static isConnecting: boolean = false;
  private static connectionPromise: Promise<RedisInstance> | null = null;

  /**
   * Get singleton Redis instance
   */
  public static async getInstance(): Promise<RedisInstance> {
    if (this.instance) {
      return this.instance;
    }

    if (this.isConnecting && this.connectionPromise) {
      return this.connectionPromise;
    }

    this.isConnecting = true;
    this.connectionPromise = this.createConnection();

    try {
      this.instance = await this.connectionPromise;
      this.isConnecting = false;
      return this.instance;
    } catch (error) {
      this.isConnecting = false;
      this.connectionPromise = null;
      throw error;
    }
  }

  /**
   * Create new Redis connection with error handling
   */
  private static async createConnection(): Promise<RedisInstance> {
    logger.info('🔗 Connecting to Redis...', {
      host: REDIS_CONFIG.host,
      port: REDIS_CONFIG.port,
      db: REDIS_CONFIG.db,
    });

    const redis = new Redis(REDIS_CONFIG);

    // Event handlers
    redis.on('connect', () => {
      logger.info('✅ Redis connected successfully');
    });

    redis.on('ready', () => {
      logger.info('🚀 Redis ready for commands');
    });

    redis.on('error', (error: Error) => {
      logger.error('❌ Redis connection error:', error);
    });

    redis.on('close', () => {
      logger.warn('⚠️ Redis connection closed');
    });

    redis.on('reconnecting', (ms: number) => {
      logger.info(`🔄 Redis reconnecting in ${ms}ms`);
    });

    redis.on('end', () => {
      logger.info('🔚 Redis connection ended');
    });

    // Test connection
    try {
      await redis.ping();
      logger.info('✅ Redis connection verified with ping');
      return redis;
    } catch (error) {
      logger.error('❌ Redis connection failed:', error);
      redis.disconnect();
      throw new Error(`Redis connection failed: ${error}`);
    }
  }

  /**
   * Close Redis connection
   */
  public static async close(): Promise<void> {
    if (this.instance) {
      try {
        await this.instance.quit();
        logger.info('✅ Redis connection closed gracefully');
      } catch (error) {
        logger.error('❌ Error closing Redis connection:', error);
      } finally {
        this.instance = null;
        this.connectionPromise = null;
      }
    }
  }

  /**
   * Get Redis connection status
   */
  public static getStatus(): string {
    if (!this.instance) {
      return 'not_connected';
    }
    return 'connected';
  }

  /**
   * Health check for Redis
   */
  public static async healthCheck(): Promise<{ status: string; latency?: number; error?: string }> {
    try {
      const start = Date.now();
      const redis = await this.getInstance();
      const result = await redis.ping();
      const latency = Date.now() - start;
      
      return {
        status: result === 'PONG' ? 'healthy' : 'unhealthy',
        latency,
      };
    } catch (error) {
      return {
        status: 'unhealthy',
        error: error instanceof Error ? error.message : 'Unknown error',
      };
    }
  }
}

// Export singleton instance getter
export const redisConnection = RedisConnection;

// Export Redis client type for use in other modules
export type RedisClient = any;

// Export default for convenience
export default RedisConnection;
