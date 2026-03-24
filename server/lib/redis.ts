/**
 * Redis Connection Module
 * 
 * Provides a singleton Redis connection using ioredis
 * Configured for production with Upstash cloud Redis support
 */

import Redis from 'ioredis';
import { logger } from '../config/logger';

// Redis configuration - supports both local and Upstash cloud Redis
const getRedisConfig = () => {
  // Check if REDIS_URL is provided (Upstash cloud Redis)
  if (process.env.REDIS_URL) {
    logger.info('🌐 Using Upstash cloud Redis with REDIS_URL');
    return {
      // Upstash cloud Redis URL format: redis://user:pass@host:port
      url: process.env.REDIS_URL,
      // TLS configuration for cloud Redis
      tls: {
        // Enable TLS for secure connections
        rejectUnauthorized: false,
        requestCert: true,
        // Additional TLS options for Upstash
        servername: 'fine-mayfly-82372.upstash.io',
      },
      // Connection settings for cloud Redis
      retryDelayOnFailover: 200,
      maxRetriesPerRequest: 5,
      lazyConnect: true,
      keepAlive: 30000,
      connectTimeout: 10000,
      commandTimeout: 5000,
      enableReadyCheck: true,
      maxLoadingTimeout: 5000,
      family: 4,
      enableOfflineQueue: true,
      healthCheckInterval: 30000,
      // Cloud-specific settings
      enableAutoPipelining: true,
    };
  } else {
    // Local Redis configuration (development)
    logger.info('🏠 Using local Redis configuration');
    return {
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
      enableReadyCheck: true,
      maxLoadingTimeout: 5000,
      family: 4,
      enableOfflineQueue: true,
      healthCheckInterval: 30000,
    };
  }
};

class RedisConnection {
  private static instance: Redis | null = null;
  private static connectionPromise: Promise<Redis> | null = null;
  private static isConnecting = false;

  /**
   * Get singleton Redis instance
   */
  public static async getInstance(): Promise<Redis> {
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
  private static async createConnection(): Promise<Redis> {
    const REDIS_CONFIG = getRedisConfig();
    
    logger.info('🔗 Connecting to Redis...', {
      type: process.env.REDIS_URL ? 'Upstash Cloud' : 'Local',
      config: {
        ...REDIS_CONFIG,
        // Hide sensitive info in logs
        url: REDIS_CONFIG.url ? '[REDACTED]' : undefined,
        password: REDIS_CONFIG.password ? '[REDACTED]' : undefined,
      }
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
      // DO NOT crash the server - Redis errors are non-fatal
    });

    redis.on('close', () => {
      logger.warn('⚠️ Redis connection closed - operations will be queued');
      // DO NOT crash the server - connection will auto-reconnect
    });

    redis.on('reconnecting', (ms: number) => {
      logger.info(`🔄 Redis reconnecting in ${ms}ms`);
      // Reconnection is automatic, no action needed
    });

    redis.on('end', () => {
      logger.info('🔚 Redis connection ended');
      // DO NOT crash the server - this is expected behavior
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
export type { Redis } from 'ioredis';

// Export default for convenience
export default RedisConnection;
