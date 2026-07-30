/**
 * Redis Connection Module - OPTIMIZED
 * 
 * Provides a singleton Redis connection using ioredis
 * Configured for production with Upstash cloud Redis support
 * DEV MODE: No Redis connection
 * PRODUCTION MODE: Single Redis client with retry logic
 */

import Redis from 'ioredis';
import { logger } from '../config/logger';
import { isDevelopmentMode } from '../config/execution-mode';

// Define Redis type locally to avoid import issues
type RedisType = any;

// Redis connection class - singleton pattern
class RedisConnection {
  private static instance: RedisConnection | null = null;
  private client: RedisType | null = null;
  private isConnected: boolean = false;
  private connectionPromise: Promise<RedisType> | null = null;

  private constructor() {}

  /**
   * Get Redis configuration based on execution mode
   */
  private getRedisConfig = () => {
    // DEV MODE: No Redis
    if (isDevelopmentMode()) {
      logger.info('🚀 DEV MODE: Redis disabled');
      return null;
    }

    // PRODUCTION MODE: Redis configuration
    if (process.env.REDIS_URL) {
      logger.info('🌐 Using Upstash cloud Redis with REDIS_URL');
      return {
        url: process.env.REDIS_URL,
        // TLS configuration for cloud Redis
        tls: {
          rejectUnauthorized: false,
        },
        // Optimized connection settings
        retryDelayOnFailover: 200,
        maxRetriesPerRequest: 3,
        lazyConnect: true,
        keepAlive: 30000,
        connectTimeout: 10000,
        commandTimeout: 5000,
        enableReadyCheck: false,
        maxLoadingTimeout: 5000,
        family: 4,
        enableOfflineQueue: true,
        // Upstash-specific optimizations
        enableAutoPipelining: false,
        showFriendlyErrorStack: false,
      };
    } else {
      // Local Redis configuration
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
      };
    }
  };

  /**
   * Get singleton instance
   */
  public static getInstance(): RedisConnection {
    if (!RedisConnection.instance) {
      RedisConnection.instance = new RedisConnection();
    }
    return RedisConnection.instance;
  }

  /**
   * Get Redis client
   */
  public async getClient(): Promise<RedisType | null> {
    // DEV MODE: No Redis
    if (isDevelopmentMode()) {
      logger.warn('🚀 DEV MODE: Redis not available');
      return null;
    }

    // PRODUCTION MODE: Use Redis
    if (this.client && this.isConnected) {
      return this.client;
    }

    // Connection already in progress
    if (this.connectionPromise) {
      return this.connectionPromise;
    }

    // Start connection
    this.connectionPromise = this.connect();
    return this.connectionPromise;
  }

  /**
   * Connect to Redis
   */
  private async connect(): Promise<RedisType> {
    try {
      const config = this.getRedisConfig();
      
      if (!config) {
        throw new Error('Redis configuration not available');
      }

      logger.info('🔗 Connecting to Redis...', {
        type: process.env.REDIS_URL ? 'Upstash Cloud' : 'Local',
        config: {
          ...config,
          // Hide sensitive info in logs
          url: config.url ? '[REDACTED]' : undefined,
          password: config.password ? '[REDACTED]' : undefined,
        }
      });

      // Create Redis client with type assertion
      this.client = new (Redis as any)(config);

      // Event handlers
      this.client.on('connect', () => {
        logger.info('✅ Redis connected successfully');
        this.isConnected = true;
      });

      this.client.on('ready', () => {
        logger.info('🚀 Redis ready for commands');
        this.isConnected = true;
      });

      this.client.on('error', (error: any) => {
        logger.error('❌ Redis connection error', {
          error: error.message,
          stack: error.stack,
        });
        this.isConnected = false;
      });

      this.client.on('close', () => {
        logger.warn('⚠️ Redis connection closed');
        this.isConnected = false;
      });

      this.client.on('reconnecting', () => {
        logger.info('� Redis reconnecting...');
      });

      // Test connection
      await this.client.ping();
      
      logger.info('✅ Redis connection established successfully');
      return this.client;

    } catch (error) {
      logger.error('❌ Failed to connect to Redis', {
        error: (error as Error).message,
        stack: (error as Error).stack,
      });
      
      this.isConnected = false;
      this.client = null;
      this.connectionPromise = null;
      
      throw error;
    }
  }

  /**
   * Disconnect from Redis
   */
  public async disconnect(): Promise<void> {
    if (this.client) {
      try {
        await this.client.quit();
        logger.info('✅ Redis disconnected successfully');
      } catch (error) {
        logger.warn('⚠️ Error during Redis disconnect', {
          error: (error as Error).message,
        });
      } finally {
        this.client = null;
        this.isConnected = false;
        this.connectionPromise = null;
      }
    }
  }

  /**
   * Check if Redis is connected
   */
  public isRedisConnected(): boolean {
    return this.isConnected && this.client !== null;
  }

  /**
   * Get Redis health status
   */
  public async getHealthStatus(): Promise<{
    connected: boolean;
    status: 'connected' | 'disconnected';
    latency?: number;
    error?: string;
  }> {
    try {
      if (isDevelopmentMode()) {
        return {
          connected: false,
          status: 'disconnected',
          error: 'Redis disabled in development mode',
        };
      }

      const client = await this.getClient();
      if (!client) {
        return {
          connected: false,
          status: 'disconnected',
          error: 'Redis client not available',
        };
      }

      const startTime = Date.now();
      await client.ping();
      const latency = Date.now() - startTime;

      return {
        connected: true,
        status: 'connected',
        latency,
      };
    } catch (error) {
      return {
        connected: false,
        status: 'disconnected',
        error: (error as Error).message,
      };
    }
  }

  /**
   * Helper proxy for Redis GET command
   */
  public async get(key: string): Promise<string | null> {
    const client = await this.getClient();
    if (!client) return null;
    return client.get(key);
  }

  /**
   * Helper proxy for Redis KEYS command
   */
  public async keys(pattern: string): Promise<string[]> {
    const client = await this.getClient();
    if (!client) return [];
    return client.keys(pattern);
  }

  /**
   * Alias instance method for getInstance to maintain backward compatibility
   */
  public getInstance(): RedisConnection {
    return RedisConnection.getInstance();
  }

  /**
   * Alias instance method for close to maintain backward compatibility
   */
  public async close(): Promise<void> {
    return this.disconnect();
  }

  /**
   * Alias instance method for healthCheck to maintain backward compatibility
   */
  public async healthCheck(): Promise<{
    connected: boolean;
    status: 'connected' | 'disconnected';
    latency?: number;
    error?: string;
  }> {
    return this.getHealthStatus();
  }
}

// Export singleton instance
export const redisConnection = RedisConnection.getInstance();

// Export RedisConnection class
export { RedisConnection };

// Export Redis types for use in other modules
export type { RedisType };
export type { RedisType as Redis };

// Export default for convenience
export default redisConnection;
