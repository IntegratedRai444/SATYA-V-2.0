/**
 * BullMQ Queue Configuration
 * 
 * Provides queue setup for deepfake analysis jobs
 * Configured with proper retry strategies and job options
 */

import { Queue, QueueEvents } from 'bullmq';
import { redisConnection } from '../lib/redis';
import { logger } from '../config/logger';

// Job data structure for deepfake analysis
export interface DeepfakeJobData {
  fileUrl: string;
  type: 'image' | 'video' | 'audio';
  userId?: string;
  fileName?: string;
  fileSize?: number;
  originalName?: string;
  uploadedAt?: string;
}

// Job result structure
export interface DeepfakeJobResult {
  status: 'waiting' | 'processing' | 'completed' | 'failed';
  result?: {
    prediction: 'real' | 'fake';
    confidence: number;
    processingTime: number;
    analysis: unknown;
  };
  error?: string;
  startedAt?: string;
  completedAt?: string;
}

// Queue configuration
const QUEUE_NAME = 'deepfake-jobs';
const DEFAULT_JOB_OPTIONS = {
  // Retry configuration with exponential backoff
  attempts: 3,
  backoff: {
    type: 'exponential' as const,
    delay: 2000, // Start with 2 seconds
  },
  // Job timeout (2 minutes for production)
  removeOnFail: false, // Keep failed jobs for debugging
  removeOnComplete: false, // Keep completed jobs for audit
  delay: 0, // Process immediately
  // Production settings
  stalledInterval: 30 * 1000, // 30 seconds
  maxStalledCount: 1, // Only allow 1 stall
};

class DeepfakeQueue {
  private static instance: Queue<DeepfakeJobData> | null = null;
  private static queueEvents: QueueEvents | null = null;
  private static initializing = false;
  private static initPromise: Promise<void> | null = null;

  /**
   * Get singleton queue instance with proper async initialization
   */
  public static async getInstance(): Promise<Queue<DeepfakeJobData>> {
    // If already initialized, return instance
    if (this.instance) {
      return this.instance;
    }

    // If currently initializing, wait for it
    if (this.initializing && this.initPromise) {
      await this.initPromise;
      return this.instance!;
    }

    // Start initialization
    this.initializing = true;
    this.initPromise = this.initializeQueue();
    
    try {
      await this.initPromise;
      return this.instance!;
    } finally {
      this.initializing = false;
      this.initPromise = null;
    }
  }

  /**
   * Initialize queue and events
   */
  private static async initializeQueue(): Promise<void> {
    try {
      const redis = await redisConnection.getInstance();
      this.instance = new Queue<DeepfakeJobData>(QUEUE_NAME, {
        connection: redis,
        defaultJobOptions: DEFAULT_JOB_OPTIONS,
      });

      // Setup queue events for monitoring
      await this.setupQueueEvents();

      logger.info('✅ Deepfake queue initialized successfully');
    } catch (error) {
      logger.error('❌ Failed to initialize deepfake queue:', error);
      this.instance = null;
      throw error;
    }
  }

  /**
   * Setup queue event listeners
   */
  private static async setupQueueEvents(): Promise<void> {
    if (!this.instance) return;

    const redis = await redisConnection.getInstance();
    this.queueEvents = new QueueEvents(QUEUE_NAME, {
      connection: redis,
    });

    this.queueEvents.on('error', (error) => {
      logger.error('❌ Queue events error:', error);
    });

    this.queueEvents.on('waiting', ({ jobId }) => {
      logger.info(`⏳ Job ${jobId} waiting in queue`);
    });

    this.queueEvents.on('active', ({ jobId }) => {
      logger.info(`🚀 Job ${jobId} started processing`);
    });

    this.queueEvents.on('completed', ({ jobId }) => {
      logger.info(`✅ Job ${jobId} completed successfully`);
    });

    this.queueEvents.on('failed', ({ jobId, failedReason }) => {
      logger.error(`❌ Job ${jobId} failed:`, failedReason);
    });

    this.queueEvents.on('stalled', ({ jobId }) => {
      logger.warn(`⚠️ Job ${jobId} stalled`);
    });

    this.queueEvents.on('progress', ({ jobId, data }) => {
      logger.info(`📊 Job ${jobId} progress: ${data}%`);
    });
  }

  /**
   * Add a new job to the queue
   */
  public static async addJob(
    data: DeepfakeJobData,
    options?: { jobId?: string; delay?: number }
  ): Promise<{ jobId: string; status: string }> {
    try {
      // Check Redis health before proceeding
      try {
        // Use the health check method from redis module
        const healthResult = await redisConnection.healthCheck();
        if (healthResult.status !== 'connected') {
          throw new Error('Redis is not available for queue operations');
        }
      } catch (redisError) {
        throw new Error('Redis is not available for queue operations');
      }

      const queue = await this.getInstance();
      
      // Generate unique job ID if not provided
      const jobId = options?.jobId || `job_${Date.now()}_${Math.random().toString(36).substring(2, 11)}`;
      
      // Add job to queue with proper options
      const jobOptions = {
        ...DEFAULT_JOB_OPTIONS,
        jobId,
      };
      
      // Add delay only if provided
      if (options?.delay && options.delay > 0) {
        jobOptions.delay = options.delay;
      }
      
      const job = await queue.add('analyze', data, jobOptions);

      // Store initial job status in Redis immediately (with error handling)
      try {
        await this.updateJobStatus(jobId, {
          status: 'waiting',
          startedAt: new Date().toISOString(),
        });
      } catch (statusError) {
        logger.warn('Failed to store job status in Redis, but job was queued', {
          jobId,
          error: statusError instanceof Error ? statusError.message : 'Unknown error',
        });
        // Don't fail the operation, just log the warning
      }

      logger.info(`📝 Job ${jobId} added to queue for ${data.type} analysis`, {
        fileName: data.fileName,
        fileSize: data.fileSize,
        userId: data.userId,
      });

      return {
        jobId: job.id!,
        status: 'queued',
      };
    } catch (error) {
      logger.error('❌ Failed to add job to queue:', error);
      throw new Error(`Failed to queue job: ${error}`);
    }
  }

  /**
   * Update job status in Redis
   */
  public static async updateJobStatus(
    jobId: string,
    status: Partial<DeepfakeJobResult>
  ): Promise<void> {
    try {
      const redis = await redisConnection.getInstance();
      const key = `job:${jobId}`;
      
      // Get existing status
      const existing = await redis.get(key);
      const currentStatus = existing ? JSON.parse(existing) : {};
      
      // Merge with new status
      const updatedStatus = {
        ...currentStatus,
        ...status,
        updatedAt: new Date().toISOString(),
      };

      // Store in Redis with TTL (7 days = 604800 seconds)
      await (redis as any).setex(key, 604800, JSON.stringify(updatedStatus));
      
      logger.debug(`🔄 Job ${jobId} status updated:`, status);
    } catch (error) {
      logger.error(`❌ Failed to update job ${jobId} status:`, error);
    }
  }

  /**
   * Get job status from Redis
   */
  public static async getJobStatus(jobId: string): Promise<DeepfakeJobResult | null> {
    try {
      const redis = await redisConnection.getInstance();
      const key = `job:${jobId}`;
      const data = await redis.get(key);
      
      return data ? JSON.parse(data) : null;
    } catch (error) {
      logger.error(`❌ Failed to get job ${jobId} status:`, error);
      return null;
    }
  }

  /**
   * Get queue statistics
   */
  public static async getQueueStats(): Promise<{
    waiting: number;
    active: number;
    completed: number;
    failed: number;
    delayed: number;
    paused: number;
  }> {
    try {
      const queue = await this.getInstance();
      const [waiting, active, completed, failed, delayed, paused] = await Promise.all([
        queue.getWaiting(),
        queue.getActive(),
        queue.getCompleted(),
        queue.getFailed(),
        queue.getDelayed(),
        queue.isPaused(),
      ]);

      return {
        waiting: waiting.length,
        active: active.length,
        completed: completed.length,
        failed: failed.length,
        delayed: delayed.length,
        paused: paused ? 1 : 0,
      };
    } catch (error) {
      logger.error('❌ Failed to get queue stats:', error);
      throw new Error(`Failed to get queue statistics: ${error}`);
    }
  }

  /**
   * Pause queue processing
   */
  public static async pause(): Promise<void> {
    try {
      const queue = await this.getInstance();
      await queue.pause();
      logger.info('⏸️ Deepfake queue paused');
    } catch (error) {
      logger.error('❌ Failed to pause queue:', error);
      throw new Error(`Failed to pause queue: ${error}`);
    }
  }

  /**
   * Resume queue processing
   */
  public static async resume(): Promise<void> {
    try {
      const queue = await this.getInstance();
      await queue.resume();
      logger.info('▶️ Deepfake queue resumed');
    } catch (error) {
      logger.error('❌ Failed to resume queue:', error);
      throw new Error(`Failed to resume queue: ${error}`);
    }
  }

  /**
   * Clear all jobs from queue
   */
  public static async clear(): Promise<void> {
    try {
      const queue = await this.getInstance();
      await queue.drain();
      logger.info('🗑️ Deepfake queue cleared');
    } catch (error) {
      logger.error('❌ Failed to clear queue:', error);
      throw new Error(`Failed to clear queue: ${error}`);
    }
  }

  /**
   * Close queue connection
   */
  public static async close(): Promise<void> {
    try {
      if (this.queueEvents) {
        await this.queueEvents.close();
        this.queueEvents = null;
      }
      
      if (this.instance) {
        await this.instance.close();
        this.instance = null;
      }
      
      logger.info('🔌 Deepfake queue connections closed');
    } catch (error) {
      logger.error(' Failed to close queue connections:', error);
      throw new Error(`Failed to close queue: ${error}`);
    }
  }
}

export { DeepfakeQueue };

// Export queue instance for use in other modules
export const deepfakeQueue = DeepfakeQueue;

// Export default
export default DeepfakeQueue;
