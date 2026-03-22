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
  // Retry configuration
  attempts: 3,
  backoff: {
    type: 'exponential' as const,
    delay: 2000, // Start with 2 seconds
  },
  // Job timeout (15 minutes)
  removeOnFail: false, // We'll handle this manually
  delay: 0, // Process immediately
};

class DeepfakeQueue {
  private static instance: Queue<DeepfakeJobData> | null = null;
  private static queueEvents: QueueEvents | null = null;

  /**
   * Get singleton queue instance
   */
  public static getInstance(): Queue<DeepfakeJobData> {
    if (!this.instance) {
      this.instance = new Queue<DeepfakeJobData>(QUEUE_NAME, {
        connection: redisConnection.getInstance(),
        defaultJobOptions: DEFAULT_JOB_OPTIONS,
      });

      // Setup queue events for monitoring
      this.setupQueueEvents();

      logger.info('✅ Deepfake queue initialized successfully');
    }

    return this.instance;
  }

  /**
   * Setup queue event listeners
   */
  private static setupQueueEvents(): void {
    if (!this.instance) return;

    this.queueEvents = new QueueEvents(QUEUE_NAME, {
      connection: redisConnection.getInstance(),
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
      const queue = this.getInstance();
      
      // Generate unique job ID if not provided
      const jobId = options?.jobId || `job_${Date.now()}_${Math.random().toString(36).substring(2, 11)}`;
      
      // Add job to queue
      const job = await queue.add(data, {
        jobId,
        delay: options?.delay || 0,
        ...DEFAULT_JOB_OPTIONS,
      });

      // Store initial job status in Redis immediately
      await this.updateJobStatus(jobId, {
        status: 'waiting',
        startedAt: new Date().toISOString(),
      });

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

      // Store in Redis with TTL (7 days)
      await redis.setex(key, 604800, JSON.stringify(updatedStatus));
      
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
      const queue = this.getInstance();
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
      throw error;
    }
  }

  /**
   * Pause the queue
   */
  public static async pause(): Promise<void> {
    try {
      const queue = this.getInstance();
      await queue.pause();
      logger.info('⏸️ Deepfake queue paused');
    } catch (error) {
      logger.error('❌ Failed to pause queue:', error);
      throw error;
    }
  }

  /**
   * Resume the queue
   */
  public static async resume(): Promise<void> {
    try {
      const queue = this.getInstance();
      await queue.resume();
      logger.info('▶️ Deepfake queue resumed');
    } catch (error) {
      logger.error('❌ Failed to resume queue:', error);
      throw error;
    }
  }

  /**
   * Close the queue
   */
  public static async close(): Promise<void> {
    if (this.instance) {
      try {
        await this.instance.close();
        if (this.queueEvents) {
          await this.queueEvents.close();
        }
        logger.info('✅ Deepfake queue closed');
      } catch (error) {
        logger.error('❌ Error closing queue:', error);
      } finally {
        this.instance = null;
        this.queueEvents = null;
      }
    }
  }
}

// Export queue instance
export const deepfakeQueue = DeepfakeQueue;

// Export types
export type { DeepfakeJobData, DeepfakeJobResult };

// Export default
export default DeepfakeQueue;
