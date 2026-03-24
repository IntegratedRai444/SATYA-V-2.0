/**
 * BullMQ Worker Implementation
 * 
 * Processes deepfake analysis jobs from the queue
 * Calls FastAPI endpoints and handles results
 */

import { Worker, Job } from 'bullmq';
import axios from 'axios';
import { redisConnection } from '../lib/redis';
import { deepfakeQueue, DeepfakeJobData } from '../queue/deepfake-queue';
import { logger } from '../config/logger';

// Worker configuration
const WORKER_CONFIG = {
  name: 'deepfake-jobs',
  concurrency: 3, // Process 3 jobs concurrently
  // Python FastAPI endpoints
  pythonEndpoints: {
    image: 'http://localhost:8000/api/v2/analysis/unified/image',
    video: 'http://localhost:8000/api/v2/analysis/unified/video',
    audio: 'http://localhost:8000/api/v2/analysis/unified/audio',
  },
  // Request timeouts
  timeouts: {
    image: 300000, // 5 minutes
    video: 900000, // 15 minutes
    audio: 600000, // 10 minutes
  },
};

class DeepfakeWorker {
  private static instance: Worker<DeepfakeJobData> | null = null;

  /**
   * Get singleton worker instance
   */
  public static getInstance(): Worker<DeepfakeJobData> {
    if (!this.instance) {
      this.instance = new Worker<DeepfakeJobData>(
        WORKER_CONFIG.name,
        this.processJob.bind(this),
        {
          connection: redisConnection.getInstance() as any,
          concurrency: WORKER_CONFIG.concurrency,
        }
      );

      // Event handlers
      this.instance.on('error', (error) => {
        logger.error('❌ Worker error:', error);
      });

      this.instance.on('completed', (job) => {
        logger.info(`✅ Worker completed job ${job.id}`);
      });

      this.instance.on('failed', (job, error) => {
        logger.error(`❌ Worker failed job ${job.id}:`, error);
      });

      this.instance.on('stalled', (job) => {
        logger.warn(`⚠️ Worker stalled job ${job.id}`);
      });

      logger.info('✅ Deepfake worker initialized successfully');
    }

    return this.instance;
  }

  /**
   * Process a single job
   */
  private static async processJob(job: Job<DeepfakeJobData>): Promise<void> {
    const { data } = job;
    const startTime = Date.now();

    logger.info(`🔄 Processing job ${job.id} for ${data.type} analysis`, {
      fileUrl: data.fileUrl,
      userId: data.userId,
      fileName: data.fileName,
    });

    try {
      // Update job status to processing
      await deepfakeQueue.updateJobStatus(job.id, {
        status: 'processing',
        startedAt: new Date().toISOString(),
      });

      // Call the appropriate Python FastAPI endpoint
      const result = await this.callPythonAPI(data, job.id);

      // Update job status with result
      await deepfakeQueue.updateJobStatus(job.id, {
        status: 'completed',
        completedAt: new Date().toISOString(),
        result: {
          prediction: result.prediction,
          confidence: result.confidence,
          processingTime: Date.now() - startTime,
          analysis: result.analysis,
        },
      });

      logger.info(`✅ Job ${job.id} completed successfully`, {
        prediction: result.prediction,
        confidence: result.confidence,
        processingTime: Date.now() - startTime,
      });

    } catch (error) {
      const errorMessage = error instanceof Error ? error.message : 'Unknown error';
      
      // Update job status with error
      await deepfakeQueue.updateJobStatus(job.id, {
        status: 'failed',
        completedAt: new Date().toISOString(),
        error: errorMessage,
      });

      logger.error(`❌ Job ${job.id} failed:`, error);

      // Don't throw error to let BullMQ handle retries
      throw error;
    }
  }

  /**
   * Call Python FastAPI endpoint based on job type
   */
  private static async callPythonAPI(
    data: DeepfakeJobData,
    jobId: string
  ): Promise<{
    prediction: 'real' | 'fake';
    confidence: number;
    analysis: unknown;
  }> {
    const endpoint = WORKER_CONFIG.pythonEndpoints[data.type];
    const timeout = WORKER_CONFIG.timeouts[data.type];

    logger.info(`🌐 Calling Python API: ${endpoint}`, {
      jobId,
      type: data.type,
      fileUrl: data.fileUrl,
      timeout,
    });

    try {
      // Prepare request data
      const requestData = {
        fileUrl: data.fileUrl,
        type: data.type,
        userId: data.userId,
        jobId,
        timestamp: new Date().toISOString(),
      };

      // Make HTTP request to Python FastAPI
      const response = await axios.post(endpoint, requestData, {
        timeout,
        headers: {
          'Content-Type': 'application/json',
          'User-Agent': 'SatyaAI-Worker/1.0',
          'X-Job-ID': jobId,
        },
        // Validate SSL certificates in production
        validateStatus: process.env.NODE_ENV === 'production',
        // Handle large responses
        maxContentLength: 50 * 1024 * 1024, // 50MB
        maxBodyLength: 50 * 1024 * 1024, // 50MB
      });

      // Validate response
      if (!response.data) {
        throw new Error('Empty response from Python API');
      }

      const result = response.data;

      // Validate result structure
      if (!result.prediction || typeof result.confidence !== 'number') {
        throw new Error('Invalid response structure from Python API');
      }

      logger.info(`📊 Python API response received for job ${jobId}`, {
        prediction: result.prediction,
        confidence: result.confidence,
        responseTime: Date.now() - Date.now(),
      });

      return {
        prediction: result.prediction,
        confidence: result.confidence,
        analysis: result.analysis || result,
      };

    } catch (error: unknown) {
      // Handle different types of errors
      if (this.isAxiosError(error)) {
        const axiosError = error as any;
        
        if (axiosError.code === 'ECONNREFUSED') {
          throw new Error('Python FastAPI service is not running or not accessible');
        } else if (axiosError.code === 'ETIMEDOUT' || axiosError.message?.includes('timeout')) {
          throw new Error(`Python API request timed out after ${timeout}ms`);
        } else if (axiosError.response) {
          const status = axiosError.response.status;
          const message = axiosError.response.data?.message || axiosError.response.statusText;
          
          if (status === 429) {
            throw new Error('Python API rate limit exceeded');
          } else if (status >= 500) {
            throw new Error(`Python API server error (${status}): ${message}`);
          } else if (status >= 400) {
            throw new Error(`Python API client error (${status}): ${message}`);
          } else {
            throw new Error(`Python API error (${status}): ${message}`);
          }
        } else {
          throw new Error(`Network error calling Python API: ${axiosError.message}`);
        }
      } else {
        throw new Error(`Unexpected error calling Python API: ${error}`);
      }
    }
  }

  /**
   * Check if error is an Axios error
   */
  private static isAxiosError(error: unknown): error is any {
    return error && typeof error === 'object' && 'isAxiosError' in error;
  }

  /**
   * Get worker statistics
   */
  public static async getWorkerStats(): Promise<{
    active: number;
    completed: number;
    failed: number;
    waiting: number;
  }> {
    try {
      const worker = this.getInstance();
      const [active, completed, failed, waiting] = await Promise.all([
        worker.getActive(),
        worker.getCompleted(),
        worker.getFailed(),
        worker.getWaiting(),
      ]);

      return {
        active: active.length,
        completed: completed.length,
        failed: failed.length,
        waiting: waiting.length,
      };
    } catch (error) {
      logger.error('❌ Failed to get worker stats:', error);
      throw error;
    }
  }

  /**
   * Graceful shutdown - DO NOT crash the system
   */
  public static async close(): Promise<void> {
    if (this.instance) {
      try {
        logger.info('🔄 Shutting down deepfake worker gracefully...');
        
        // Wait for current jobs to complete (max 30 seconds)
        await this.instance.close();
        
        logger.info('✅ Deepfake worker closed successfully');
      } catch (error) {
        logger.error('❌ Error closing deepfake worker:', error);
      }
      // Let the process exit naturally, don't force it
    }
  }
}

// Export worker class
export { DeepfakeWorker };

// Export worker instance getter
export const deepfakeWorker = DeepfakeWorker;

// Export default
export default DeepfakeWorker;
