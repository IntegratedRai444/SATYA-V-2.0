/**
 * Job Status API Routes
 * 
 * Provides endpoints to check job status and queue statistics
 */

import { Router, Request, Response } from 'express';
import { deepfakeQueue, DeepfakeJobResult } from '../queue/deepfake-queue';
import { deepfakeWorker } from '../worker/deepfake-worker';
import { redisConnection } from '../lib/redis';
import { logger } from '../config/logger';

const router = Router();

/**
 * GET /api/v2/job/:id
 * Get the status of a specific job
 */
router.get('/job/:id', async (req: Request, res: Response) => {
  const { id } = req.params;
  const startTime = Date.now();

  try {
    logger.info(`📋 Job status requested: ${id}`);

    // Get job status from Redis
    const jobIdStr = Array.isArray(id) ? id[0] : id;
    const jobStatus = await deepfakeQueue.getJobStatus(jobIdStr);

    if (!jobStatus) {
      return res.status(404).json({
        success: false,
        error: 'JOB_NOT_FOUND',
        message: `Job ${id} not found or has expired`,
        timestamp: new Date().toISOString(),
      });
    }

    // Add additional metadata
    const response = {
      success: true,
      data: {
        jobId: id,
        ...jobStatus,
        // Add queue position if still waiting
        ...(jobStatus.status === 'waiting' && {
          queuePosition: await getQueuePosition(jobIdStr),
        }),
        // Add estimated time remaining if processing
        ...(jobStatus.status === 'processing' && {
          estimatedTimeRemaining: await getEstimatedTimeRemaining(jobIdStr),
        }),
      },
      metadata: {
        responseTime: Date.now() - startTime,
        timestamp: new Date().toISOString(),
      },
    };

    logger.info(`📊 Job status retrieved: ${id}`, {
      status: jobStatus.status,
      responseTime: Date.now() - startTime,
    });

    return res.json(response);

  } catch (error) {
    logger.error(`❌ Error getting job ${id} status:`, error);

    return res.status(500).json({
      success: false,
      error: 'INTERNAL_ERROR',
      message: 'Failed to retrieve job status',
      timestamp: new Date().toISOString(),
      ...(process.env.NODE_ENV === 'development' && {
        details: error instanceof Error ? error.message : 'Unknown error',
      }),
    });
  }
});

/**
 * GET /api/v2/jobs
 * Get all jobs (with optional filtering)
 */
router.get('/jobs', async (req: Request, res: Response) => {
  const startTime = Date.now();
  
  try {
    const {
      status,
      userId,
      type,
      limit = 50,
      offset = 0,
    } = req.query as any;

    logger.info('📋 Jobs list requested', {
      status,
      userId,
      type,
      limit,
      offset,
    });

    // Get all job keys from Redis
    const redis = await redisConnection.getInstance();
    const jobKeys = await redis.keys('job:*');
    
    // Filter and sort jobs
    let jobs: Array<{ jobId: string; status: DeepfakeJobResult & {
      userId?: string;
      type?: string;
      startedAt?: string;
      completedAt?: string;
    } }> = [];
    
    for (const key of jobKeys) {
      try {
        const jobData = await redis.get(key);
        if (jobData) {
          const jobStatus = JSON.parse(jobData) as DeepfakeJobResult & {
            userId?: string;
            type?: string;
            startedAt?: string;
            completedAt?: string;
          };
          
          // Apply filters
          if (status && jobStatus.status !== status) continue;
          if (userId && jobStatus.userId !== userId) continue;
          if (type && jobStatus.type !== type) continue;
          
          jobs.push({
            jobId: key.replace('job:', ''),
            status: jobStatus
          });
        }
      } catch (error) {
        logger.warn(`⚠️ Error parsing job data for key ${key}:`, error);
      }
    }

    // Sort by timestamp (newest first)
    jobs.sort((a, b) => {
      const aTime = new Date(a.status.completedAt || a.status.startedAt || '').getTime();
      const bTime = new Date(b.status.completedAt || b.status.startedAt || '').getTime();
      return bTime - aTime;
    });

    // Apply pagination
    const paginatedJobs = jobs.slice(offset, offset + limit);

    const response = {
      success: true,
      data: {
        jobs: paginatedJobs,
        pagination: {
          total: jobs.length,
          limit: parseInt(limit),
          offset: parseInt(offset),
          hasMore: offset + limit < jobs.length,
        },
        filters: {
          status,
          userId,
          type,
        },
      },
      metadata: {
        responseTime: Date.now() - startTime,
        timestamp: new Date().toISOString(),
      },
    };

    logger.info('📊 Jobs list retrieved', {
      totalJobs: jobs.length,
      returnedJobs: paginatedJobs.length,
      responseTime: Date.now() - startTime,
    });

    return res.json(response);

  } catch (error) {
    logger.error('❌ Error getting jobs list:', error);

    return res.status(500).json({
      success: false,
      error: 'INTERNAL_ERROR',
      message: 'Failed to retrieve jobs list',
      timestamp: new Date().toISOString(),
      ...(process.env.NODE_ENV === 'development' && {
        details: error instanceof Error ? error.message : 'Unknown error',
      }),
    });
  }
});

/**
 * GET /api/v2/queue/stats
 * Get queue and worker statistics
 */
router.get('/queue/stats', async (req: Request, res: Response) => {
  const startTime = Date.now();

  try {
    logger.info('📊 Queue stats requested');

    // Get queue statistics
    const queueStats = await deepfakeQueue.getQueueStats();
    
    // Get worker statistics
    const workerStats = await deepfakeWorker.getWorkerStats();

    // Get Redis health
    const redisHealth = await redisConnection.healthCheck();

    const response = {
      success: true,
      data: {
        queue: queueStats,
        worker: workerStats,
        redis: redisHealth,
        system: {
          uptime: process.uptime(),
          memory: process.memoryUsage(),
          nodeVersion: process.version,
          platform: process.platform,
        },
      },
      metadata: {
        responseTime: Date.now() - startTime,
        timestamp: new Date().toISOString(),
      },
    };

    logger.info('📊 Queue stats retrieved', {
      queueStats,
      workerStats,
      redisStatus: redisHealth.status,
      responseTime: Date.now() - startTime,
    });

    return res.json(response);

  } catch (error) {
    logger.error('❌ Error getting queue stats:', error);

    return res.status(500).json({
      success: false,
      error: 'INTERNAL_ERROR',
      message: 'Failed to retrieve queue statistics',
      timestamp: new Date().toISOString(),
      ...(process.env.NODE_ENV === 'development' && {
        details: error instanceof Error ? error.message : 'Unknown error',
      }),
    });
  }
});

/**
 * DELETE /api/v2/job/:id
 * Cancel a job (if not started)
 */
router.delete('/job/:id', async (req: Request, res: Response) => {
  const id = Array.isArray(req.params.id) ? req.params.id[0] : req.params.id;
  const startTime = Date.now();

  try {
    logger.info(`🗑️ Job cancellation requested: ${id}`);

    // Get current job status
    const jobStatus = await deepfakeQueue.getJobStatus(id);

    if (!jobStatus) {
      return res.status(404).json({
        success: false,
        error: 'JOB_NOT_FOUND',
        message: `Job ${id} not found`,
        timestamp: new Date().toISOString(),
      });
    }

    // Only allow cancellation if job is still waiting
    if (jobStatus.status !== 'waiting') {
      return res.status(400).json({
        success: false,
        error: 'JOB_ALREADY_STARTED',
        message: `Job ${id} cannot be cancelled - already ${jobStatus.status}`,
        timestamp: new Date().toISOString(),
      });
    }

    // Update job status to cancelled
    await deepfakeQueue.updateJobStatus(id, {
      status: 'failed',
      completedAt: new Date().toISOString(),
      error: 'Job cancelled by user request',
    });

    const response = {
      success: true,
      data: {
        jobId: id,
        status: 'cancelled',
        message: 'Job successfully cancelled',
      },
      metadata: {
        responseTime: Date.now() - startTime,
        timestamp: new Date().toISOString(),
      },
    };

    logger.info(`✅ Job ${id} cancelled successfully`);

    return res.json(response);

  } catch (error) {
    logger.error(`❌ Error cancelling job ${id}:`, error);

    return res.status(500).json({
      success: false,
      error: 'INTERNAL_ERROR',
      message: 'Failed to cancel job',
      timestamp: new Date().toISOString(),
      ...(process.env.NODE_ENV === 'development' && {
        details: error instanceof Error ? error.message : 'Unknown error',
      }),
    });
  }
});

/**
 * Helper: Get queue position for a job
 */
async function getQueuePosition(jobId: string): Promise<number | null> {
  try {
    const queue = await deepfakeQueue.getInstance();
    const waitingJobs = await queue.getWaiting();
    
    const position = waitingJobs.findIndex((job: any) => job.id === jobId);
    return position >= 0 ? position + 1 : null;
  } catch (error) {
    logger.error('❌ Error getting queue position:', error);
    return null;
  }
}

/**
 * Helper: Get estimated time remaining for processing job
 */
async function getEstimatedTimeRemaining(jobId: string): Promise<number | null> {
  try {
    const jobStatus = await deepfakeQueue.getJobStatus(jobId);
    
    if (!jobStatus || jobStatus.status !== 'processing') {
      return null;
    }

    // Simple estimation based on job type and elapsed time
    const elapsed = Date.now() - new Date(jobStatus.startedAt!).getTime();
    const avgTimes = {
      image: 30000, // 30 seconds
      video: 180000, // 3 minutes
      audio: 60000, // 1 minute
    };

    const avgTime = avgTimes[((jobStatus as any).type) as keyof typeof avgTimes] || 60000;
    const remaining = Math.max(0, avgTime - elapsed);

    return remaining;
  } catch (error) {
    logger.error('❌ Error estimating time remaining:', error);
    return null;
  }
}

export default router;
