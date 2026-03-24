/**
 * Analysis Queue - BullMQ with Redis
 * 
 * Handles asynchronous ML analysis jobs
 */

import Queue from 'bullmq';
import { getSupabaseClient } from '../lib/supabase';
import { logger } from '../config';
import axios from 'axios';
import { redisConnection } from '../lib/redis';

// Get Redis connection configuration
const getRedisConnection = async () => {
  try {
    const redis = await redisConnection.getInstance();
    return redis;
  } catch (error) {
    logger.error('❌ Failed to get Redis connection for queue:', error);
    throw error;
  }
};

// Create analysis queue with shared Redis connection
export const analysisQueue = new Queue('analysis', {
  connection: getRedisConnection(),
  defaultJobOptions: {
    removeOnComplete: 10, // Keep last 10 completed jobs
    removeOnFail: 50, // Keep last 50 failed jobs
    attempts: 3,
    backoff: {
      type: 'exponential',
      delay: 2000,
    },
    delay: 0,
  },
});

// Queue event handlers
analysisQueue.on('completed', (job, result) => {
  logger.info(`Analysis job completed`, {
    jobId: job.id,
    taskId: job.data.taskId,
    duration: Date.now() - job.timestamp,
  });
});

analysisQueue.on('failed', (job, err) => {
  logger.error(`Analysis job failed`, {
    jobId: job.id,
    taskId: job.data.taskId,
    error: err.message,
    attempts: job.attemptsMade,
  });
});

analysisQueue.on('stalled', (job) => {
  logger.warn(`Analysis job stalled`, {
    jobId: job.id,
    taskId: job.data.taskId,
  });
});

analysisQueue.on('progress', (job, progress) => {
  logger.debug(`Analysis job progress`, {
    jobId: job.id,
    taskId: job.data.taskId,
    progress: progress,
  });
});

// Graceful shutdown
process.on('SIGTERM', async () => {
  logger.info('Received SIGTERM, closing analysis queue...');
  await analysisQueue.close();
  process.exit(0);
});

process.on('SIGINT', async () => {
  logger.info('Received SIGINT, closing analysis queue...');
  await analysisQueue.close();
  process.exit(0);
});

export default analysisQueue;
