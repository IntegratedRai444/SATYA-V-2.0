/**
 * Analysis Queue - BullMQ with Redis
 * 
 * Handles asynchronous ML analysis jobs
 */

import Queue from 'bullmq';
import { getSupabaseClient } from '../lib/supabase';
import { logger } from '../config';
import axios from 'axios';

// Redis connection configuration
const redisConfig = {
  host: process.env.REDIS_HOST || 'localhost',
  port: parseInt(process.env.REDIS_PORT) || 6379,
  password: process.env.REDIS_PASSWORD || undefined,
  db: parseInt(process.env.REDIS_DB) || 0,
  retryDelayOnFailover: 100,
  maxRetriesPerRequest: 3,
  lazyConnect: true,
  keepAlive: 30000,
  connectTimeout: 10000,
  commandTimeout: 5000,
};

// Create analysis queue
export const analysisQueue = new Queue('analysis', {
  connection: redisConfig,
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
