/**
 * Text Analysis Worker - Handles text-based analysis jobs
 * Follows same pattern as analysisWorker but for text input
 */

import { Worker } from 'bullmq';
import { getSupabaseClient } from '../lib/supabase';
import { logger } from '../config';
import axios from 'axios';
import FormData from 'form-data';

// Redis connection configuration (same as queue)
const getRedisConnection = async () => {
  try {
    const redis = await redisConnection.getInstance();
    return redis;
  } catch (error) {
    logger.error('❌ Failed to get Redis connection for text analysis worker:', error);
    throw error;
  }
};

// Create text analysis worker with shared Redis connection
export const textAnalysisWorker = new Worker(
  'analyze-text',
  async (job) => {
    const { taskId, text, modality, userId, reportCode } = job.data;
    
    logger.info(`Processing text analysis job`, {
      jobId: job.id,
      taskId,
      modality,
      userId,
      textLength: text.length,
      wordCount: text.split(/\s+/).filter(word => word.length > 0).length,
    });

    const supabase = getSupabaseClient();
    
    try {
      // Step A: Update DB to processing
      await updateTaskStatus(supabase, taskId, {
        status: 'processing',
        progress: 0,
        started_at: new Date().toISOString(),
      });

      // Step B: Call Python FastAPI for text analysis
      const mlResult = await callPythonTextAnalysisService({
        text,
        modality,
        jobId: job.id,
        taskId,
        userId,
        onProgress: (progress) => {
          // Update progress in DB
          updateTaskStatus(supabase, taskId, {
            progress: Math.min(progress, 99), // Don't set to 100 until complete
          });
          job.updateProgress(progress);
        },
      });

      // Step C: On Success
      await updateTaskStatus(supabase, taskId, {
        status: 'completed',
        progress: 100,
        result: mlResult,
        confidence_score: mlResult.confidence || 0,
        detection_details: mlResult.details || {},
        completed_at: new Date().toISOString(),
      });

      logger.info(`Text analysis job completed successfully`, {
        jobId: job.id,
        taskId,
        confidence: mlResult.confidence,
        prediction: mlResult.prediction,
      });

      return mlResult;

    } catch (error) {
      // Step D: On Failure
      await updateTaskStatus(supabase, taskId, {
        status: 'failed',
        error: {
          message: error.message,
          stack: error.stack,
          timestamp: new Date().toISOString(),
        },
        completed_at: new Date().toISOString(),
      });

      logger.error(`Text analysis job failed`, {
        jobId: job.id,
        taskId,
        error: error.message,
      });

      throw error; // Re-throw for BullMQ retry logic
    }
  },
  {
    connection: getRedisConnection(),
    concurrency: parseInt(process.env.TEXT_ANALYSIS_WORKER_CONCURRENCY) || 2,
    limiter: {
      max: 10,
      duration: 60000, // 1 minute
    },
  }
);

/**
 * Update task status in database
 */
async function updateTaskStatus(supabase, taskId, updates) {
  try {
    const { error } = await supabase
      .from('tasks')
      .update({
        ...updates,
        updated_at: new Date().toISOString(),
      })
      .eq('id', taskId);

    if (error) {
      logger.error('Failed to update task status', {
        taskId,
        error: error.message,
        updates,
      });
      throw error;
    }

    logger.debug('Task status updated', {
      taskId,
      status: updates.status,
      progress: updates.progress,
    });

  } catch (error) {
    logger.error('Database update failed', {
      taskId,
      error: error.message,
    });
    throw error;
  }
}

/**
 * Call Python FastAPI ML service for text analysis
 */
async function callPythonTextAnalysisService({ text, modality, jobId, taskId, userId, onProgress }) {
  const pythonServiceUrl = process.env.PYTHON_SERVICE_URL || 'http://localhost:8000';
  
  try {
    logger.info(`Calling Python text analysis service`, {
      textLength: text.length,
      modality,
      pythonUrl: pythonServiceUrl,
    });

    // Create form data for Python service
    const formData = new FormData();
    formData.append('text', text);
    formData.append('job_id', jobId);
    formData.append('user_id', userId || 'anonymous');

    // Update progress
    onProgress(10);

    const response = await axios.post(`${pythonServiceUrl}/api/v2/analysis/unified/text`, formData, {
      headers: {
        ...formData.getHeaders(),
        'x-user-id': userId || 'anonymous',
        'x-request-id': taskId,
        'x-job-id': jobId,
      },
      timeout: 300000, // 5 minutes timeout
    });

    // Update progress
    onProgress(80);

    if (response.status !== 200) {
      throw new Error(`Python service returned status ${response.status}: ${response.statusText}`);
    }

    const result = response.data;

    // Validate result structure
    if (!result || typeof result !== 'object') {
      throw new Error('Invalid response from Python service');
    }

    // Update progress
    onProgress(90);

    // Standardize result format
    const standardizedResult = {
      prediction: result.prediction || 'inconclusive',
      confidence: result.confidence || 0,
      details: {
        ...result.details,
        model: result.details?.model || 'roberta-base-openai-detector',
        source: 'ml',
        processing_time_seconds: result.details?.processing_time_seconds || 0,
        text_length: text.length,
        word_count: text.split(/\s+/).filter(word => word.length > 0).length,
      },
      processing_time: result.processing_time || 0,
      timestamp: new Date().toISOString(),
    };

    logger.info(`Python text analysis service responded successfully`, {
      jobId,
      prediction: standardizedResult.prediction,
      confidence: standardizedResult.confidence,
      processingTime: standardizedResult.processing_time,
    });

    // Final progress update
    onProgress(100);

    return standardizedResult;

  } catch (error) {
    logger.error('Python text analysis service call failed', {
      error: error.message,
      code: error.code,
      message: error.message,
      responseStatus: error.response?.status,
      responseText: error.response?.statusText,
      responseData: error.response?.data
    });
    
    // Handle specific error types
    if (error.code === 'ECONNREFUSED') {
      throw new Error('Python ML service is not running or not accessible');
    } else if (error.code === 'ECONNABORTED') {
      throw new Error('Python ML service request timed out');
    } else if (error.response?.status === 413) {
      throw new Error('Text too long for analysis');
    } else if (error.response?.status === 400) {
      throw new Error(`Invalid text input: ${error.response?.data?.error || 'Unknown error'}`);
    } else if (error.response?.status >= 500) {
      throw new Error('Python ML service internal error');
    } else {
      throw error; // Re-throw other errors
    }
  }
}

// Event listeners for monitoring
textAnalysisWorker.on('completed', (job) => {
  logger.info(`Text analysis worker completed job`, {
    jobId: job.id,
    taskId: job.data.taskId,
  });
});

textAnalysisWorker.on('failed', (job, err) => {
  logger.error(`Text analysis worker failed job`, {
    jobId: job.id,
    taskId: job.data.taskId,
    error: err.message,
    attemptsMade: job.attemptsMade,
  });
});

textAnalysisWorker.on('error', (err) => {
  logger.error('Text analysis worker error', {
    error: err.message,
  });
});

// Graceful shutdown handlers
process.on('SIGTERM', async () => {
  logger.info('Received SIGTERM, closing text analysis worker gracefully...');
  try {
    await textAnalysisWorker.close();
    logger.info('Text analysis worker closed successfully');
  } catch (error) {
    logger.error('Error closing text analysis worker:', error);
  }
  // Let the process exit naturally, don't force it
});

process.on('SIGINT', async () => {
  logger.info('Received SIGINT, closing text analysis worker gracefully...');
  try {
    await textAnalysisWorker.close();
    logger.info('Text analysis worker closed successfully');
  } catch (error) {
    logger.error('Error closing text analysis worker:', error);
  }
  // Let the process exit naturally, don't force it
});

export default textAnalysisWorker;
