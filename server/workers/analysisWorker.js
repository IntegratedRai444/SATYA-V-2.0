
import { Worker } from 'bullmq';
import { getSupabaseClient } from '../lib/supabase';
import { logger } from '../config';
import axios from 'axios';
import fs from 'fs';
import path from 'path';
import { redisConnection } from '../lib/redis';

// Get Redis connection for worker
const getRedisConnection = async () => {
  try {
    const redis = await redisConnection.getInstance();
    return redis;
  } catch (error) {
    logger.error('❌ Failed to get Redis connection for worker:', error);
    throw error;
  }
};

// Create analysis worker with shared Redis connection
export const analysisWorker = new Worker(
  'analysis',
  async (job) => {
    const { taskId, fileUrl, modality, userId } = job.data;
    
    logger.info(`Processing analysis job`, {
      jobId: job.id,
      taskId,
      modality,
      userId,
    });

    const supabase = getSupabaseClient();
    
    try {
      // Step A: Update DB to processing
      await updateTaskStatus(supabase, taskId, {
        status: 'processing',
        progress: 0,
        started_at: new Date().toISOString(),
      });

      // Step B: Call Python FastAPI
      const mlResult = await callPythonMLService({
        fileUrl,
        modality,
        jobId: job.id,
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

      logger.info(`Analysis job completed successfully`, {
        jobId: job.id,
        taskId,
        confidence: mlResult.confidence,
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

      logger.error(`Analysis job failed`, {
        jobId: job.id,
        taskId,
        error: error.message,
      });

      throw error; // Re-throw for BullMQ retry logic
    }
  },
  {
    connection: getRedisConnection(),
    concurrency: parseInt(process.env.ANALYSIS_WORKER_CONCURRENCY) || 2,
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
    // Prepare update data
    const updateData = {
      ...updates,
      updated_at: new Date().toISOString(),
    };

    // If progress is specified, also update result.status
    if (updates.progress !== undefined) {
      const currentTask = await supabase
        .from('tasks')
        .select('result')
        .eq('id', taskId)
        .single();
      
      if (!currentTask.error && currentTask.data) {
        const currentResult = currentTask.data.result || {};
        const updatedResult = {
          ...currentResult,
          status: updates.status || currentResult.status || 'pending',
          progress: updates.progress,
        };
        updateData.result = updatedResult;
      }
    }

    const { error } = await supabase
      .from('tasks')
      .update(updateData)
      .eq('id', taskId);

    if (error) {
      logger.error('Failed to update task status', {
        taskId,
        error: error.message,
        updates,
      });
      throw new Error(`Database update failed: ${error.message}`);
    }
  } catch (err) {
    logger.error('Exception in updateTaskStatus', {
      taskId,
      error: err.message,
    });
    throw err;
  }
}

/**
 * Validate ML service response structure
 */
function validateMLResponse(result) {
  const required = ['prediction', 'confidence', 'details'];
  const missing = required.filter(field => !(field in result));
  
  if (missing.length > 0) {
    throw new Error(`Invalid ML response: missing required fields: ${missing.join(', ')}`);
  }
  
  // Validate prediction value
  const validPredictions = ['real', 'fake', 'inconclusive'];
  if (!validPredictions.includes(result.prediction)) {
    throw new Error(`Invalid prediction value: ${result.prediction}. Must be one of: ${validPredictions.join(', ')}`);
  }
  
  // Validate confidence
  if (typeof result.confidence !== 'number' || result.confidence < 0 || result.confidence > 100) {
    throw new Error(`Invalid confidence value: ${result.confidence}. Must be a number between 0 and 100`);
  }
  
  // Validate details
  if (!result.details || typeof result.details !== 'object') {
    throw new Error('Invalid details field: must be an object');
  }
  
  return true;
}

/**
 * Call Python FastAPI ML service
 */
async function callPythonMLService({ fileUrl, modality, jobId, onProgress }) {
  const pythonServiceUrl = process.env.PYTHON_SERVICE_URL || 'http://localhost:8000';
  
  try {
    logger.info(`Calling Python ML service`, {
      fileUrl,
      modality,
      pythonUrl: pythonServiceUrl,
    });

    const response = await axios.post(`${pythonServiceUrl}/analyze`, {
      file_url: fileUrl,
      modality: modality,
      job_id: jobId, // For tracking in Python service
    }, {
      timeout: 300000, // 5 minutes timeout
      headers: {
        'Content-Type': 'application/json',
        'X-Job-ID': jobId,
      },
    });

    if (response.status !== 200) {
      throw new Error(`Python service returned status ${response.status}: ${response.statusText}`);
    }

    const result = response.data;
    
    // Validate response structure
    if (!result || typeof result !== 'object') {
      throw new Error('Invalid response structure from Python service');
    }

    // Validate ML response format
    validateMLResponse(result);

    logger.info(`Python ML service response received`, {
      jobId,
      hasPrediction: !!result.prediction,
      confidence: result.confidence,
    });

    return result;

  } catch (error) {
    // Enhanced error handling with proper error codes
    const errorCode = classifyError(error);
    const errorMessage = formatErrorMessage(error, errorCode);
    
    logger.error(`ML service communication failed`, {
      jobId,
      errorCode,
      originalError: error.message,
      errorDetails: getErrorDetails(error)
    });

    // Throw enhanced error with code
    const enhancedError = new Error(errorMessage);
    enhancedError.code = errorCode;
    enhancedError.originalError = error;
    throw enhancedError;
  }
};

// Error classification utility
function classifyError(error) {
  if (error.code === 'ECONNREFUSED') {
    return 'ML_SERVICE_CONNECTION_REFUSED';
  }
  
  if (error.code === 'ECONNRESET') {
    return 'ML_SERVICE_CONNECTION_RESET';
  }
  
  if (error.code === 'ETIMEDOUT' || error.message?.includes('timeout')) {
    return 'ML_SERVICE_TIMEOUT';
  }
  
  if (error.code === 'ENOTFOUND' || error.message?.includes('ENOTFOUND')) {
    return 'ML_SERVICE_NOT_FOUND';
  }
  
  if (error.response) {
    if (error.response.status === 401) {
      return 'ML_SERVICE_UNAUTHORIZED';
    }
    if (error.response.status === 403) {
      return 'ML_SERVICE_FORBIDDEN';
    }
    if (error.response.status === 429) {
      return 'ML_SERVICE_RATE_LIMITED';
    }
    if (error.response.status >= 500) {
      return 'ML_SERVICE_INTERNAL_ERROR';
    }
    if (error.response.status >= 400) {
      return 'ML_SERVICE_BAD_REQUEST';
    }
  }
  
  return 'ML_SERVICE_UNKNOWN_ERROR';
}

// Error message formatting
function formatErrorMessage(error, errorCode) {
  const errorMessages = {
    'ML_SERVICE_CONNECTION_REFUSED': 'Python ML service is not running or not accessible',
    'ML_SERVICE_CONNECTION_RESET': 'Connection to Python ML service was reset',
    'ML_SERVICE_TIMEOUT': 'Python ML service request timed out',
    'ML_SERVICE_NOT_FOUND': 'Python ML service not found at specified URL',
    'ML_SERVICE_UNAUTHORIZED': 'Python ML service authentication failed',
    'ML_SERVICE_FORBIDDEN': 'Python ML service access forbidden',
    'ML_SERVICE_RATE_LIMITED': 'Python ML service rate limit exceeded',
    'ML_SERVICE_INTERNAL_ERROR': 'Python ML service internal error',
    'ML_SERVICE_BAD_REQUEST': 'Python ML service bad request',
    'ML_SERVICE_UNKNOWN_ERROR': `Failed to communicate with Python ML service: ${error.message}`
  };
  
  return errorMessages[errorCode] || errorMessages['ML_SERVICE_UNKNOWN_ERROR'];
}

// Extract error details for logging
function getErrorDetails(error) {
  const details = {
    code: error.code,
    message: error.message,
    responseStatus: error.response?.status,
    responseText: error.response?.statusText,
    responseData: error.response?.data
  };
  
  // Remove undefined values
  return Object.fromEntries(
    Object.entries(details).filter(([_, value]) => value !== undefined)
  );
}

// Worker event handlers
analysisWorker.on('completed', (job) => {
  logger.info(`Analysis worker completed job`, {
    jobId: job.id,
    taskId: job.data.taskId,
  });
});

analysisWorker.on('failed', (job, err) => {
  logger.error(`Analysis worker failed job`, {
    jobId: job.id,
    taskId: job.data.taskId,
    error: err.message,
    attemptsMade: job.attemptsMade,
  });
});

analysisWorker.on('error', (err) => {
  logger.error('Analysis worker error', {
    error: err.message,
  });
});

// Graceful shutdown - DO NOT crash the system
process.on('SIGTERM', async () => {
  logger.info('Received SIGTERM, closing analysis worker gracefully...');
  try {
    await analysisWorker.close();
    logger.info('Analysis worker closed successfully');
  } catch (error) {
    logger.error('Error closing analysis worker:', error);
  }
  // Let the process exit naturally, don't force it
});

process.on('SIGINT', async () => {
  logger.info('Received SIGINT, closing analysis worker gracefully...');
  try {
    await analysisWorker.close();
    logger.info('Analysis worker closed successfully');
  } catch (error) {
    logger.error('Error closing analysis worker:', error);
  }
  // Let the process exit naturally, don't force it
});

export default analysisWorker;
