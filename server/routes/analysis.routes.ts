/**
 * Optimized Analysis Routes with Execution Mode Support
 * 
 * DEV MODE: Direct Python execution, no Redis, fast synchronous response
 * PRODUCTION MODE: Redis queue, async job processing, scalable
 */

import { Router, Request, Response } from 'express';
import multer, { FileFilterCallback } from 'multer';
import { insertTask, getTask } from '../lib/supabase';
import { pythonBridge } from '../services/python-http-bridge';
import { randomUUID } from 'crypto';
import { authenticateToken } from '../middleware/auth.middleware';
import { requestIdMiddleware } from '../middleware/request-id';
import { analysisRateLimit } from '../middleware/rate-limiter';
import { logger } from '../config/logger';
import { getExecutionConfig, isDevelopmentMode, isProductionMode } from '../config/execution-mode';

// Type definitions
type AnalysisModality = 'image' | 'video' | 'audio' | 'text';

interface FileWithBuffer {
  fieldname: string;
  originalname: string;
  encoding: string;
  mimetype: string;
  size: number;
  destination: string;
  filename: string;
  path: string;
  buffer: Buffer;
}

// Constants
const MAX_FILE_SIZE = 100 * 1024 * 1024; // 100MB
const MAX_VIDEO_SIZE = 50 * 1024 * 1024; // 50MB for videos

// DEV MODE: Simplified MIME types for faster processing
const DEV_ALLOWED_MIME_TYPES = {
  image: ['image/jpeg', 'image/png', 'image/webp'],
  video: ['video/mp4', 'video/webm'],
  audio: ['audio/mpeg', 'audio/wav', 'audio/ogg', 'audio/webm', 'audio/mp3', 'audio/x-wav'],
  text: ['text/plain', 'application/json'],
};

// PRODUCTION MODE: Full MIME types
const PROD_ALLOWED_MIME_TYPES = {
  image: ['image/jpeg', 'image/png', 'image/webp', 'image/gif'],
  video: ['video/mp4', 'video/webm', 'video/quicktime', 'video/x-msvideo'],
  audio: ['audio/mpeg', 'audio/wav', 'audio/ogg', 'audio/webm', 'audio/mp3', 'audio/x-wav'],
  text: ['text/plain', 'text/csv', 'application/json'],
};

// Create router
const router = Router();

// Apply middleware
router.use(requestIdMiddleware);
router.use(analysisRateLimit);

// Get appropriate MIME types based on execution mode
const getAllowedMimeTypes = () => {
  return isDevelopmentMode() ? DEV_ALLOWED_MIME_TYPES : PROD_ALLOWED_MIME_TYPES;
};

// File filter for multer
const fileFilter = (req: Request, file: FileWithBuffer, cb: FileFilterCallback) => {
  const allowedTypes = Object.values(getAllowedMimeTypes()).flat();
  if (allowedTypes.includes(file.mimetype)) {
    cb(null, true);
  } else {
    cb(new Error(`File type ${file.mimetype} is not allowed`));
  }
};

// Multer configuration - optimized for DEV mode
const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: isDevelopmentMode() ? 10 * 1024 * 1024 : MAX_FILE_SIZE, // 10MB in DEV
  },
  fileFilter,
});

// Valid analysis types
const VALID_ANALYSIS_TYPES = ['image', 'video', 'audio', 'text'] as const;

// Error response helper
const createErrorResponse = (error: string, requestId: string, details?: any) => ({
  success: false,
  error,
  requestId,
  ...(details && { details }),
});

// Success response helper
const createSuccessResponse = (data: any, message: string, requestId: string) => ({
  success: true,
  data,
  message,
  requestId,
});

/**
 * 🚀 OPTIMIZED: Direct Python execution for DEV mode
 */
async function executeDirectPythonAnalysis(
  type: AnalysisModality,
  file: FileWithBuffer,
  correlationId: string
): Promise<any> {
  const startTime = Date.now();
  
  try {
    logger.info(`🚀 DEV MODE: Direct Python execution for ${type}`, {
      requestId: correlationId,
      fileName: file.originalname,
      fileSize: file.size,
    });

    // Prepare optimized request for DEV mode
    const pythonRequest = {
      file: {
        name: file.originalname,
        type: file.mimetype,
        content: file.buffer.toString('base64'),
      },
      optimize_for_speed: true, // DEV mode optimization
      max_resolution: isDevelopmentMode() ? 512 : undefined, // Limit resolution in DEV
      request_id: correlationId,
    };

    // Call Python service directly
    const pythonResponse = await pythonBridge.post(`/api/v2/analysis/unified/${type}`, pythonRequest);
    
    const executionTime = Date.now() - startTime;
    logger.info(`✅ DEV MODE: Python execution completed in ${executionTime}ms`, {
      requestId: correlationId,
      executionTime,
    });

    return pythonResponse;
  } catch (error) {
    const executionTime = Date.now() - startTime;
    logger.error(`❌ DEV MODE: Python execution failed after ${executionTime}ms`, {
      requestId: correlationId,
      error: (error as Error).message,
      executionTime,
    });
    throw error;
  }
}

/**
 * 🔄 PRODUCTION: Queue-based execution
 */
async function executeQueuedAnalysis(
  type: AnalysisModality,
  file: FileWithBuffer,
  userId: string,
  correlationId: string
): Promise<{ jobId: string }> {
  try {
    logger.info(`🔄 PRODUCTION MODE: Queue-based execution for ${type}`, {
      requestId: correlationId,
      userId,
      fileName: file.originalname,
    });

    // Create task record
    const job = await insertTask(userId, {
      type: 'analysis',
      modality: type,
      file_name: file.originalname,
      file_type: file.mimetype,
      file_size: file.size,
      metadata: {
        originalName: file.originalname,
        mimeType: file.mimetype,
        fileSize: file.size,
        requestId: correlationId,
      },
    });

    if (!job?.id) {
      throw new Error('Task creation succeeded but no valid job ID returned');
    }

    logger.info(`✅ PRODUCTION MODE: Job queued successfully`, {
      requestId: correlationId,
      jobId: job.id,
      userId,
    });

    return { jobId: job.id };
  } catch (error) {
    logger.error(`❌ PRODUCTION MODE: Job creation failed`, {
      requestId: correlationId,
      error: (error as Error).message,
    });
    throw error;
  }
}

/**
 * 🎯 MAIN ANALYSIS ENDPOINT - Execution Mode Aware
 */
router.post(
  '/analysis/:type',
  authenticateToken,
  upload.single('file'),
  async (req: Request, res: Response) => {
    const correlationId = (req.headers['x-request-id'] as string) || randomUUID();
    const userId = (req as any).user?.id;
    const type = req.params.type as AnalysisModality;
    const file = req.file as FileWithBuffer;

    try {
      // Validate file
      if (!file) {
        return res.status(400).json(
          createErrorResponse('No file provided', correlationId)
        );
      }

      // Validate type
      if (!VALID_ANALYSIS_TYPES.includes(type)) {
        return res.status(400).json(
          createErrorResponse(`Invalid analysis type: ${type}`, correlationId)
        );
      }

      // Validate file type with execution mode awareness
      const allowedTypes = getAllowedMimeTypes();
      const validTypes = allowedTypes[type] || [];
      
      if (!validTypes.includes(file.mimetype)) {
        return res.status(400).json(
          createErrorResponse(
            `Invalid file type: ${file.mimetype}. Allowed types for ${type}: ${validTypes.join(', ')}`,
            correlationId,
            { providedType: file.mimetype, allowedTypes: validTypes }
          )
        );
      }

      // Validate file size - smaller limits in DEV mode
      const maxFileSize = isDevelopmentMode() 
        ? 10 * 1024 * 1024 // 10MB in DEV
        : (type === 'video' ? MAX_VIDEO_SIZE : MAX_FILE_SIZE);
      
      if (file.size > maxFileSize) {
        return res.status(413).json(
          createErrorResponse(
            `File too large. Max size: ${maxFileSize / (1024 * 1024)}MB`,
            correlationId,
            { size: file.size, maxSize: maxFileSize }
          )
        );
      }

      // 🚀 DEV MODE: Direct execution
      if (isDevelopmentMode()) {
        logger.info(`🚀 DEV MODE: Executing direct analysis for ${type}`, {
          requestId: correlationId,
          userId,
          fileName: file.originalname,
        });

        try {
          const result = await executeDirectPythonAnalysis(type, file, correlationId);
          
          // Return immediate result in DEV mode
          return res.status(200).json(
            createSuccessResponse(
              {
                status: 'completed',
                result: result.data,
                executionMode: 'development',
                processingTime: Date.now(),
              },
              'Analysis completed successfully',
              correlationId
            )
          );
        } catch (error) {
          logger.error(`❌ DEV MODE: Analysis failed`, {
            requestId: correlationId,
            error: (error as Error).message,
          });
          
          return res.status(500).json(
            createErrorResponse(
              'Analysis failed',
              correlationId,
              { error: (error as Error).message }
            )
          );
        }
      }

      // 🔄 PRODUCTION MODE: Queue-based execution
      if (isProductionMode()) {
        logger.info(`🔄 PRODUCTION MODE: Queueing analysis for ${type}`, {
          requestId: correlationId,
          userId,
          fileName: file.originalname,
        });

        try {
          const { jobId } = await executeQueuedAnalysis(type, file, userId!, correlationId);
          
          // Return job ID for polling
          return res.status(202).json(
            createSuccessResponse(
              {
                jobId,
                status: 'processing',
                executionMode: 'production',
                message: 'Analysis job queued successfully',
              },
              'Analysis job queued for processing',
              correlationId
            )
          );
        } catch (error) {
          logger.error(`❌ PRODUCTION MODE: Job creation failed`, {
            requestId: correlationId,
            error: (error as Error).message,
          });
          
          return res.status(500).json(
            createErrorResponse(
              'Failed to queue analysis job',
              correlationId,
              { error: (error as Error).message }
            )
          );
        }
      }

      // Fallback (should never reach here)
      return res.status(500).json(
        createErrorResponse('Invalid execution mode', correlationId)
      );

    } catch (error) {
      logger.error(`❌ Analysis endpoint error`, {
        requestId: correlationId,
        error: (error as Error).message,
        stack: (error as Error).stack,
      });

      return res.status(500).json(
        createErrorResponse(
          'Internal server error',
          correlationId,
          { error: (error as Error).message }
        )
      );
    }
  }
);

/**
 * 📊 Get job status (PRODUCTION MODE only)
 */
router.get('/tasks/:id', authenticateToken, async (req: Request, res: Response) => {
  const correlationId = (req.headers['x-request-id'] as string) || randomUUID();
  const jobId = Array.isArray(req.params.id) ? req.params.id[0] : req.params.id;
  const userId = (req as any).user?.id;

  try {
    // In DEV mode, tasks are processed immediately, so return 404
    if (isDevelopmentMode()) {
      return res.status(404).json(
        createErrorResponse(
          'Job status not available in development mode',
          correlationId,
          { mode: 'development', note: 'Use direct analysis endpoint' }
        )
      );
    }

    // Get task from database
    const task = await getTask(jobId);

    // Ensure user can only access their own tasks
    if (task.user_id !== userId) {
      return res.status(403).json(
        createErrorResponse('Access denied', correlationId)
      );
    }

    return res.status(200).json(
      createSuccessResponse(
        {
          id: task.id,
          status: task.result?.status || 'pending',
          result: task.result,
          created_at: task.created_at,
          updated_at: task.updated_at,
        },
        'Task status retrieved',
        correlationId
      )
    );
  } catch (error) {
    logger.error(`❌ Job status retrieval failed`, {
      requestId: correlationId,
      jobId,
      error: (error as Error).message,
    });

    return res.status(500).json(
      createErrorResponse(
        'Failed to retrieve job status',
        correlationId,
        { error: (error as Error).message }
      )
    );
  }
});

/**
 * 🏥 Health check endpoint
 */
router.get('/health', (req: Request, res: Response) => {
  const config = getExecutionConfig();
  
  res.status(200).json({
    success: true,
    status: 'healthy',
    executionMode: config.mode,
    features: {
      directExecution: config.directPython,
      queueSystem: config.useQueue,
      redisEnabled: config.useRedis,
    },
    timestamp: new Date().toISOString(),
  });
});

/**
 * 🧪 Test endpoint for execution mode validation
 */
router.get('/execution-mode', (req: Request, res: Response) => {
  const config = getExecutionConfig();
  
  res.status(200).json({
    success: true,
    executionMode: config.mode,
    configuration: config,
    timestamp: new Date().toISOString(),
  });
});

export default router;
