/**
 * Optimized Analysis Routes with Execution Mode Support
 * 
 * DEV MODE: Direct Python execution, fast synchronous response
 * PRODUCTION MODE: Direct Python execution, scalable
 */

import express, { Router, Request, Response } from 'express';
import multer, { FileFilterCallback } from 'multer';
import { insertTask, getTask, updateTask, getSupabaseClient } from '../lib/supabase';
import { pythonBridge } from '../services/python-http-bridge';
import { randomUUID } from 'crypto';
import { authenticateToken, optionalAuth } from '../middleware/auth.middleware';
import { requestIdMiddleware } from '../middleware/request-id';
import { analysisRateLimit } from '../middleware/rate-limiter';
import { logger } from '../config/logger';
import { getExecutionConfig, isDevelopmentMode, isProductionMode } from '../config/execution-mode';
import { AuthenticatedRequest } from '../types/auth';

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
import fs from 'fs';
import path from 'path';

const uploadDir = path.join(process.cwd(), 'uploads', 'temp');
if (!fs.existsSync(uploadDir)) {
  fs.mkdirSync(uploadDir, { recursive: true });
}

const upload = multer({
  storage: multer.diskStorage({
    destination: (req, file, cb) => {
      cb(null, uploadDir);
    },
    filename: (req, file, cb) => {
      const uniqueSuffix = Date.now() + '-' + Math.round(Math.random() * 1E9);
      const ext = path.extname(file.originalname);
      cb(null, `upload-${uniqueSuffix}${ext}`);
    }
  }),
  limits: {
    fileSize: MAX_FILE_SIZE,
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
  correlationId: string,
  userId?: string
): Promise<any> {
  const startTime = Date.now();
  let taskId: string | null = null;
  
  try {
    logger.info(`🚀 Direct Python execution for ${type}`, {
      requestId: correlationId,
      fileName: file.originalname,
      fileSize: file.size,
      userId,
    });

    if (userId) {
      try {
        const task = await insertTask(userId, {
          type: 'analysis',
          modality: type,
          file_name: file.originalname,
          file_type: file.mimetype,
          file_size: file.size,
          metadata: {
            originalName: file.originalname,
            requestId: correlationId,
            executionMode: isDevelopmentMode() ? 'development' : 'production'
          }
        });
        taskId = task?.id || null;
      } catch (dbErr) {
        logger.warn('Failed to pre-insert task for history in direct mode:', dbErr);
      }
    }

    // Safely extract file buffer from memory or disk
    const fileBuffer = file.buffer || (file.path && fs.existsSync(file.path) ? fs.readFileSync(file.path) : null);
    if (!fileBuffer) {
      throw new Error(`Could not read uploaded file: ${file.originalname}`);
    }

    const pythonRequest = {
      file: {
        name: file.originalname,
        type: file.mimetype,
        content: fileBuffer.toString('base64'),
      },
      optimize_for_speed: true,
      max_resolution: undefined, // Preserve native resolution for forensic texture fidelity
      request_id: correlationId,
    };

    // Call Python service directly
    const pythonResponse = await pythonBridge.post<Record<string, any>>(`/api/v2/analysis/unified/${type}`, pythonRequest);
    
    // Cleanup temp file if exists on disk
    if (file.path && fs.existsSync(file.path)) {
      fs.promises.unlink(file.path).catch(() => {});
    }

    if (taskId) {
      try {
        await updateTask(taskId, {
          status: 'processing'
        });
        await updateTask(taskId, {
          status: 'completed',
          result: pythonResponse,
          detection_details: pythonResponse?.details || null
        });
      } catch (dbErr) {
        logger.warn('Failed to update task result for history in direct mode:', dbErr);
      }
    }
    
    const executionTime = Date.now() - startTime;
    logger.info(`✅ Direct Python execution completed in ${executionTime}ms`, {
      requestId: correlationId,
      executionTime,
      taskId,
    });

    return {
      ...(pythonResponse || {}),
      jobId: taskId || pythonResponse?.jobId
    };
  } catch (error) {
    if (taskId) {
      try {
        await updateTask(taskId, {
          status: 'failed',
          error: (error as Error).message
        });
      } catch (dbErr) {
        logger.warn('Failed to mark task as failed in database:', dbErr);
      }
    }
    const executionTime = Date.now() - startTime;
    logger.error(`❌ Direct Python execution failed after ${executionTime}ms`, {
      requestId: correlationId,
      error: (error as Error).message,
      details: (error as any)?.details,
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
 * 📝 Text Analysis Endpoint - JSON-based, no file upload
 */
const handleTextAnalysis = async (req: Request, res: Response) => {
  const correlationId = (req.headers['x-request-id'] as string) || randomUUID();
  const userId = req.user?.id;
  const { text } = req.body || {};

  try {
    if (!text || !text.trim()) {
      return res.status(400).json(
        createErrorResponse('Text is required', correlationId)
      );
    }

    let taskId: string | null = null;
    if (userId) {
      try {
        const task = await insertTask(userId, {
          type: 'analysis',
          modality: 'text',
          file_name: text.length > 40 ? text.slice(0, 40) + '...' : text,
          file_type: 'text/plain',
          file_size: Buffer.byteLength(text, 'utf8'),
          metadata: {
            requestId: correlationId,
            textSnippet: text.slice(0, 100)
          }
        });
        taskId = task?.id || null;
      } catch (dbErr) {
        logger.warn('Failed to pre-insert text task for history:', dbErr);
      }
    }

    const pythonRequest = {
      text,
      request_id: correlationId,
      user_id: userId,
    };

    const pythonResponse = await pythonBridge.post<Record<string, any>>('/api/v2/analysis/unified/text', pythonRequest);

    if (taskId) {
      try {
        await updateTask(taskId, {
          status: 'completed',
          result: pythonResponse,
          detection_details: pythonResponse?.details || null
        });
      } catch (dbErr) {
        logger.warn('Failed to update text task result in database:', dbErr);
      }
    }

    return res.status(200).json(
      createSuccessResponse(
        {
          status: 'completed',
          result: pythonResponse,
          jobId: taskId,
          executionMode: isDevelopmentMode() ? 'development' : 'production',
        },
        'Text analysis completed successfully',
        correlationId
      )
    );
  } catch (error: any) {
    const errorMsg = error?.message || error?.error || 'Text analysis failed';
    const errorDetails = error?.details || { error: errorMsg, code: error?.code };
    logger.error('Text analysis failed', {
      requestId: correlationId,
      error: errorMsg,
      stack: error?.stack,
      details: errorDetails
    });

    return res.status(500).json(
      createErrorResponse(
        errorMsg,
        correlationId,
        errorDetails
      )
    );
  }
};

router.post('/text', optionalAuth, handleTextAnalysis);
router.post('/unified/text', optionalAuth, handleTextAnalysis);



/**
 * 🎯 MAIN ANALYSIS ENDPOINT - Execution Mode Aware
 * Supports both multipart/form-data (req.file) and JSON base64 (req.body.file)
 */
const handleAnalysis = async (req: Request, res: Response) => {
  const correlationId = (req.headers['x-request-id'] as string) || randomUUID();
  const userId = req.user?.id;
  const type = req.params.type as AnalysisModality;

  // Support both multipart (req.file) and JSON base64 (req.body.file)
  const multipartFile = req.file as FileWithBuffer;
  const jsonFile = req.body?.file;

  const file = multipartFile || (jsonFile ? {
    originalname: jsonFile.name,
    mimetype: jsonFile.type,
    size: Buffer.byteLength(jsonFile.content, 'base64'),
    buffer: Buffer.from(jsonFile.content, 'base64'),
  } as FileWithBuffer : null);

  logger.info(`📥 [GATEWAY] ${type?.toUpperCase() || 'UNKNOWN'} analysis requested`, {
    requestId: correlationId,
    filename: file?.originalname,
    filesize: file?.size,
    mimetype: file?.mimetype,
    userId: userId || 'anonymous',
    source: multipartFile ? 'multipart' : (jsonFile ? 'json_base64' : 'none')
  });

  try {
    if (!file) {
      logger.warn(`⚠️ [GATEWAY] No file provided for ${type} analysis`, { requestId: correlationId });
      return res.status(400).json(createErrorResponse('No file provided', correlationId));
    }

    if (!VALID_ANALYSIS_TYPES.includes(type)) {
      return res.status(400).json(createErrorResponse(`Invalid analysis type: ${type}`, correlationId));
    }

    const allowedTypes = getAllowedMimeTypes();
    const validTypes = allowedTypes[type] || [];

    if (!validTypes.includes(file.mimetype)) {
      return res.status(400).json(createErrorResponse(
        `Invalid file type: ${file.mimetype}. Allowed types for ${type}: ${validTypes.join(', ')}`,
        correlationId,
        { providedType: file.mimetype, allowedTypes: validTypes }
      ));
    }

    const maxFileSize = isDevelopmentMode()
      ? 10 * 1024 * 1024
      : (type === 'video' ? MAX_VIDEO_SIZE : MAX_FILE_SIZE);

    if (file.size > maxFileSize) {
      return res.status(413).json(createErrorResponse(
        `File too large. Max size: ${maxFileSize / (1024 * 1024)}MB`,
        correlationId,
        { size: file.size, maxSize: maxFileSize }
      ));
    }

    try {
      const result = await executeDirectPythonAnalysis(type, file, correlationId, userId);
      return res.status(200).json(createSuccessResponse({
        status: 'completed',
        result,
        jobId: result?.jobId,
        executionMode: isDevelopmentMode() ? 'development' : 'production',
        processingTime: Date.now(),
      }, 'Analysis completed successfully', correlationId));
    } catch (error: any) {
      const errorMsg = error?.message || error?.error || 'Analysis failed';
      const errorDetails = error?.details || { error: errorMsg, code: error?.code };
      logger.error(`❌ [GATEWAY] ${type.toUpperCase()} analysis execution error:`, {
        requestId: correlationId,
        error: errorMsg,
        stack: error?.stack,
        details: errorDetails
      });
      return res.status(500).json(createErrorResponse(errorMsg, correlationId, errorDetails));
    }
  } catch (error: any) {
    const errorMsg = error?.message || error?.error || 'Internal server error';
    const errorDetails = error?.details || { error: errorMsg };
    logger.error(`❌ [GATEWAY] Internal error in handleAnalysis:`, {
      requestId: correlationId,
      error: errorMsg,
      stack: error?.stack
    });
    return res.status(500).json(createErrorResponse(errorMsg, correlationId, errorDetails));
  }
};


router.post('/analysis/:type', optionalAuth, upload.single('file'), handleAnalysis);

// Unified endpoints: accept BOTH multipart/form-data (frontend FormData uploads)
// and JSON base64 (Python backend contract). upload.single passes through
// non-multipart requests untouched, so both content types work.
router.post('/unified/image', optionalAuth, upload.single('file'), express.json({ limit: '50mb' }), (req: Request, res: Response) => {
  req.params.type = 'image';
  return handleAnalysis(req, res);
});

router.post('/unified/video', optionalAuth, upload.single('file'), express.json({ limit: '50mb' }), (req: Request, res: Response) => {
  req.params.type = 'video';
  return handleAnalysis(req, res);
});

router.post('/unified/audio', optionalAuth, upload.single('file'), express.json({ limit: '50mb' }), (req: Request, res: Response) => {
  req.params.type = 'audio';
  return handleAnalysis(req, res);
});

// Multipart endpoints for direct file uploads (legacy)
router.post('/unified/image/multipart', optionalAuth, upload.single('file'), (req: Request, res: Response) => {
  req.params.type = 'image';
  return handleAnalysis(req, res);
});

router.post('/unified/video/multipart', optionalAuth, upload.single('file'), (req: Request, res: Response) => {
  req.params.type = 'video';
  return handleAnalysis(req, res);
});

router.post('/unified/audio/multipart', optionalAuth, upload.single('file'), (req: Request, res: Response) => {
  req.params.type = 'audio';
  return handleAnalysis(req, res);
});

/**
 * 📊 Get job status (PRODUCTION MODE only)
 */
// Shared handler for task/job status
const getTaskStatusHandler = async (req: AuthenticatedRequest, res: Response) => {
  const correlationId = (req.headers['x-request-id'] as string) || randomUUID();
  const jobId = Array.isArray(req.params.id) ? req.params.id[0] : req.params.id;
  const userId = req.user?.id;

  try {
    if (isDevelopmentMode()) {
      return res.status(404).json(
        createErrorResponse(
          'Job status not available in development mode',
          correlationId,
          { mode: 'development', note: 'Use direct analysis endpoint' }
        )
      );
    }

    const task = await getTask(jobId, userId);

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
};

router.get('/tasks/:id', authenticateToken, getTaskStatusHandler);

// Alias: GET /analysis/jobs/:id -> same as /analysis/tasks/:id
router.get('/jobs/:id', authenticateToken, getTaskStatusHandler);

// POST /analysis/jobs/:id/cancel - Cancel an analysis job
router.post('/jobs/:id/cancel', authenticateToken, async (req: AuthenticatedRequest, res: Response) => {
  const correlationId = (req.headers['x-request-id'] as string) || randomUUID();
  const jobId = Array.isArray(req.params.id) ? req.params.id[0] : req.params.id;
  const userId = req.user?.id;

  try {
    const task = await getTask(jobId, userId);

    if (task.user_id !== userId) {
      return res.status(403).json(
        createErrorResponse('Access denied', correlationId)
      );
    }

    const supabase = getSupabaseClient();
    const { error: updateError } = await supabase
      .from('tasks')
      .update({
        result: { ...(task.result || {}), status: 'cancelled' },
        updated_at: new Date().toISOString(),
      })
      .eq('id', jobId)
      .eq('user_id', userId);

    if (updateError) {
      logger.error('Failed to cancel job:', updateError);
      return res.status(500).json(
        createErrorResponse('Failed to cancel job', correlationId)
      );
    }

    return res.status(200).json(
      createSuccessResponse(
        { id: jobId, status: 'cancelled' },
        'Job cancelled successfully',
        correlationId
      )
    );
  } catch (error) {
    logger.error(`❌ Job cancellation failed`, {
      requestId: correlationId,
      jobId,
      error: (error as Error).message,
    });

    return res.status(500).json(
      createErrorResponse(
        'Failed to cancel job',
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
      queueSystem: false,
      redisEnabled: false,
    },
    timestamp: new Date().toISOString(),
  });
});

export default router;
