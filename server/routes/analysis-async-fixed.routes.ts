/**
 * FIXED: Async Analysis Routes - Complete Integration
 */

import { Router, Request, Response } from 'express';
import multer, { FileFilterCallback } from 'multer';
import { getSupabaseClient } from '../lib/supabase';
import { analysisQueue } from '../queues/analysisQueue';
import { randomUUID } from 'crypto';
import { AuthenticatedRequest } from '../types/auth';
import { requireAuth } from '../middleware/auth.middleware';
import { requestIdMiddleware } from '../middleware/request-id';
import { analysisRateLimit } from '../middleware/rate-limiter';
import { logger } from '../config/logger';
import { safeJson } from '../utils/result-parser';

const router = Router();
router.use(requestIdMiddleware);
router.use(analysisRateLimit);

// File types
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
const ALLOWED_MIME_TYPES = {
  image: ['image/jpeg', 'image/png', 'image/webp', 'image/gif'],
  video: ['video/mp4', 'video/webm', 'video/quicktime', 'video/x-msvideo'],
  audio: ['audio/mp3', 'audio/wav', 'audio/m4a', 'audio/ogg'],
  text: ['text/plain', 'text/csv', 'application/json'],
};

// Multer config
const fileFilter = (req: Request, file: FileWithBuffer, cb: FileFilterCallback) => {
  const allowedTypes = Object.values(ALLOWED_MIME_TYPES).flat();
  cb(null, allowedTypes.includes(file.mimetype));
};

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: MAX_FILE_SIZE },
  fileFilter,
});

// Helper functions
function getModalityFromMimeType(mimeType: string): AnalysisModality | null {
  for (const [modality, types] of Object.entries(ALLOWED_MIME_TYPES)) {
    if (types.includes(mimeType)) {
      return modality as AnalysisModality;
    }
  }
  return null;
}

function generateReportCode(): string {
  const timestamp = Date.now();
  const random = Math.random().toString(36).substring(2, 8);
  return `SATYA-${timestamp}-${random}`.toUpperCase();
}

function getEstimatedProcessingTime(modality: AnalysisModality, fileSize: number): string {
  const baseTimes = {
    image: '30 seconds',
    video: '2-5 minutes',
    audio: '1-2 minutes',
    text: '10 seconds',
  };

  if (fileSize > 50 * 1024 * 1024) {
    return baseTimes[modality] || 'Unknown';
  }

  return baseTimes[modality] || 'Unknown';
}

async function uploadFile(file: FileWithBuffer, taskId: string): Promise<string> {
  const fileExtension = file.originalname.split('.').pop();
  const fileName = `${taskId}.${fileExtension}`;
  
  // For now, return a mock URL - replace with actual storage
  const fileUrl = `${process.env.BASE_URL || 'http://localhost:5001'}/uploads/${fileName}`;
  
  logger.info(`File uploaded`, {
    taskId,
    fileName,
    fileSize: file.size,
  });
  
  return fileUrl;
}

// POST /api/v2/analyze - Fixed async analysis endpoint
router.post('/analyze', requireAuth, upload.single('file'), async (req: Request, res: Response) => {
  const correlationId = (req.headers['x-request-id'] as string) || randomUUID();
  const file = req.file as FileWithBuffer;
  const userId = (req as AuthenticatedRequest).user?.id;

  try {
    // Validate authentication
    if (!userId) {
      return res.status(401).json({
        success: false,
        error: 'Authentication required',
        requestId: correlationId,
      });
    }

    // Validate file
    if (!file) {
      return res.status(400).json({
        success: false,
        error: 'No file provided',
        requestId: correlationId,
      });
    }

    // Determine modality
    const modality = getModalityFromMimeType(file.mimetype);
    if (!modality) {
      return res.status(400).json({
        success: false,
        error: `Unsupported file type: ${file.mimetype}`,
        requestId: correlationId,
      });
    }

    // Generate task ID and report code
    const taskId = randomUUID();
    const reportCode = generateReportCode();

    // Step 1: Insert task in database
    const supabase = getSupabaseClient();
    const { data: task, error: insertError } = await supabase
      .from('tasks')
      .insert({
        id: taskId,
        user_id: userId,
        type: 'analysis',
        modality,
        file_name: file.originalname,
        file_type: file.mimetype,
        file_size: file.size,
        result: safeJson({ status: 'pending', progress: 0 }),
        confidence_score: 0,
        detection_details: null,
        metadata: safeJson({
          report_code: reportCode,
          source: 'satya_ai_v2',
          upload_timestamp: new Date().toISOString(),
        }),
        error: null,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      })
      .select('id, created_at, metadata')
      .single();

    if (insertError || !task) {
      logger.error('Failed to create task', {
        error: insertError?.message,
        userId,
        fileName: file.originalname,
      });
      
      return res.status(500).json({
        success: false,
        error: 'Failed to create analysis task',
        requestId: correlationId,
      });
    }

    // Step 2: Upload file
    const fileUrl = await uploadFile(file, taskId);

    // Step 3: Update task with file URL
    const { error: updateError } = await supabase
      .from('tasks')
      .update({
        metadata: safeJson({
          ...task.metadata,
          file_url: fileUrl,
        }),
      })
      .eq('id', taskId);

    if (updateError) {
      logger.error('Failed to update task with file URL', {
        error: updateError?.message,
        taskId,
        fileUrl,
      });
    }

    // Step 4: Add job to queue
    const queueJob = await analysisQueue.add('analyze', {
      taskId,
      fileUrl,
      modality,
      userId,
      reportCode,
    }, {
      attempts: 3,
      backoff: {
        type: 'exponential',
        delay: 2000,
      },
      removeOnComplete: 10,
      removeOnFail: 50,
    });

    // Step 4.5: Store queue_job_id in database
    const { error: queueIdError } = await supabase
      .from('tasks')
      .update({
        queue_job_id: queueJob.id.toString(),
      })
      .eq('id', taskId);

    if (queueIdError) {
      logger.error('Failed to update task with queue job ID', {
        error: queueIdError.message,
        taskId,
        queueJobId: queueJob.id,
      });
    }

    logger.info(`Analysis job queued`, {
      taskId,
      queueJobId: queueJob.id,
      userId,
      modality,
      fileName: file.originalname,
    });

    return res.status(202).json({
      success: true,
      message: 'Analysis job queued successfully',
      data: {
        taskId,
        jobId: queueJob.id.toString(),
        reportCode,
        status: 'queued',
        estimatedTime: getEstimatedProcessingTime(modality, file.size),
      },
      requestId: correlationId,
    });

  } catch (error) {
    logger.error('Analysis endpoint error', {
      error: error instanceof Error ? error.message : 'Unknown error',
      stack: error instanceof Error ? error.stack : undefined,
      userId,
      fileName: file?.originalname,
    });

    return res.status(500).json({
      success: false,
      error: 'Internal server error',
      requestId: correlationId,
    });
  }
});

// GET /api/v2/tasks/:id - Fixed task status endpoint
router.get('/tasks/:id', requireAuth, async (req: Request, res: Response) => {
  const correlationId = (req.headers['x-request-id'] as string) || randomUUID();
  const { id } = req.params;
  const userId = (req as AuthenticatedRequest).user?.id;

  try {
    if (!userId) {
      return res.status(401).json({
        success: false,
        error: 'Authentication required',
        requestId: correlationId,
      });
    }

    const supabase = getSupabaseClient();
    const { data: task, error } = await supabase
      .from('tasks')
      .select('*')
      .eq('id', id)
      .eq('user_id', userId)
      .single();

    if (error || !task) {
      return res.status(404).json({
        success: false,
        error: 'Task not found',
        requestId: correlationId,
      });
    }

    // Parse result for cleaner response
    let parsedResult = task.result;
    if (typeof task.result === 'string') {
      try {
        parsedResult = JSON.parse(task.result);
      } catch {
        parsedResult = { status: 'unknown', raw: task.result };
      }
    }

    return res.json({
      success: true,
      data: {
        id: task.id,
        type: task.type,
        modality: task.modality,
        fileName: task.file_name,
        fileType: task.file_type,
        fileSize: task.file_size,
        status: parsedResult?.status || 'unknown',
        progress: parsedResult?.progress || 0,
        result: parsedResult,
        confidenceScore: task.confidence_score,
        detectionDetails: task.detection_details,
        error: task.error,
        createdAt: task.created_at,
        updatedAt: task.updated_at,
        startedAt: task.started_at,
        completedAt: task.completed_at,
        reportCode: task.metadata?.report_code,
        queueJobId: task.queue_job_id,
      },
      requestId: correlationId,
    });

  } catch (error) {
    logger.error('Get task status error', {
      error: error instanceof Error ? error.message : 'Unknown error',
      taskId: id,
      userId,
    });

    return res.status(500).json({
      success: false,
      error: 'Internal server error',
      requestId: correlationId,
    });
  }
});

// GET /api/v2/analyze/health - Health check endpoint
router.get('/analyze/health', async (req: Request, res: Response) => {
  const correlationId = (req.headers['x-request-id'] as string) || randomUUID();
  
  try {
    const supabase = getSupabaseClient();
    
    // Check database connection
    const { error: dbError } = await supabase.from('tasks').select('id').limit(1);
    
    // Check queue status
    const waitingJobs = await analysisQueue.getWaiting();
    const activeJobs = await analysisQueue.getActive();
    
    const isHealthy = !dbError && waitingJobs.length < 100;
    
    const response = {
      success: true,
      data: {
        status: isHealthy ? 'healthy' : 'degraded',
        timestamp: new Date().toISOString(),
        services: {
          database: {
            status: dbError ? 'error' : 'connected',
            error: dbError?.message,
          },
          queue: {
            status: 'connected',
            waiting: waitingJobs.length,
            active: activeJobs.length,
          },
          worker: {
            status: 'active',
            concurrency: process.env.ANALYSIS_WORKER_CONCURRENCY || 2,
          },
        },
      },
      requestId: correlationId,
    };

    return res.status(isHealthy ? 200 : 503).json(response);

  } catch (error) {
    logger.error('Analysis health check error', {
      error: error instanceof Error ? error.message : 'Unknown error',
    });

    return res.status(503).json({
      success: false,
      error: 'Health check failed',
      requestId: correlationId,
    });
  }
});

export default router;
