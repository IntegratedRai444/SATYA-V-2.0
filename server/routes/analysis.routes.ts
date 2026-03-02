import { Router, Request, Response } from 'express';
import multer, { FileFilterCallback } from 'multer';
import { IMAGE_INFERENCE_TIMEOUT, VIDEO_INFERENCE_TIMEOUT, AUDIO_INFERENCE_TIMEOUT } from '../config/job-timeouts';
import { insertTask, updateTask, failTask } from '../lib/supabase';
import { pythonBridge } from '../services/python-http-bridge';
import FormData from 'form-data';
import { randomUUID } from 'crypto';
import { AuthenticatedRequest } from '../types/auth';
import { requireAuth } from '../middleware/auth.middleware';
import webSocketManager from '../services/websocket-manager';
import jobManager from '../services/job-manager';
import { setImmediate } from 'timers';
import { requestIdMiddleware } from '../middleware/request-id';
import { incrementConcurrentJobs, decrementConcurrentJobs, analysisRateLimit } from '../middleware/rate-limiter';
import { createFallbackMiddleware } from '../middleware/fallback-middleware';
import { recordJobStart } from './system-metrics';
import { ContractGuard } from '../types/canonical-contracts';
import { normalizePythonError } from '../normalizers/python-response-normalizer';
import { logger } from '../config/logger';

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
const ALLOWED_MIME_TYPES = {
  image: ['image/jpeg', 'image/png', 'image/webp', 'image/gif'],
  video: ['video/mp4', 'video/webm', 'video/quicktime', 'video/x-msvideo'],
  audio: ['audio/mp3', 'audio/wav', 'audio/m4a', 'audio/ogg'],
  text: ['text/plain', 'text/csv', 'application/json']
};

// Create router
const router = Router();

// Apply middleware
router.use(requestIdMiddleware);
router.use(analysisRateLimit);
router.use(createFallbackMiddleware);

// File filter for multer
const fileFilter = (req: Request, file: FileWithBuffer, cb: FileFilterCallback) => {
  const allowedTypes = Object.values(ALLOWED_MIME_TYPES).flat();
  if (allowedTypes.includes(file.mimetype)) {
    cb(null, true);
  } else {
    cb(new Error(`File type ${file.mimetype} is not allowed`));
  }
};

// Multer configuration
const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_FILE_SIZE,
  },
  fileFilter,
});

// Valid analysis types
const VALID_ANALYSIS_TYPES = ['image', 'video', 'audio', 'text'] as const;

// Unified analysis endpoint
router.post('/analysis/unified/:type',
  requireAuth,
  upload.single('file'),
  async (req: AuthenticatedRequest, res: Response) => {
    const correlationId = req.headers['x-request-id'] as string || randomUUID();
    const userId = req.user?.id;
    const type = req.params.type as AnalysisModality;
    const file = req.file as FileWithBuffer;

    try {
      // Validate file
      if (!file) {
        return res.status(400).json({
          success: false,
          error: 'No file provided',
          requestId: correlationId
        });
      }

      // Validate type
      if (!VALID_ANALYSIS_TYPES.includes(type)) {
        return res.status(400).json({
          success: false,
          error: `Invalid analysis type: ${type}`,
          requestId: correlationId
        });
      }

      // Validate file size
      if (file.size > MAX_FILE_SIZE) {
        return res.status(413).json({
          success: false,
          error: 'File too large',
          requestId: correlationId
        });
      }

      // Increment concurrent job counter
      if (req.user?.id) {
        incrementConcurrentJobs(req.user.id);
      }

      // Record job start for metrics
      recordJobStart();

      // Create task record
      const job = await insertTask(userId!, {
        type: 'analysis',
        modality: type as AnalysisModality,
        filename: file.originalname,
        mime_type: file.mimetype,
        size_bytes: file.size,
        metadata: {
          originalName: file.originalname,
          mimeType: file.mimetype,
          fileSize: file.size,
          requestId: correlationId
        }
      });

      logger.info('[JOB_CREATION] Success', {
        requestId: correlationId,
        jobId: job.id,
        userId
      });

      // Send immediate response
      res.status(202).json({
        success: true,
        data: {
          jobId: job.id,
          status: 'processing',
          message: 'Analysis job created and processing started'
        },
        requestId: correlationId
      });

      // Process job in background
      setImmediate(async () => {
        let inferenceTimeout: ReturnType<typeof setTimeout> | null = null;
        
        try {
          // Send job started event
          if (userId) {
            webSocketManager.sendJobUpdate(userId, job.id, 'processing', 0, 'Job started');
          }

          // Add job to manager for timeout tracking
          jobManager.addJob(job.id, userId || 'anonymous', type);

          // Set timeout
          const timeout = type === 'video' ? VIDEO_INFERENCE_TIMEOUT : 
                          type === 'audio' ? AUDIO_INFERENCE_TIMEOUT : IMAGE_INFERENCE_TIMEOUT;
          
          inferenceTimeout = setTimeout(() => {
            logger.warn(`[JOB_TIMEOUT] Job ${job.id} timed out`);
            failTask(job.id, 'Analysis timed out');
            jobManager.removeJob(job.id);
            if (userId) {
              webSocketManager.sendJobUpdate(userId, job.id, 'failed', 0, 'Analysis timed out');
            }
          }, timeout);

          // Forward to Python service
          const formData = new FormData();
          formData.append('file', file.buffer, {
            filename: file.originalname,
            contentType: file.mimetype
          });
          formData.append('jobId', job.id);
          formData.append('userId', userId || 'anonymous');
          formData.append('type', type);

          const pythonResponse = await pythonBridge.post(`/api/v2/analysis/unified/${type}`, formData, {
            headers: {
              'x-user-id': userId || 'anonymous',
              'x-request-id': correlationId,
              'x-job-id': job.id
            },
            timeout
          });

          // Clear timeout
          if (inferenceTimeout) {
            clearTimeout(inferenceTimeout);
          }

          // Validate response
          ContractGuard.assertValidNodeResponse(pythonResponse);

          // Update task with results
          await updateTask(job.id, {
            result: {
              status: 'completed',
              ...pythonResponse.data
            },
            confidence_score: pythonResponse.data?.confidence || 0
          });

          // Send completion event
          if (userId) {
            webSocketManager.sendJobUpdate(userId, job.id, 'completed', 100, 'Analysis completed');
          }

          // Remove from manager
          jobManager.removeJob(job.id);

        } catch (error) {
          // Clear timeout
          if (inferenceTimeout) {
            clearTimeout(inferenceTimeout);
          }

          // Handle error
          const normalizedError = normalizePythonError(error);
          logger.error('[JOB_ERROR]', {
            jobId: job.id,
            error: normalizedError.message,
            correlationId
          });

          // Mark task as failed
          await failTask(job.id, normalizedError.message);

          // Send error event
          if (userId) {
            webSocketManager.sendJobUpdate(userId, job.id, 'failed', 0, normalizedError.message);
          }

          // Remove from manager
          jobManager.removeJob(job.id);
        } finally {
          // Decrement concurrent job counter
          if (req.user?.id) {
            decrementConcurrentJobs(req.user.id);
          }
        }
      });

    } catch (error) {
      logger.error('[ANALYSIS_ERROR]', {
        error: error instanceof Error ? error.message : 'Unknown error',
        requestId: correlationId
      });

      return res.status(500).json({
        success: false,
        error: error instanceof Error ? error.message : 'Analysis failed',
        requestId: correlationId
      });
    }
  }
);

// Health check endpoint
router.get('/health', (req: Request, res: Response) => {
  res.json({
    success: true,
    status: 'healthy',
    timestamp: new Date().toISOString(),
    service: 'analysis-api'
  });
});

export default router;
