import { Router, Request, Response } from 'express';
import multer, { FileFilterCallback } from 'multer';
import {
  IMAGE_INFERENCE_TIMEOUT,
  VIDEO_INFERENCE_TIMEOUT,
  AUDIO_INFERENCE_TIMEOUT,
} from '../config/job-timeouts';
import { insertTask, updateTask, failTask, getTask } from '../lib/supabase';
import { pythonBridge } from '../services/python-http-bridge';
import FormData from 'form-data';
import { randomUUID } from 'crypto';
import { AuthenticatedRequest } from '../types/auth';
import { requireAuth } from '../middleware/auth.middleware';
import webSocketManager from '../services/websocket-manager';
import jobManager from '../services/job-manager';
import { setImmediate } from 'timers';
import { requestIdMiddleware } from '../middleware/request-id';
import {
  incrementConcurrentJobs,
  decrementConcurrentJobs,
  analysisRateLimit,
} from '../middleware/rate-limiter';
import { createFallbackMiddleware } from '../middleware/fallback-middleware';
import { safeJson } from '../utils/result-parser';
import { recordJobStart } from './system-metrics';
import { ContractGuard } from '../types/canonical-contracts';
import {
  normalizePythonError,
  normalizePythonResponse,
} from '../normalizers/python-response-normalizer';
import { logger } from '../config/logger';
import { createErrorResponse, createSuccessResponse, ERROR_CODES } from '../utils/error-responses';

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
const ALLOWED_MIME_TYPES = {
  image: ['image/jpeg', 'image/png', 'image/webp', 'image/gif'],
  video: ['video/mp4', 'video/webm', 'video/quicktime', 'video/x-msvideo'],
  audio: [], // Audio disabled for production - models not ready
  text: ['text/plain', 'text/csv', 'application/json'],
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

// Test endpoint without authentication for debugging
router.post('/test-analysis/image', upload.single('file'), async (req: Request, res: Response) => {
  const correlationId = (req.headers['x-request-id'] as string) || randomUUID();
  const type = 'image' as AnalysisModality;
  const file = req.file as FileWithBuffer;

  try {
    // Validate file
    if (!file) {
      return res.status(400).json(
        createErrorResponse(
          ERROR_CODES.MISSING_FILE,
          'No file provided',
          null,
          correlationId
        )
      );
    }

    // Validate file type
    if (type === 'audio') {
      return res.status(400).json(
        createErrorResponse(
          ERROR_CODES.SERVICE_UNAVAILABLE,
          'Audio analysis is currently not available',
          {
            message: 'Audio analysis has been disabled for production. Please use image or video files.',
            audioStatus: 'disabled',
          },
          correlationId
        )
      );
    }

    if (!ALLOWED_MIME_TYPES[type].includes(file.mimetype)) {
      return res.status(400).json(
        createErrorResponse(
          ERROR_CODES.INVALID_FILE_TYPE,
          `Invalid file type: ${file.mimetype}. Allowed types for ${type}: ${ALLOWED_MIME_TYPES[type].join(', ')}`,
          {
            providedType: file.mimetype,
            allowedTypes: ALLOWED_MIME_TYPES[type],
          },
          correlationId
        )
      );
    }

    // Validate file size
    if (file.size > MAX_FILE_SIZE) {
      return res.status(413).json({
        success: false,
        error: 'File too large',
        requestId: correlationId,
        details: {
          size: file.size,
          maxSize: MAX_FILE_SIZE,
        },
      });
    }

    // Create a test job without database insertion
    const job = {
      id: randomUUID(),
      userId: 'test-user',
      type,
      modality: type,
      filename: file.originalname,
      mime_type: file.mimetype,
      size_bytes: file.size,
      status: 'processing',
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    };

    // Send immediate response
    return res.status(202).json(
      createSuccessResponse(
        {
          jobId: job.id,
          status: 'processing',
          message: 'Test analysis started',
        },
        'Test analysis queued successfully',
        correlationId
      )
    );

    // Background processing
    setImmediate(async () => {
      try {
        // Call Python ML service
        const pythonResponse = await pythonBridge.post('/api/v2/analysis/unified/image', {
          file: {
            name: file.originalname,
            type: file.mimetype,
            content: file.buffer.toString('base64'),
          },
          analyze_forensics: true,
          request_id: correlationId,
        });

        // FIXED: Type assertion for pythonResponse
        const response = pythonResponse as { status: number; data?: unknown };

        if (response.status === 200) {
          console.log('✅ Test analysis completed successfully');
        } else {
          console.error('❌ Test analysis failed:', response.data);
        }
      } catch (error) {
        console.error('❌ Test analysis error:', error);
      }
    });
  } catch (error) {
    console.error('Test analysis error:', error);
    res.status(500).json({
      success: false,
      error: 'Test analysis failed',
      requestId: correlationId,
    });
  }
});

// Unified analysis endpoint
router.post(
  '/analysis/unified/:type',
  requireAuth,
  upload.single('file'),
  async (req: AuthenticatedRequest, res: Response) => {
    const correlationId = (req.headers['x-request-id'] as string) || randomUUID();
    const userId = req.user?.id;
    const type = req.params.type as AnalysisModality;
    const file = req.file as FileWithBuffer;

    try {
      // Validate file
      if (!file) {
        return res.status(400).json({
          success: false,
          error: 'No file provided',
          requestId: correlationId,
        });
      }

      // Validate type
      if (!VALID_ANALYSIS_TYPES.includes(type)) {
        return res.status(400).json({
          success: false,
          error: `Invalid analysis type: ${type}`,
          requestId: correlationId,
        });
      }

      // Validate file type
      if (!ALLOWED_MIME_TYPES[type].includes(file.mimetype)) {
        return res.status(400).json({
          success: false,
          error: `Invalid file type: ${file.mimetype}. Allowed types for ${type}: ${ALLOWED_MIME_TYPES[type].join(', ')}`,
          requestId: correlationId,
          details: {
            receivedType: file.mimetype,
            allowedTypes: ALLOWED_MIME_TYPES[type],
            analysisType: type,
          },
        });
      }

      // Validate file size with video-specific limits
      const maxFileSize = type === 'video' ? MAX_VIDEO_SIZE : MAX_FILE_SIZE;
      if (file.size > maxFileSize) {
        return res.status(413).json({
          success: false,
          error: `File too large for ${type} analysis`,
          requestId: correlationId,
          details: {
            size: file.size,
            maxSize: maxFileSize,
            maxSizeMB: maxFileSize / (1024 * 1024),
            fileType: type,
          },
        });
      }

      // Video-specific validation
      if (type === 'video') {
        // For production, we'll add duration checking later when video processing library is available
        // For now, we rely on file size limits to control video processing load
        logger.info('Video file validation passed', {
          fileName: file.originalname,
          fileSize: file.size,
          maxSize: maxFileSize,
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

      logger.info('[JOB_CREATION] Success', {
        requestId: correlationId,
        jobId: job.id,
        userId,
      });

      // Send immediate response
      res.status(202).json({
        success: true,
        data: {
          jobId: job.id,
          status: 'processing',
          message: 'Analysis job created and processing started',
        },
        requestId: correlationId,
      });

      // Process job in background
      setImmediate(async () => {
        let inferenceTimeout: ReturnType<typeof setTimeout> | null = null;

        try {
          // Send job started event
          if (userId) {
            // Emit JOB_STARTED for frontend compatibility
            webSocketManager.sendEventToUser(userId, {
              type: 'JOB_STARTED',
              jobId: job.id,
              payload: {
                jobId: job.id,
                status: 'processing',
                progress: 0,
                message: 'Job started',
                startTime: new Date().toISOString()
              },
              timestamp: Date.now()
            });
            
            // Keep legacy JOB_UPDATE for backward compatibility
            webSocketManager.sendJobUpdate(userId, job.id, 'processing', 0, 'Job started');
          }

          // Add job to manager for timeout tracking
          jobManager.addJob(job.id, userId || 'anonymous', type);

          // Set timeout
          const timeout =
            type === 'video'
              ? VIDEO_INFERENCE_TIMEOUT
              : type === 'audio'
                ? AUDIO_INFERENCE_TIMEOUT
                : IMAGE_INFERENCE_TIMEOUT;

          inferenceTimeout = setTimeout(() => {
            logger.warn(`[JOB_TIMEOUT] Job ${job.id} timed out`);
            failTask(job.id, 'Analysis timed out');
            jobManager.removeJob(job.id);
            if (userId) {
              // Emit JOB_FAILED for frontend compatibility
              webSocketManager.sendEventToUser(userId, {
                type: 'JOB_FAILED',
                jobId: job.id,
                payload: {
                  jobId: job.id,
                  status: 'failed',
                  progress: 0,
                  message: 'Analysis timed out',
                  error: 'Analysis timed out',
                  endTime: new Date().toISOString()
                },
                timestamp: Date.now()
              });
              
              // Keep legacy JOB_UPDATE for backward compatibility
              webSocketManager.sendJobUpdate(userId, job.id, 'failed', 0, 'Analysis timed out');
            }
          }, timeout);

          // Forward to Python service with retry logic
          const formData = new FormData();

          // Convert file buffer to base64 for Python compatibility
          const fileBase64 = file.buffer.toString('base64');
          formData.append('file', file.buffer, {
            filename: file.originalname,
            contentType: file.mimetype,
          });
          formData.append('data_base64', fileBase64); // Add base64 data for Python
          formData.append('filename', file.originalname); // Add filename for Python
          formData.append('mime_type', file.mimetype); // Add mime type for Python
          formData.append('job_id', job.id); // Fixed: jobId -> job_id
          formData.append('user_id', userId || 'anonymous'); // Fixed: userId -> user_id
          // Remove 'type' field - Python gets it from URL path

          interface PythonResponse {
            success?: boolean;
            status?: string;
            [key: string]: unknown;
          }

          let pythonResponse: PythonResponse | null = null;
          let retryCount = 0;
          const maxRetries = 3;

          while (retryCount < maxRetries) {
            try {
              // 🔍 LATENCY TRACKING: Start timing
              const pythonStartTime = Date.now();

              pythonResponse = (await pythonBridge.post(`/api/v2/analysis/unified/${type}`, formData, {
                headers: {
                  'x-user-id': userId || 'anonymous',
                  'x-request-id': correlationId,
                  'x-job-id': job.id,
                },
                timeout,
              })) as PythonResponse;

              // 🔍 LATENCY TRACKING: Log Python service response time
              const pythonLatency = Date.now() - pythonStartTime;
              logger.info('[PYTHON_LATENCY]', {
                jobId: job.id,
                userId,
                type,
                latency: `${pythonLatency}ms`,
                retryCount,
                success: pythonResponse?.success,
              });

              // If successful, break retry loop
              if (
                pythonResponse &&
                (pythonResponse.success || pythonResponse.status === 'success')
              ) {
                break;
              }
            } catch (error) {
              retryCount++;
              logger.warn(`[PYTHON_RETRY] Attempt ${retryCount} failed for job ${job.id}`, {
                error: error instanceof Error ? error.message : 'Unknown error',
                retryCount,
                maxRetries,
              });

              // If last retry, rethrow error
              if (retryCount >= maxRetries) {
                throw error;
              }

              // Wait before retry (exponential backoff)
              const delay = Math.min(1000 * Math.pow(2, retryCount - 1), 5000);
              await new Promise((resolve) => setTimeout(resolve, delay));
            }
          }

          // Validate response exists after retries
          if (!pythonResponse) {
            throw new Error('Failed to get response from Python service after retries');
          }

          // Clear timeout
          if (inferenceTimeout) {
            clearTimeout(inferenceTimeout);
          }

          // Normalize Python response before validation
          try {
            const normalizedResponse = normalizePythonResponse(
              pythonResponse as Record<string, unknown>
            );
            ContractGuard.assertValidNodeResponse(normalizedResponse);

            // Update task with normalized results first
            await updateTask(job.id, {
              result: safeJson({
                status: 'completed',
                ...normalizedResponse.data,
              }) as Record<string, unknown>,
              detection_details: normalizedResponse.data,
            });

            // Send completion event after database update
            if (userId) {
              logger.info(`[WEBSOCKET] Sending JOB_COMPLETED event for job ${job.id} to user ${userId}`);
              
              // Emit JOB_COMPLETED for frontend compatibility
              webSocketManager.sendEventToUser(userId, {
                type: 'JOB_COMPLETED',
                jobId: job.id,
                payload: {
                  jobId: job.id,
                  status: 'completed',
                  progress: 100,
                  message: 'Analysis completed',
                  result: normalizedResponse.data,
                  endTime: new Date().toISOString()
                },
                timestamp: Date.now()
              });
              
              // Keep legacy JOB_UPDATE for backward compatibility
              webSocketManager.sendJobUpdate(
                userId,
                job.id,
                'completed',
                100,
                'Analysis completed'
              );
              
              logger.info(`[WEBSOCKET] JOB_COMPLETED event sent successfully for job ${job.id}`);
            }
          } catch (validationError) {
            logger.error('[VALIDATION_ERROR] Python response validation failed', {
              jobId: job.id,
              error:
                validationError instanceof Error
                  ? validationError.message
                  : 'Unknown validation error',
              pythonResponseData: pythonResponse.data,
            });

            // Mark task as failed due to validation error
            await failTask(
              job.id,
              `Response validation failed: ${validationError instanceof Error ? validationError.message : 'Unknown error'}`
            );

            // Send error event
            if (userId) {
              // Emit JOB_FAILED for frontend compatibility
              webSocketManager.sendEventToUser(userId, {
                type: 'JOB_FAILED',
                jobId: job.id,
                payload: {
                  jobId: job.id,
                  status: 'failed',
                  progress: 0,
                  message: 'Analysis response validation failed',
                  error: 'Analysis response validation failed',
                  endTime: new Date().toISOString()
                },
                timestamp: Date.now()
              });
              
              // Keep legacy JOB_UPDATE for backward compatibility
              webSocketManager.sendJobUpdate(
                userId,
                job.id,
                'failed',
                0,
                'Analysis response validation failed'
              );
            }

            throw validationError;
          }

          // Remove from manager
          jobManager.removeJob(job.id);
        } catch (error) {
          // Clear timeout
          if (inferenceTimeout) {
            clearTimeout(inferenceTimeout);
          }

          // Handle error with better context
          const normalizedError = normalizePythonError(error);
          logger.error('[JOB_ERROR]', {
            jobId: job.id,
            error: normalizedError.message,
            errorCode: normalizedError.code,
            correlationId,
            pythonServiceStatus: pythonBridge.getStatus(),
          });

          // Check if Python service is down
          if (normalizedError.code === 'PYTHON_DOWN' || normalizedError.code === 'NETWORK_ERROR') {
            logger.error('[PYTHON_SERVICE_DOWN] Python service is not reachable', {
              jobId: job.id,
              error: normalizedError.message,
            });

            // Mark task as failed with specific message
            await failTask(
              job.id,
              'Python AI service is temporarily unavailable. Please try again later.'
            );

            // Send specific error event
            if (userId) {
              // Emit JOB_FAILED for frontend compatibility
              webSocketManager.sendEventToUser(userId, {
                type: 'JOB_FAILED',
                jobId: job.id,
                payload: {
                  jobId: job.id,
                  status: 'failed',
                  progress: 0,
                  message: 'AI service temporarily unavailable',
                  error: 'AI service temporarily unavailable',
                  endTime: new Date().toISOString()
                },
                timestamp: Date.now()
              });
              
              // Keep legacy JOB_UPDATE for backward compatibility
              webSocketManager.sendJobUpdate(
                userId,
                job.id,
                'failed',
                0,
                'AI service temporarily unavailable'
              );
            }
          } else {
            // Generic error handling
            await failTask(job.id, normalizedError.message);

            // Send error event
            if (userId) {
              // Emit JOB_FAILED for frontend compatibility
              webSocketManager.sendEventToUser(userId, {
                type: 'JOB_FAILED',
                jobId: job.id,
                payload: {
                  jobId: job.id,
                  status: 'failed',
                  progress: 0,
                  message: normalizedError.message,
                  error: normalizedError.message,
                  endTime: new Date().toISOString()
                },
                timestamp: Date.now()
              });
              
              // Keep legacy JOB_UPDATE for backward compatibility
              webSocketManager.sendJobUpdate(userId, job.id, 'failed', 0, normalizedError.message);
            }
          }

          // Remove from manager
          jobManager.removeJob(job.id);
        } finally {
          // Always decrement concurrent job counter
          if (req.user?.id) {
            try {
              decrementConcurrentJobs(req.user.id);
            } catch (counterError) {
              logger.error('[COUNTER_ERROR] Failed to decrement concurrent job counter', {
                userId: req.user.id,
                jobId: job.id,
                error: counterError instanceof Error ? counterError.message : 'Unknown error',
              });
            }
          }
        }
      });
    } catch (error) {
      // Ensure we decrement counter even on main route errors
      if (req.user?.id) {
        try {
          decrementConcurrentJobs(req.user.id);
        } catch (counterError) {
          logger.error('[COUNTER_ERROR] Failed to decrement concurrent job counter on main error', {
            userId: req.user.id,
            error: counterError instanceof Error ? counterError.message : 'Unknown error',
          });
        }
      }

      logger.error('[ANALYSIS_ERROR]', {
        error: error instanceof Error ? error.message : 'Unknown error',
        stack: error instanceof Error ? error.stack : undefined,
        requestId: correlationId,
        userId,
        analysisType: type,
        fileName: file?.originalname,
      });

      // Return appropriate error response
      const statusCode =
        error instanceof Error && error.message.includes('File too large')
          ? 413
          : error instanceof Error && error.message.includes('Invalid file type')
            ? 400
            : error instanceof Error && error.message.includes('Invalid analysis type')
              ? 400
              : 500;

      res.status(statusCode).json({
        success: false,
        error: error instanceof Error ? error.message : 'Unknown analysis error',
        requestId: correlationId,
        details:
          statusCode >= 500
            ? {
                userMessage: 'An internal error occurred during analysis. Please try again later.',
                errorCode: 'ANALYSIS_FAILED',
              }
            : undefined,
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
    service: 'analysis-api',
  });
});

// Python service health bridge endpoint
router.get('/python/health', async (req: Request, res: Response) => {
  try {
    const pythonHealth = await pythonBridge.get('/health');
    res.json({
      success: true,
      python_service: {
        status: 'healthy',
        response_code: (pythonHealth as { status: number }).status,
        timestamp: new Date().toISOString(),
      },
      bridge: {
        status: 'connected',
        last_check: new Date().toISOString(),
      },
    });
  } catch (error) {
    res.status(503).json({
      success: false,
      python_service: {
        status: 'unhealthy',
        error: error instanceof Error ? error.message : 'Unknown error',
        timestamp: new Date().toISOString(),
      },
      bridge: {
        status: 'disconnected',
        last_check: new Date().toISOString(),
      },
    });
  }
});

// Get analysis job results
router.get(
  '/analysis/results/:jobId',
  requireAuth,
  async (req: AuthenticatedRequest, res: Response) => {
    try {
      const jobId = Array.isArray(req.params.jobId) ? req.params.jobId[0] : req.params.jobId;
      const userId = req.user?.id;

      // Get task from database with RLS enforcement
      const task = await getTask(jobId);

      // Ensure user can only access their own tasks
      if (task.user_id !== userId) {
        return res.status(403).json({
          success: false,
          error: 'Access denied - you can only access your own analysis results',
        });
      }

      res.json({
        success: true,
        data: task,
      });
    } catch (error) {
      logger.error('Failed to fetch job result', {
        jobId: req.params.jobId,
        userId: req.user?.id,
        error: error instanceof Error ? error.message : 'Unknown error',
      });

      res.status(500).json({
        success: false,
        error: 'Failed to fetch job result',
      });
    }
  }
);

export default router;
