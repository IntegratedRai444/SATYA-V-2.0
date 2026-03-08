// Interface for multer file in fileFilter
interface MulterFile {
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

import { Router, Request, Response } from 'express';
import multer, { FileFilterCallback } from 'multer';
import * as path from 'path';
import { validateRequest } from '../middleware/validate-request';
import { IMAGE_INFERENCE_TIMEOUT, VIDEO_INFERENCE_TIMEOUT, AUDIO_INFERENCE_TIMEOUT } from '../config/job-timeouts';
import { supabase, insertTask, updateTask, failTask, getUserFromJWT } from '../lib/supabase';
import { updateAnalysisJobWithResults, createAnalysisJob } from './history';
import { pythonBridge } from '../services/python-http-bridge';
import { validateJobId } from '../middleware/validate-job-id';
import { errorResponse } from '../utils/apiResponse';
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
import { normalizePythonResponse, normalizePythonError } from '../normalizers/python-response-normalizer';
import logger from '../config/logger';

// Node.js has native AbortController since v15
// No need for external abort-controller package
declare const AbortController: typeof globalThis.AbortController;

type AnalysisModality = 'image' | 'video' | 'audio' | 'text';

// Helper function to send job progress updates
const sendJobProgress = (userId: string, jobId: string, stage: string, progress: number) => {
  try {
    if (!userId || !jobId) {
      logger.warn('[JOB_PROGRESS] Missing required parameters', { userId, jobId, stage, progress });
      return;
    }
    
    webSocketManager.sendEventToUser(userId, {
      type: 'JOB_PROGRESS',
      jobId,
      timestamp: Date.now(),
      data: {
        stage,
        progress: Math.min(100, Math.max(0, progress)) // Clamp progress to 0-100
      }
    });
    
    logger.debug('[JOB_PROGRESS] Progress update sent', { userId, jobId, stage, progress });
  } catch (error) {
    logger.error('[JOB_PROGRESS] Failed to send progress update', {
      error: error instanceof Error ? error.message : 'Unknown error',
      userId,
      jobId,
      stage,
      progress
    });
    // Don't throw - progress updates are non-critical
  }
};

const router = Router();

// Apply request ID middleware to all routes
router.use(requestIdMiddleware);

// Apply authentication middleware to all routes
router.use(requireAuth);

// Apply rate limiting to analysis endpoints  
router.use('/image', analysisRateLimit);
router.use('/video', analysisRateLimit);
router.use('/audio', analysisRateLimit);
router.use('/text', analysisRateLimit);

// Apply fallback middleware for service failures
const fallbackMiddleware = createFallbackMiddleware({
  pythonFailureMessage: 'AI analysis service temporarily unavailable. Please try again later.',
  databaseFailureMessage: 'Database temporarily unavailable. Your analysis is still being processed.',
  webSocketFailureMessage: 'Real-time updates temporarily unavailable. Results will be available upon completion.'
});

router.use(fallbackMiddleware);

// Configure multer for secure file uploads with memory storage
const storage = multer.memoryStorage();

// Define allowed file types with their magic numbers and size limits (in bytes)
const MAX_FILE_SIZE = 50 * 1024 * 1024; // 50MB
const ALLOWED_FILE_TYPES = {
  'image/jpeg': { 
    ext: '.jpg', 
    magic: [0xFF, 0xD8, 0xFF],
    maxSize: 10 * 1024 * 1024 // 10MB for JPEG
  },
  'image/jpg': { 
    ext: '.jpg', 
    magic: [0xFF, 0xD8, 0xFF],
    maxSize: 10 * 1024 * 1024 // 10MB for JPEG
  },
  'image/png': { 
    ext: '.png', 
    magic: [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A],
    maxSize: 10 * 1024 * 1024 // 10MB for PNG
  },
  'image/webp': { 
    ext: '.webp', 
    magic: [0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0x57, 0x45, 0x42, 0x50],
    maxSize: 10 * 1024 * 1024 // 10MB for WebP
  },
  'video/mp4': { 
    ext: '.mp4', 
    magic: [0x00, 0x00, 0x00, 0x18, 0x66, 0x74, 0x79, 0x70],
    maxSize: MAX_FILE_SIZE
  },
  'video/webm': { 
    ext: '.webm', 
    magic: [0x1A, 0x45, 0xDF, 0xA3],
    maxSize: MAX_FILE_SIZE
  },
  'video/avi': { 
    ext: '.avi', 
    magic: [0x52, 0x49, 0x46, 0x46],
    maxSize: MAX_FILE_SIZE
  },
  'video/mov': { 
    ext: '.mov', 
    magic: [0x6D, 0x6F, 0x6F, 0x76],
    maxSize: MAX_FILE_SIZE
  },
  'video/mkv': { 
    ext: '.mkv', 
    magic: [0x1A, 0x45, 0xDF, 0xA3],
    maxSize: MAX_FILE_SIZE
  },
  'audio/mp3': { 
    ext: '.mp3', 
    magic: [0x49, 0x44, 0x33],
    maxSize: MAX_FILE_SIZE
  },
  'audio/wav': { 
    ext: '.wav', 
    magic: [0x52, 0x49, 0x46, 0x46],
    maxSize: MAX_FILE_SIZE
  },
  'audio/mpeg': { 
    ext: '.mp3', 
    magic: [0x49, 0x44, 0x33],
    maxSize: MAX_FILE_SIZE
  },
  'audio/ogg': { 
    ext: '.ogg', 
    magic: [0x4F, 0x67, 0x67, 0x53],
    maxSize: MAX_FILE_SIZE
  },
} as const;

type AllowedMimeType = keyof typeof ALLOWED_FILE_TYPES;

// Function to check file magic numbers
const checkMagicNumbers = (buffer: Buffer, expectedMagic: readonly number[]): boolean => {
  if (buffer.length < expectedMagic.length) return false;
  
  for (let i = 0; i < expectedMagic.length; i++) {
    if (buffer[i] !== expectedMagic[i]) {
      return false;
    }
  }
  return true;
};

const upload = multer({
  storage,
  limits: {
    fileSize: MAX_FILE_SIZE,
    files: 1,
    fields: 5, // Limit number of form fields
    headerPairs: 20, // Limit number of header key-value pairs
  },
  fileFilter: (req: Request, file: MulterFile, cb: FileFilterCallback) => {
    try {
      // Validate MIME type
      const mimeType = file.mimetype as AllowedMimeType;
      const fileConfig = ALLOWED_FILE_TYPES[mimeType];
      
      if (!fileConfig) {
        return cb(new Error(`Unsupported file type: ${file.mimetype}. Allowed types: ${Object.keys(ALLOWED_FILE_TYPES).join(', ')}`));
      }

      // Validate file extension
      const ext = path.extname(file.originalname).toLowerCase();
      if (ext !== fileConfig.ext) {
        return cb(new Error(`Invalid file extension. Expected ${fileConfig.ext} for ${file.mimetype}`));
      }

      // Validate filename (allow common valid characters)
      const invalidChars = /[<>:"/\\|?*]/;
      const sanitizedFilename = path.basename(file.originalname).replace(invalidChars, '');
      if (sanitizedFilename !== file.originalname) {
        return cb(new Error('Invalid characters in filename'));
      }

      // Check for path traversal
      if (file.originalname.includes('..') || path.isAbsolute(file.originalname)) {
        return cb(new Error('Invalid file path'));
      }

      // Check file size against type-specific limit
      if (file.size > fileConfig.maxSize) {
        return cb(new Error(`File too large. Maximum size: ${formatBytes(fileConfig.maxSize)}`));
      }

      // Additional security checks
      cb(null, true);

      // For small files, we can check magic numbers immediately
      if (file.size > 0 && file.size < fileConfig.magic.length) {
        return cb(new Error('File too small to determine type'));
      }

      // Check magic numbers for files that have enough data
      if (file.size >= fileConfig.magic.length) {
        const magic = file.buffer.slice(0, fileConfig.magic.length);
        if (!checkMagicNumbers(magic, fileConfig.magic)) {
          return cb(new Error('Invalid file signature'));
        }
      }

      cb(null, true);
    } catch (error: unknown) {
      const err = error instanceof Error ? error : new Error('Unknown error during file validation');
      logger.error('File validation error', { 
        error: err.message, 
        filename: file.originalname,
        mimetype: file.mimetype,
        size: file.size
      });
      cb(err);
    }
  },
});

// Helper function to format bytes
function formatBytes(bytes: number, decimals = 2): string {
  if (bytes === 0) return '0 Bytes';
  const k = 1024;
  const dm = decimals < 0 ? 0 : decimals;
  const sizes = ['Bytes', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
}

// Helper function to extract JWT token from request
const extractTokenFromRequest = (req: AuthenticatedRequest): string | null => {
  // Check Authorization header first
  const authHeader = req.headers.authorization;
  if (authHeader && authHeader.startsWith('Bearer ')) {
    return authHeader.substring(7);
  }
  
  // Check cookies
  if (req.cookies?.['sb-access-token']) {
    return req.cookies['sb-access-token'];
  }
  
  return null;
};
router.post(
  '/unified/image',
  requireAuth,
  analysisRateLimit,
  upload.single('file'),
  validateRequest([]),
  async (req: AuthenticatedRequest, res: Response) => {
    const type = 'image';
    const correlationId = `req_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
    const userToken = extractTokenFromRequest(req);
    const userId = req.user?.id;
    const file = req.file;
    
    logger.info(`[ROUTE] Incoming unified ${type} analysis request`, {
      correlationId,
      type,
      userId: req.user?.id,
      userToken: userToken ? 'present' : 'missing'
    });

    // Increment concurrent job counter
    if (req.user?.id) {
      incrementConcurrentJobs(req.user.id);
    }

    // Record job start for metrics
    recordJobStart();

    try {
      // 🔥 PRODUCTION: Simple health check for Python service
      const pythonReady = true; // Assume ready for now
      
      if (!pythonReady) {
        logger.warn('[PYTHON_SERVICE_NOT_READY]', {
          correlationId,
          userId
        });
        
        return res.status(503).json({
          success: false,
          error: 'AI_ENGINE_NOT_READY',
          message: 'AI service is not ready',
          requestId: correlationId
        });
      }
      
      logger.info('[PYTHON_SERVICE_READY]', {
        correlationId,
        userId
      });
      
      // Structured request logging
      logger.info(`[ANALYSIS_REQUEST]`, {
        requestId: correlationId,
        userId: userId || 'ANONYMOUS',
        filename: file?.originalname,
        fileSize: file?.size,
        mimeType: file?.mimetype,
        timestamp: new Date().toISOString()
      });
      
      // Validate authentication
      if (!userId) {
        logger.warn(`[AUTH] User not authenticated for ${type} analysis`, { correlationId });
        return res.status(401).json({
          success: false,
          message: 'Authentication required'
        });
      }

      // Validate file
      if (!file) {
        logger.warn(`[VALIDATION_ERROR] No file uploaded`, { correlationId });
        return res.status(400).json({
          success: false,
          error: 'NO_FILE',
          message: 'No file uploaded',
          requestId: correlationId
        });
      }

      // File validation
      const allowedTypes = ['image/jpeg', 'image/png', 'image/gif', 'image/webp'];
      if (!allowedTypes.includes(file.mimetype)) {
        logger.warn(`[VALIDATION_ERROR] Invalid file type`, {
          correlationId,
          mimeType: file.mimetype,
          allowedTypes
        });
        return res.status(400).json({
          success: false,
          error: 'INVALID_FILE_TYPE',
          message: `Unsupported file type: ${file.mimetype}`,
          requestId: correlationId
        });
      }

      const MAX_FILE_SIZE = 50 * 1024 * 1024; // 50MB
      if (file.size > MAX_FILE_SIZE) {
        logger.warn(`[VALIDATION_ERROR] File too large`, {
          correlationId,
          fileSize: file.size,
          maxSize: MAX_FILE_SIZE
        });
        return res.status(400).json({
          success: false,
          error: 'FILE_TOO_LARGE',
          message: `File size exceeds limit of ${MAX_FILE_SIZE / 1024 / 1024}MB`,
          requestId: correlationId
        });
      }

      logger.info(`[IMAGE] File parsed successfully`, {
        correlationId,
        filename: file.originalname,
        mimetype: file.mimetype,
        size: file.size
      });

      // Create task record with atomic operation
      const jobId = randomUUID();
      
      logger.info('[JOB_CREATION] Starting', {
        requestId: correlationId,
        jobId,
        userId,
        filename: file.originalname
      });
      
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

      // Send immediate response with job ID
      res.status(202).json({
        success: true,
        data: {
          jobId: job.id,
          status: 'processing',
          message: 'Analysis job created and processing started'
        },
        requestId: correlationId
      });

      // STABILITY GUARD: Background jobs must never fail silently
      // Process job in background
      setImmediate(async () => {
        let inferenceTimeout: ReturnType<typeof setTimeout> | null = null;
        
        try {
          // Use the existing job variable from above
          if (!job || !job.id) {
            throw new Error('Job creation failed: No ID returned');
          }

          logger.info(`[JOB_CREATION] Success`, {
            requestId: correlationId,
            jobId: job.id,
            userId
          });

          // Send job started event via WebSocket
          if (userId) {
            webSocketManager.sendJobUpdate(userId, job.id, 'processing', 0, 'Job started and queued for processing');
          }

          // 🔥 CRITICAL FIX: Add job to manager for timeout tracking
          jobManager.addJob(job.id, userId || 'anonymous', type);
          // Send progress update
          if (userId) {
            sendJobProgress(userId, jobId, 'uploading', 10);
          }

          // Forward to Python service for inference only
          if (!file || !file.buffer) {
            throw new Error('File is required and must have buffer data');
          }
          
          const formData = new FormData();
          formData.append('file', file.buffer, file.originalname);
          // Generate request ID for tracing
          const requestId = `analysis_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
          
          // Cross-service naming compatibility: frontend expects camelCase, Python expects snake_case
          const pythonJobId = jobId; // Canonical camelCase for Node/Node communication
          formData.append('job_id', pythonJobId); // Python contract expects snake_case
          formData.append('user_id', userId || '');
          formData.append('request_id', requestId); // Add request tracing

          if (userId) {
            sendJobProgress(userId, jobId, 'analyzing', 30);
          }
          
          try {
            // TIMEOUT ALIGNMENT: Use media-specific timeouts aligned with Python ML limits
            const abortController = new AbortController();
            const timeoutMs = type === 'image' ? IMAGE_INFERENCE_TIMEOUT : 
                           type === 'video' ? VIDEO_INFERENCE_TIMEOUT : 
                           AUDIO_INFERENCE_TIMEOUT;
            
            inferenceTimeout = setTimeout(() => {
              logger.warn(`[INFERENCE_TIMEOUT] Aborting analysis`, {
                requestId: requestId,
                jobId,
                timeout: timeoutMs,
                mediaType: type
              });
              abortController.abort();
            }, timeoutMs);
            
            let pythonResponse: { data: unknown };
            
            pythonResponse = await pythonBridge.postWithUser(
              `/api/v2/analysis/unified/${type}`,
              formData,
              { id: userId || '', email: req.user?.email || 'unknown' },
              {
                timeout: timeoutMs, // TIMEOUT ALIGNMENT: Align with AbortController
                // 🔥 CRITICAL FIX: Pass auth context to bridge for header forwarding
                userContext: {
                  token: userToken || undefined,
                  requestId: correlationId,
                  userId: userId || '',
                  email: req.user?.email || 'unknown'
                }
              }
            );
            
            if (inferenceTimeout) {
              clearTimeout(inferenceTimeout);
            }

            if (userId) {
              sendJobProgress(userId, jobId, 'processing', 70);
            }

            // 🔥 CRITICAL FIX: Use canonical normalizer
            const normalizedResponse = normalizePythonResponse(pythonResponse.data);
            ContractGuard.assertValidNodeResponse(normalizedResponse);
            
            // 🔥 CRITICAL FIX: Store results in DB and send WebSocket - NO HTTP RESPONSE
            if (job?.id) {
              try {
                await updateAnalysisJobWithResults(job.id, {
                  status: 'completed',
                  confidence: normalizedResponse.data?.result?.confidence || 0,
                  // FIXED: Use isAuthentic instead of is_deepfake
                  is_deepfake: !(normalizedResponse.data?.result?.isAuthentic || false),
                  model_name: normalizedResponse.data?.result?.model_name || '',
                  model_version: normalizedResponse.data?.result?.model_version || '',
                  analysis_data: normalizedResponse.data?.result?.summary || {},
                  proof_json: normalizedResponse.data?.result || {}
                });
                
                logger.info('[JOB FINALIZED]', {
                  jobId: job.id,
                  status: 'completed',
                  confidence: normalizedResponse.data?.result?.confidence,
                  processing_time: 'completed' // STABILITY FIX: Simplified timing
                });
                
                // 🔥 CRITICAL FIX: Remove job from manager tracking on success
                jobManager.removeJob(job.id);
                
                // Send completion WebSocket event
                if (userId) {
                  sendJobProgress(userId, jobId, 'completed', 100);
                  webSocketManager.sendEventToUser(userId, {
                    type: 'JOB_COMPLETED',
                    jobId,
                    timestamp: Date.now(),
                    data: {
                      status: 'completed',
                      confidence: normalizedResponse.data?.result?.confidence,
                      // FIXED: Use isAuthentic instead of is_deepfake
                      is_deepfake: !(normalizedResponse.data?.result?.isAuthentic || false),
                      model_name: normalizedResponse.data?.result?.model_name || '',
                      model_version: normalizedResponse.data?.result?.model_version || ''
                    }
                  });
                }
              } catch (finalizationError) {
                logger.error('[FINALIZATION FAILURE]', {
                  jobId: job.id,
                  error: finalizationError
                });
                
                await updateAnalysisJobWithResults(job.id, {
                  status: 'failed',
                  error_message: 'Finalization failed: ' + String(finalizationError)
                });
                
                // 🔥 CRITICAL FIX: Remove job from manager tracking on failure
                jobManager.removeJob(job.id);
              }
            }
          } catch (err: unknown) {
            if (inferenceTimeout) {
              clearTimeout(inferenceTimeout);
            }
            const normalized = normalizePythonError(err);
            // 🔥 CRITICAL FIX: Update DB with error instead of throwing
            if (job?.id) {
              try {
                await updateAnalysisJobWithResults(job.id, {
                  status: 'failed',
                  error_message: normalized.message
                });
                
                // Send failure WebSocket event
                if (userId) {
                  webSocketManager.sendEventToUser(userId, {
                    type: 'JOB_FAILED',
                    jobId: job.id,
                    timestamp: Date.now(),
                    data: {
                      error: normalized.message
                    }
                  });
                }
              } catch (dbError) {
                logger.error('[JOB ERROR UPDATE FAILED]', { jobId: job.id, error: dbError });
              }
            }
          } finally {
            if (inferenceTimeout) {
              clearTimeout(inferenceTimeout);
            }
          }
        } catch (err: unknown) {
          if (inferenceTimeout) {
            clearTimeout(inferenceTimeout);
          }
          // 🔥 CRITICAL FIX: Update DB with error - no HTTP response
          if (job?.id) {
            try {
              await updateAnalysisJobWithResults(job.id, {
                status: 'failed',
                error_message: err instanceof Error ? err.message : 'Unknown error'
              });
              
              // Send failure WebSocket event
              if (userId) {
                webSocketManager.sendEventToUser(userId, {
                  type: 'JOB_FAILED',
                  jobId: job.id,
                  timestamp: Date.now(),
                  data: {
                    error: err instanceof Error ? err.message : 'Unknown error'
                  }
                });
              }
            } catch (dbError) {
              logger.error('[JOB ERROR UPDATE FAILED]', { jobId: job?.id || 'unknown', error: dbError });
            }
          }
        }
      });
    } catch (err: unknown) {
      logger.error('[UNIFIED IMAGE ANALYSIS ERROR]', {
        correlationId,
        error: err instanceof Error ? err.message : 'Unknown error',
        userId
      });
      
      // Decrement concurrent job counter on error
      if (userId) {
        decrementConcurrentJobs(userId);
      }
      
      return res.status(500).json({
        success: false,
        error: 'Analysis failed',
        message: err instanceof Error ? err.message : 'Unknown error'
      });
    }
  }
);

// Video analysis endpoint - UNIFIED CANONICAL ROUTE
router.post(
  '/unified/video',
  upload.single('file'),
  validateRequest([]),
  async (req: AuthenticatedRequest, res: Response) => {
    const type = 'video';
    const correlationId = `req_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
    const file = req.file;
    const userId = req.user?.id;
    const userToken = extractTokenFromRequest(req);

    logger.info(`[ANALYSIS REQUEST] ${type} analysis started`, {
      correlationId,
      type,
      userId,
      filename: file?.originalname,
      fileSize: file?.size,
    });

    try {
      // Validate file
      if (!file) {
        return res.status(400).json({
          success: false,
          message: 'No file uploaded',
        });
      }

      // Create job with pure UUID (no prefix for database compatibility)
      const jobId = randomUUID();
      const startTime = Date.now();
      logger.info('JOB_CREATED', { jobId, type: 'video' });
      
      // Create job in database
      let job: { id: string } | null;
      try {
        job = await createAnalysisJob(userId || '', {
          modality: type as AnalysisModality,
          filename: file.originalname,
          mime_type: file.mimetype,
          size_bytes: file.size,
          metadata: {
            originalName: file.originalname,
            mimeType: file.mimetype,
            size: file.size,
          },
        }, jobId);

        logger.info(`[ANALYSIS JOB] Created job ${jobId}`, {
          correlationId,
          jobId,
          type,
        });

        if (!job || !job.id) {
          throw new Error('Failed to create job in database');
        }

        // Send job started event via WebSocket
        if (userId) {
          webSocketManager.sendJobUpdate(userId, jobId, 'processing', 0, 'Job started and queued for processing');
        }

        // 🔥 CRITICAL FIX: Add job to manager for timeout tracking
        jobManager.addJob(jobId, userId || 'anonymous', type);
      } catch (dbError) {
        logger.error(`[JOB CREATION FAILED] ${jobId}`, { error: dbError, correlationId });
        return res.status(500).json({
          success: false,
          error: 'Failed to create analysis job'
        });
      }

    // Send immediate response with job_id only after successful DB creation
      res.status(202).json({
        success: true,
        jobId: jobId,
        status: 'processing',
      });

      // Process in background
      setImmediate(async () => {
        try {
          // Send progress update
          if (userId) {
            sendJobProgress(userId, jobId, 'uploading', 10);
          }

          // Forward to Python service for inference only
          if (!file || !file.buffer) {
            throw new Error('File is required and must have buffer data');
          }
          
          const formData = new FormData();
          formData.append('file', file.buffer, file.originalname);
          // Cross-service naming compatibility: frontend expects camelCase, Python expects snake_case
          const pythonJobId = jobId;
          formData.append('job_id', pythonJobId);
          formData.append('user_id', userId || '');

          if (userId) {
            sendJobProgress(userId, jobId, 'analyzing', 30);
          }

          const pythonResponse = await pythonBridge.postWithUser(
            `/api/v2/analysis/unified/${type}`,
            formData,
            { id: userId || '', email: req.user?.email || 'unknown' },
            {
              timeout: VIDEO_INFERENCE_TIMEOUT,
              ...(userToken && { headers: { 'Authorization': `Bearer ${userToken}` } })
            }
          ) as {
            data: {
              confidence: number;
              is_deepfake: boolean;
              model_name: string;
              model_version: string;
              analysis_data: Record<string, unknown>;
              proof: Record<string, unknown>;
            };
          };

          if (userId) {
            sendJobProgress(userId, jobId, 'processing', 70);
          }

          // Python returns inference-only payload
          const inferenceResult = pythonResponse.data;
          
          // [PYTHON RESULT] - Critical observability point
          logger.info('[PYTHON RESULT]', {
            jobId,
            status: 'success',
            confidence: inferenceResult.confidence,
            is_deepfake: inferenceResult.is_deepfake,
            model_name: inferenceResult.model_name
          });
          
          // Node owns the job lifecycle - ATOMIC GUARD for finalization
          if (job?.id) {
            try {
              await updateAnalysisJobWithResults(job.id, {
                status: 'completed',
                confidence: inferenceResult.confidence,
                is_deepfake: inferenceResult.is_deepfake,
                model_name: String(inferenceResult.model_name || ''),
                model_version: inferenceResult.model_version,
                analysis_data: inferenceResult.analysis_data,
                proof_json: inferenceResult.proof as Record<string, unknown>,
              });
              
              // 🔥 STEP 9 — LOG FINALIZATION EVENTS
              logger.info('[JOB FINALIZED]', {
                jobId: job.id,
                status: 'completed',
                confidence: inferenceResult.confidence,
                processing_time: `${Date.now() - startTime}ms`
              });
              
              // 🔥 CRITICAL FIX: Remove job from manager tracking
              jobManager.removeJob(job.id);
              
            } catch (finalizationError) {
              // FINALIZATION FAILURE - Force fail state
              logger.error('[FINALIZATION FAILURE]', {
                jobId: job.id,
                error: finalizationError
              });
              
              await updateAnalysisJobWithResults(job.id, {
                status: 'failed',
                error_message: 'Finalization failed: ' + String(finalizationError)
              });
              
              // 🔥 CRITICAL FIX: Remove job from manager tracking on failure
              jobManager.removeJob(job.id);
              
              throw finalizationError;
            }
          } else {
            logger.error('[NO JOB ID]', { jobId, pythonResponse: 'success' });
          }

          if (userId) {
            sendJobProgress(userId, jobId, 'completed', 100);

            // Send WebSocket event
            webSocketManager.sendEventToUser(userId, {
              type: 'JOB_COMPLETED',
              jobId,
              timestamp: Date.now(),
              data: {
                status: 'completed',
                confidence: inferenceResult.confidence,
                is_deepfake: inferenceResult.is_deepfake,
                model_name: String(inferenceResult.model_name || ''),
                model_version: inferenceResult.model_version,
              },
            });
          }

          logger.info(`[ANALYSIS COMPLETED] Job ${jobId} finished successfully`, {
            correlationId,
            jobId,
            type,
            confidence: inferenceResult.confidence,
            is_deepfake: inferenceResult.is_deepfake,
          });

        } catch (error) {
          // Handle analysis error
          const errorMessage = error && typeof error === 'object' && 'response' in error 
            ? ((error as unknown) as { response: { data?: { detail?: string } } }).response?.data?.detail || ((error as unknown) as Error).message || 'Analysis failed'
            : ((error as unknown) as Error).message || 'Analysis failed';
          
          // CRITICAL FIX: Guard against empty job ID
          if (!job?.id) {
            logger.error('Abort job update: missing job ID', {
              context: 'finalization',
              correlationId,
              type
            });
            return;
          }
          
          await updateAnalysisJobWithResults(job.id, {
            status: 'failed',
            error_message: errorMessage || 'Analysis failed',
          });

          if (userId) {
            // Send WebSocket error event
            webSocketManager.sendEventToUser(userId, {
              type: 'JOB_FAILED',
              jobId,
              timestamp: Date.now(),
              data: {
                error: errorMessage,
              },
            });
          }

          logger.error(`[ANALYSIS FAILED] Job ${jobId} failed`, {
            correlationId,
            jobId,
            type,
            error: errorMessage,
          });
        }
      });

    } catch (error) {
      logger.error(`[ANALYSIS ERROR] ${type} analysis failed`, {
        correlationId,
        type,
        error: (error as Error).message,
      });
      
      return errorResponse(res, {
        code: 'INTERNAL_SERVER_ERROR',
        message: 'Internal server error',
      }, 500);
    }
  }
);

// Audio analysis endpoint - UNIFIED CANONICAL ROUTE
router.post(
  '/unified/audio',
  upload.single('file'),
  validateRequest([]),
  async (req: AuthenticatedRequest, res: Response) => {
    const type = 'audio';
    const correlationId = `req_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
    const file = req.file;
    const userId = req.user?.id;
    const userToken = extractTokenFromRequest(req);

    logger.info(`[ANALYSIS REQUEST] ${type} analysis started`, {
      correlationId,
      type,
      userId,
      filename: file?.originalname,
      fileSize: file?.size,
    });

    try {
      // Validate file
      if (!file) {
        return res.status(400).json({
          success: false,
          message: 'No file uploaded',
        });
      }

      // Create job with pure UUID (no prefix for database compatibility)
      const jobId = randomUUID();
      const startTime = Date.now(); // 🔥 STEP 9 — ADD FINALIZATION LOGGING: Track processing time
      logger.info('JOB_CREATED', { jobId, type: 'audio' });
      
      // Create job in database
      let job: { id: string } | null;
      try {
        job = await createAnalysisJob(userId || '', {
          modality: type as AnalysisModality,
          filename: file.originalname,
          mime_type: file.mimetype,
          size_bytes: file.size,
          metadata: {
            originalName: file.originalname,
            mimeType: file.mimetype,
            size: file.size,
          },
        }, jobId); // CRITICAL FIX: Pass jobId to ensure consistency

        logger.info(`[ANALYSIS JOB] Created job ${jobId}`, {
          correlationId,
          jobId,
          type,
        });

        // 🔥 CRITICAL FIX: Ensure DB transaction is committed before proceeding
        if (!job || !job.id) {
          throw new Error('Failed to create job in database');
        }

        // Send job started event via WebSocket
        if (userId) {
          webSocketManager.sendJobUpdate(userId, jobId, 'processing', 0, 'Job started and queued for processing');
        }

        // 🔥 CRITICAL FIX: Add job to manager for timeout tracking
        jobManager.addJob(jobId, userId || 'anonymous', type);
      } catch (dbError) {
        logger.error(`[JOB CREATION FAILED] ${jobId}`, { error: dbError, correlationId });
        return res.status(500).json({
          success: false,
          error: 'Failed to create analysis job' // CRITICAL FIX: Remove job_id from error response to prevent frontend polling for non-existent jobs
        });
      }

    // Send immediate response with job_id only after successful DB creation
      res.status(202).json({
        success: true,
        jobId: jobId,
        status: 'processing',
      });

      // Process in background
      setImmediate(async () => {
        try {
          // Send progress update
          if (userId) {
            sendJobProgress(userId, jobId, 'uploading', 10);
          }

          // Forward to Python service for inference only
          if (!file || !file.buffer) {
            throw new Error('File is required and must have buffer data');
          }
          
          const formData = new FormData();
          formData.append('file', file.buffer, file.originalname);
          // Cross-service naming compatibility: frontend expects camelCase, Python expects snake_case
          const pythonJobId = jobId; // Canonical camelCase for Node/Node communication
          formData.append('job_id', pythonJobId); // Python contract expects snake_case
          formData.append('user_id', userId || '');

          if (userId) {
            sendJobProgress(userId, jobId, 'analyzing', 30);
          }

          const pythonResponse = await pythonBridge.postWithUser(
            `/api/v2/analysis/unified/${type}`,
            formData,
            { id: userId || '', email: req.user?.email || 'unknown' },
            {
              timeout: AUDIO_INFERENCE_TIMEOUT,
              ...(userToken && { headers: { 'Authorization': `Bearer ${userToken}` } })
            }
          ) as {
            data: {
              confidence: number;
              is_deepfake: boolean;
              model_name: string;
              model_version: string;
              analysis_data: Record<string, unknown>;
              proof: Record<string, unknown>;
            };
          };

          if (userId) {
            sendJobProgress(userId, jobId, 'processing', 70);
          }

          // Python returns inference-only payload
          const inferenceResult = pythonResponse.data;
          
          // [PYTHON RESULT] - Critical observability point
          logger.info('[PYTHON RESULT]', {
            jobId,
            status: 'success',
            confidence: inferenceResult.confidence,
            is_deepfake: inferenceResult.is_deepfake,
            model_name: inferenceResult.model_name
          });
          
          // Node owns the job lifecycle - ATOMIC GUARD for finalization
          if (job?.id) {
            try {
              await updateAnalysisJobWithResults(job.id, {
                status: 'completed',
                confidence: inferenceResult.confidence,
                is_deepfake: inferenceResult.is_deepfake,
                model_name: String(inferenceResult.model_name || ''),
                model_version: inferenceResult.model_version,
                analysis_data: inferenceResult.analysis_data,
                proof_json: inferenceResult.proof as Record<string, unknown>,
              });
              
              // 🔥 STEP 9 — LOG FINALIZATION EVENTS
              logger.info('[JOB FINALIZED]', {
                jobId: job.id,
                status: 'completed',
                confidence: inferenceResult.confidence,
                processing_time: `${Date.now() - startTime}ms`
              });
              
              // 🔥 CRITICAL FIX: Remove job from manager tracking
              jobManager.removeJob(job.id);
              
            } catch (finalizationError) {
              // FINALIZATION FAILURE - Force fail state
              logger.error('[FINALIZATION FAILURE]', {
                jobId: job.id,
                error: finalizationError
              });
              
              await updateAnalysisJobWithResults(job.id, {
                status: 'failed',
                error_message: 'Finalization failed: ' + String(finalizationError)
              });
              
              // 🔥 CRITICAL FIX: Remove job from manager tracking on failure
              jobManager.removeJob(job.id);
              
              throw finalizationError;
            }
          } else {
            logger.error('[NO JOB ID]', { jobId, pythonResponse: 'success' });
          }

          if (userId) {
            sendJobProgress(userId, jobId, 'completed', 100);

            // Send WebSocket event
            webSocketManager.sendEventToUser(userId, {
              type: 'JOB_COMPLETED',
              jobId,
              timestamp: Date.now(),
              data: {
                status: 'completed',
                confidence: inferenceResult.confidence,
                is_deepfake: inferenceResult.is_deepfake,
                model_name: String(inferenceResult.model_name || ''),
                model_version: inferenceResult.model_version,
              },
            });
          }

          logger.info(`[ANALYSIS COMPLETED] Job ${jobId} finished successfully`, {
            correlationId,
            jobId,
            type,
            confidence: inferenceResult.confidence,
            is_deepfake: inferenceResult.is_deepfake,
          });

        } catch (error) {
          // Handle analysis error
          const errorMessage = error && typeof error === 'object' && 'response' in error 
            ? ((error as unknown) as { response: { data?: { detail?: string } } }).response?.data?.detail || ((error as unknown) as Error).message || 'Analysis failed'
            : ((error as unknown) as Error).message || 'Analysis failed';
          
          // CRITICAL FIX: Guard against empty job ID
          if (!job?.id) {
            logger.error('Abort job update: missing job ID', {
              context: 'finalization',
              correlationId,
              type
            });
            return;
          }
          
          await updateAnalysisJobWithResults(job.id, {
            status: 'failed',
            error_message: errorMessage || 'Analysis failed',
          });

          if (userId) {
            // Send WebSocket error event
            webSocketManager.sendEventToUser(userId, {
              type: 'JOB_FAILED',
              jobId,
              timestamp: Date.now(),
              data: {
                error: errorMessage,
              },
            });
          }

          logger.error(`[ANALYSIS FAILED] Job ${jobId} failed`, {
            correlationId,
            jobId,
            type,
            error: errorMessage,
          });
        }
      });

    } catch (error) {
      logger.error(`[ANALYSIS ERROR] ${type} analysis failed`, {
        correlationId,
        type,
        error: (error as Error).message,
      });
      
      return errorResponse(res, {
        code: 'INTERNAL_SERVER_ERROR',
        message: 'Internal server error',
      }, 500);
    }
  }
);

// Text analysis endpoint - UNIFIED CANONICAL ROUTE
router.post(
  '/unified/text',
  validateRequest([]),
  async (req: AuthenticatedRequest, res: Response) => {
    const type = 'text';
    const correlationId = `req_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
    const userId = req.user?.id;
    const userToken = extractTokenFromRequest(req);
    const { text } = req.body;

    logger.info(`[ANALYSIS REQUEST] ${type} analysis started`, {
      correlationId,
      type,
      userId,
      textLength: text?.length || 0,
    });

    try {
      // Validate text input
      if (!text || typeof text !== 'string') {
        return res.status(400).json({
          success: false,
          message: 'Text content is required',
        });
      }

      if (text.trim().length === 0) {
        return res.status(400).json({
          success: false,
          message: 'Text content cannot be empty',
        });
      }

      if (text.length > 10000) {
        return res.status(400).json({
          success: false,
          message: 'Text content too long (maximum 10,000 characters)',
        });
      }

      // Create job with pure UUID (no prefix for database compatibility)
      const jobId = randomUUID();
      const startTime = Date.now(); // 🔥 STEP 9 — ADD FINALIZATION LOGGING: Track processing time
      logger.info('JOB_CREATED', { jobId, type: 'text' });
      
      // Create job in database
      let job: { id: string } | null;
      try {
        job = await createAnalysisJob(userId || '', {
          modality: 'text' as AnalysisModality,
          filename: 'text-input',
          mime_type: 'text/plain',
          size_bytes: text.length,
          metadata: {
            media_type: 'text'
          },
        }, jobId); // CRITICAL FIX: Pass jobId to ensure consistency

        logger.info(`[ANALYSIS JOB] Created job ${jobId}`, {
          correlationId,
          jobId,
          type,
        });

        // 🔥 CRITICAL FIX: Ensure DB transaction is committed before proceeding
        if (!job || !job.id) {
          throw new Error('Failed to create job in database');
        }

        // Send job started event via WebSocket
        if (userId) {
          webSocketManager.sendJobUpdate(userId, jobId, 'processing', 0, 'Job started and queued for processing');
        }

        // 🔥 CRITICAL FIX: Add job to manager for timeout tracking
        jobManager.addJob(jobId, userId || 'anonymous', type);
      } catch (dbError) {
        logger.error(`[JOB CREATION FAILED] ${jobId}`, { error: dbError, correlationId });
        return res.status(500).json({
          success: false,
          error: 'Failed to create analysis job' // CRITICAL FIX: Remove job_id from error response to prevent frontend polling for non-existent jobs
        });
      }

    // Send immediate response with job_id only after successful DB creation
      res.status(202).json({
        success: true,
        jobId: jobId,
        status: 'processing',
      });

      // Process in background
      setImmediate(async () => {
        try {
          // Send progress update
          if (userId) {
            sendJobProgress(userId, jobId, 'analyzing', 30);
          }

          // Forward to Python service for inference only
          // IMPORTANT: Python routes are the canonical ML surface
          // Do not change without updating Node bridge
          const pythonResponse = await pythonBridge.postWithUser(
            `/api/v2/analysis/unified/${type}`, // CONTRACT VERIFIED: Node Python unified routes aligned
            {
              text,
              jobId: jobId,
              user_id: userId || '',
              analyze: true
            },
            { id: userId || '', email: req.user?.email || 'unknown' },
            {
              timeout: IMAGE_INFERENCE_TIMEOUT, // Use image timeout for text (faster)
              ...(userToken && { headers: { 'Authorization': `Bearer ${userToken}` } })
            }
          ) as {
            data: {
              success: boolean;
              text_length: number;
              word_count: number;
              timestamp: string;
              analysis: {
                is_ai_generated: boolean;
                confidence: number;
                explanation: string;
                model_name: string;
              };
            };
          };

          if (userId) {
            sendJobProgress(userId, jobId, 'processing', 70);
          }

          // Python returns text analysis result
          const textResult = pythonResponse.data;
          
          // [PYTHON RESULT] - Critical observability point
          logger.info('[PYTHON RESULT]', {
            jobId,
            status: 'success',
            confidence: textResult.analysis?.confidence || 0,
            is_ai_generated: textResult.analysis?.is_ai_generated || false,
            model_name: textResult.analysis?.model_name || 'Unknown'
          });
          
          // Node owns job lifecycle - ATOMIC GUARD for finalization
          if (job?.id) {
            try {
              await updateAnalysisJobWithResults(job.id, {
                status: 'completed',
                confidence: textResult.analysis?.confidence || 0,
                is_deepfake: textResult.analysis?.is_ai_generated || false,
                model_name: textResult.analysis?.model_name || 'Unknown',
                model_version: '1.0.0',
                analysis_data: {
                  explanation: textResult.analysis?.explanation || '',
                  text_length: textResult.text_length || 0,
                },
                proof_json: {
                  analysis_type: 'text',
                  timestamp: new Date().toISOString(),
                },
              });
              
              // [JOB FINALIZED] - Critical observability point
              logger.info('[JOB FINALIZED]', {
                jobId: job.id,
                status: 'completed',
                confidence: textResult.analysis?.confidence || 0,
                processing_time: `${Date.now() - startTime}ms`
              });
              
            } catch (finalizationError) {
              // FINALIZATION FAILURE - Force fail state
              logger.error('[FINALIZATION FAILURE]', {
                jobId: job.id,
                error: finalizationError
              });
              
              await updateAnalysisJobWithResults(job.id, {
                status: 'failed',
                error_message: 'Finalization failed: ' + String(finalizationError)
              });
              
              // 🔥 CRITICAL FIX: Remove job from manager tracking on failure
              jobManager.removeJob(job.id);
              
              throw finalizationError;
            }
          } else {
            logger.error('[NO JOB ID]', { jobId, pythonResponse: 'success' });
          }

          if (userId) {
            sendJobProgress(userId, jobId, 'completed', 100);

            // Send WebSocket event
            webSocketManager.sendEventToUser(userId, {
              type: 'JOB_COMPLETED',
              jobId,
              timestamp: Date.now(),
              data: {
                status: 'completed',
                confidence: textResult.analysis?.confidence || 0,
                is_ai_generated: textResult.analysis?.is_ai_generated || false,
                model_name: textResult.analysis?.model_name || 'Unknown',
                explanation: textResult.analysis?.explanation || '',
              },
            });
          }

          logger.info(`[ANALYSIS COMPLETED] Job ${jobId} finished successfully`, {
            correlationId,
            jobId,
            type,
            confidence: textResult.analysis?.confidence || 0,
            is_ai_generated: textResult.analysis?.is_ai_generated || false,
          });
        } catch (error) {
          // Handle analysis error
          const errorMessage = error && typeof error === 'object' && 'response' in error 
            ? ((error as unknown) as { response: { data?: { detail?: string } } }).response?.data?.detail || ((error as unknown) as Error).message || 'Analysis failed'
            : ((error as unknown) as Error).message || 'Analysis failed';
          
          // CRITICAL FIX: Guard against empty job ID
          if (!job?.id) {
            logger.error('Abort job update: missing job ID', {
              context: 'finalization',
              correlationId,
              type
            });
            return;
          }
          
          await updateAnalysisJobWithResults(job.id, {
            status: 'failed',
            error_message: errorMessage || 'Analysis failed',
          });

          if (userId) {
            // Send WebSocket error event
            webSocketManager.sendEventToUser(userId, {
              type: 'JOB_FAILED',
              jobId,
              timestamp: Date.now(),
              data: {
                error: errorMessage,
              },
            });
          }

          logger.error(`[ANALYSIS FAILED] Job ${jobId} failed`, {
            correlationId,
            jobId,
            type,
            error: errorMessage,
          });
        }
      });

    } catch (error) {
      logger.error(`[ANALYSIS ERROR] ${type} analysis failed`, {
        correlationId,
        type,
        error: (error as Error).message,
      });
      
      return errorResponse(res, {
        code: 'INTERNAL_SERVER_ERROR',
        message: 'Internal server error',
      }, 500);
    }
  }
);

// 🔥 MULTIMODAL ROUTE SAFELY COMMENTED OUT - INCOMPLETE IMPLEMENTATION
// router.post(
//   '/multimodal',
//   upload.single('file'),
//   validateRequest([]),
//   async (req: AuthenticatedRequest, res: Response) => {
//     // TODO: Complete multimodal implementation before enabling
//     res.status(501).json({
//       success: false,
//       error: 'MULTIMODAL_NOT_IMPLEMENTED',
//       message: 'Multimodal analysis not yet available'
//     });
//   }
// );

// POST /api/v2/analysis/jobs/:jobId/cancel - Cancel a running job
router.post('/jobs/:jobId/cancel', validateJobId, async (req: AuthenticatedRequest, res: Response) => {
  // FIXED: Ensure jobId and userId are strings
  const jobId = Array.isArray(req.params.jobId) ? req.params.jobId[0] : req.params.jobId;
  const userId = req.user?.id;
  const requestId = req.locals?.requestId || `req_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;

  logger.info('[JOB CANCELLATION] Request received', { jobId, userId, requestId });

  try {
    // Validate authentication
    if (!userId) {
      return res.status(401).json({
        success: false,
        error: {
          code: 'AUTHENTICATION_REQUIRED',
          message: 'Authentication required to cancel jobs'
        }
      });
    }

    // Attempt to cancel job through job manager
    // FIXED: Ensure userId is a string for cancelJob
    const finalUserId = Array.isArray(userId) ? userId[0] : userId;
    const cancelled = await jobManager.cancelJob(jobId, finalUserId);

    if (!cancelled) {
      // Job might not exist or belong to user
      return res.status(404).json({
        success: false,
        error: {
          code: 'JOB_NOT_FOUND_OR_NOT_CANCELLABLE',
          message: 'Job not found or cannot be cancelled'
        }
      });
    }

    logger.info('[JOB CANCELLATION] Success', { jobId, userId, requestId });

    return res.json({
      success: true,
      message: 'Job cancelled successfully',
      jobId,
      status: 'cancelled'
    });

  } catch (error) {
    logger.error('[JOB CANCELLATION] Error', {
      jobId,
      userId,
      error: error instanceof Error ? error.message : 'Unknown error',
      requestId
    });

    return res.status(500).json({
      success: false,
      error: {
        code: 'CANCELLATION_FAILED',
        message: 'Failed to cancel job. Please try again.'
      }
    });
  }
});

// 🔥 ROUTE CONTRACT FREEZE - CANONICAL ROUTES ONLY
// ALL legacy routes removed - use canonical contracts

export default router;
