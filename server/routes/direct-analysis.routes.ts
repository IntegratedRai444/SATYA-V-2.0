import { Router, Request, Response } from 'express';
import multer, { FileFilterCallback } from 'multer';
import { pythonBridge } from '../services/python-http-bridge';
import FormData from 'form-data';
import { randomUUID } from 'crypto';
import { AuthenticatedRequest } from '../types/auth';
import { requireAuth } from '../middleware/auth.middleware';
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

// Create router
const router = Router();

// File filter for multer
const fileFilter = (req: Request, file: FileWithBuffer, cb: FileFilterCallback) => {
  const allowedTypes = ['image/jpeg', 'image/png', 'image/webp', 'image/gif'];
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
    fileSize: 50 * 1024 * 1024, // 50MB
  },
  fileFilter,
});

// 🔧 DIRECT ANALYSIS ENDPOINT - SYNCHRONOUS RESPONSE
router.post('/analysis/direct/:type',
  requireAuth,
  upload.single('file'),
  async (req: AuthenticatedRequest, res: Response) => {
    const correlationId = req.headers['x-request-id'] as string || randomUUID();
    const userId = req.user?.id;
    const type = req.params.type as AnalysisModality;
    const file = req.file as FileWithBuffer;

    console.log('🔥 DIRECT ANALYSIS STARTED', { correlationId, type, filename: file?.originalname });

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
      const validTypes = ['image', 'video', 'audio', 'text'];
      if (!validTypes.includes(type)) {
        return res.status(400).json({
          success: false,
          error: `Invalid analysis type: ${type}`,
          requestId: correlationId
        });
      }

      console.log('📤 Sending to Python service...');

      // Forward to Python service DIRECTLY (no async job)
      const formData = new FormData();
      formData.append('file', file.buffer, {
        filename: file.originalname,
        contentType: file.mimetype
      });
      formData.append('filename', file.originalname);
      formData.append('mime_type', file.mimetype);
      formData.append('user_id', userId || 'anonymous');
      formData.append('request_id', correlationId);

      console.log('⏳ Waiting for Python response...');

      // Call Python service synchronously
      const pythonResponse = await pythonBridge.post(`/ml/analyze/${type}`, formData, {
        headers: {
          'x-user-id': userId || 'anonymous',
          'x-request-id': correlationId
        },
        timeout: 120000 // 2 minutes
      });

      console.log('✅ Python response received:', pythonResponse);

      // Return DIRECT result (no job system)
      return res.status(200).json({
        success: true,
        data: (pythonResponse as any).data || pythonResponse,
        requestId: correlationId,
        processingTime: Date.now() - Date.now()
      });

    } catch (error) {
      console.error('❌ Direct analysis failed:', error);
      return res.status(500).json({
        success: false,
        error: 'Analysis failed',
        requestId: correlationId,
        details: error instanceof Error ? error.message : 'Unknown error'
      });
    }
  }
);

export default router;
