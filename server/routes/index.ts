import { Router, Request, Response, NextFunction } from 'express';
import healthRouter from './health';
import analysisRouter from './analysis.routes';
import { dashboardRouter } from './dashboard.routes';
import { historyRouter } from './history';
import { chatRouter } from './chat';
import { notificationsRouter } from './notifications';
import { userRouter } from './user';
import { resultsRouter } from './results.routes';
import { modelsRouter } from './models.routes';
import { getSystemMetrics } from './system-metrics';
import { createApiError } from '../middleware/api-version';
import { authenticateToken } from '../middleware/auth.middleware';
import { authRouter } from './auth';
import { websocketRouter } from './websocket';
import jobStatusRouter from './job-status.routes';
import { statsRouter } from './stats';
import multer from 'multer';
import FormData from 'form-data';
import axios from 'axios';

interface ExtendedRequest extends Request {
  id?: string;
}

// Configure multer for memory storage with better error handling
const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 100 * 1024 * 1024, // 100MB
    files: 1, // Limit to 1 file per request
    fieldSize: 100 * 1024 * 1024, // 100MB field size
  },
  fileFilter: (req, file, cb) => {
    // Allow all file types for now, validation will happen in the route
    cb(null, true);
  },
});

const router = Router();

// Health check route (unversioned)
router.use('/health', healthRouter);

// API v2 Routes
const v2Router = Router();

// Health routes (PUBLIC)
v2Router.use('/health', healthRouter);

// Auth routes (PUBLIC - for login, register, etc.)
v2Router.use('/auth', authRouter);

// Stats routes (PUBLIC - for system metrics)
v2Router.use('/stats', statsRouter);

// Dashboard routes (PROTECTED)
v2Router.use('/dashboard', authenticateToken, dashboardRouter);

// Test route without authentication
v2Router.get('/test', (req: Request, res: Response, next: NextFunction) => {
  res.json({ message: 'Test route working', timestamp: new Date().toISOString() });
});

// Direct simple health check for load balancers
v2Router.get('/health/simple', (req: Request, res: Response) => {
  res.json({
    status: 'ok',
    timestamp: new Date().toISOString(),
    version: '2.0.0-PRODUCTION',
    uptime: process.uptime() * 1000
  });
});

// Test analysis route without authentication for ML testing
v2Router.post('/test-ml-analysis', upload.single('file'), async (req: Request, res: Response, next: NextFunction) => {
  try {
    console.log('🔍 ML Test upload request received:', {
      headers: req.headers,
      'content-type': req.headers['content-type'],
      'content-length': req.headers['content-length'],
      file: req.file ? {
        originalname: req.file.originalname,
        mimetype: req.file.mimetype,
        size: req.file.size
      } : 'missing'
    });

    if (!req.file) {
      return res.status(400).json({
        success: false,
        error: 'No file provided'
      });
    }

    // Validate file type
    const allowedTypes = ['image/png', 'image/jpeg', 'image/webp', 'image/gif'];
    if (!allowedTypes.includes(req.file.mimetype)) {
      return res.status(400).json({
        success: false,
        error: 'Invalid file type',
        details: {
          providedType: req.file.mimetype,
          allowedTypes
        }
      });
    }

    console.log('✅ ML Test file validation passed, forwarding to Python service');

    // Forward to Python ML service
    const formData = new FormData();
    formData.append('file', req.file.buffer, {
      filename: req.file.originalname,
      contentType: req.file.mimetype,
    });
    formData.append('job_id', 'test-ml-' + Date.now());
    formData.append('user_id', 'test-user');

    try {
      const pythonResponse = await (axios as any).post(
        'http://localhost:8000/api/v2/analysis/unified/image',
        formData,
        {
          headers: {
            ...formData.getHeaders(),
            'x-user-id': 'test-user',
            'x-request-id': 'test-ml-' + Date.now(),
          },
          timeout: 60000,
        }
      );

      console.log('✅ Python ML service response:', {
        status: pythonResponse.status,
        hasData: !!pythonResponse.data
      });

      res.status(200).json({
        success: true,
        message: 'ML analysis completed',
        data: pythonResponse.data
      });
    } catch (pythonError) {
      console.error('❌ Python ML service error:', pythonError);
      res.status(503).json({
        success: false,
        error: 'ML service unavailable',
        details: pythonError instanceof Error ? pythonError.message : 'Unknown error'
      });
    }
  } catch (error) {
    console.error('ML Test upload error:', error);
    res.status(500).json({
      success: false,
      error: 'ML test failed',
      details: error instanceof Error ? error.message : 'Unknown error'
    });
  }
});

// Simple test endpoint without multer
v2Router.post('/simple-test', (req: Request, res: Response) => {
  console.log('🔍 Simple test endpoint reached');
  res.status(200).json({
    success: true,
    message: 'Simple test endpoint working',
    timestamp: new Date().toISOString()
  });
});

// Test analysis route without authentication
v2Router.post('/test-analysis/image', upload.single('file'), (req: Request, res: Response) => {
  try {
    console.log('🔍 Test upload request received:', {
      headers: req.headers,
      'content-type': req.headers['content-type'],
      'content-length': req.headers['content-length'],
      file: req.file ? {
        originalname: req.file.originalname,
        mimetype: req.file.mimetype,
        size: req.file.size
      } : 'missing'
    });

    if (!req.file) {
      return res.status(400).json({
        success: false,
        error: 'No file provided'
      });
    }

    // Validate file type
    const allowedTypes = ['image/png', 'image/jpeg', 'image/webp', 'image/gif'];
    if (!allowedTypes.includes(req.file.mimetype)) {
      return res.status(400).json({
        success: false,
        error: 'Invalid file type',
        details: {
          providedType: req.file.mimetype,
          allowedTypes
        }
      });
    }

    // Validate file size
    if (req.file.size > 100 * 1024 * 1024) {
      return res.status(413).json({
        success: false,
        error: 'File too large',
        details: {
          size: req.file.size,
          maxSize: 100 * 1024 * 1024
        }
      });
    }

    console.log('✅ File validation passed:', {
      filename: req.file.originalname,
      mimetype: req.file.mimetype,
      size: req.file.size
    });

    res.status(200).json({
      success: true,
      message: 'File upload successful',
      data: {
        filename: req.file.originalname,
        mimetype: req.file.mimetype,
        size: req.file.size,
        jobId: 'test-' + Date.now()
      }
    });
  } catch (error) {
    console.error('Test upload error:', error);
    res.status(500).json({
      success: false,
      error: 'Test upload failed',
      details: error instanceof Error ? error.message : 'Unknown error'
    });
  }
});

// Multer error handling middleware
v2Router.use((error: Error, req: Request, res: Response, next: NextFunction) => {
  if (error instanceof multer.MulterError) {
    if (error.code === 'LIMIT_FILE_SIZE') {
      return res.status(413).json({
        success: false,
        error: 'File too large',
        details: {
          maxSize: '100MB'
        }
      });
    }
    if (error.code === 'LIMIT_FILE_COUNT') {
      return res.status(400).json({
        success: false,
        error: 'Too many files',
        details: 'Only 1 file is allowed per request'
      });
    }
    if (error.code === 'LIMIT_UNEXPECTED_FILE') {
      return res.status(400).json({
        success: false,
        error: 'Unexpected file field',
        details: 'File field name does not match expected name'
      });
    }
    return res.status(400).json({
      success: false,
      error: 'File upload error',
      details: error.message
    });
  }
  next(error);
});

// History routes (PROTECTED)
v2Router.use('/history', authenticateToken, historyRouter);

// Analysis routes (PROTECTED)
v2Router.use('/analysis', authenticateToken, analysisRouter);
v2Router.use('/analyze', authenticateToken, analysisRouter);
v2Router.use('/job', authenticateToken, jobStatusRouter);

// Chat routes (PROTECTED)
v2Router.use('/chat', authenticateToken, chatRouter);

// Notifications routes (PROTECTED)
v2Router.use('/notifications', authenticateToken, notificationsRouter);

// User routes (PROTECTED)
v2Router.use('/user', authenticateToken, userRouter);

// Results routes (PROTECTED)
v2Router.use('/results', authenticateToken, resultsRouter);

// Models routes (PUBLIC - for model info)
v2Router.use('/models', modelsRouter);

// System metrics route (PROTECTED - for admin monitoring)
v2Router.use('/system', authenticateToken, getSystemMetrics);

// Note: WebSocket connections are handled directly by the WebSocket server
// at /api/v2/dashboard/ws - no Express route needed

// Versioned API routes
router.use('/', v2Router);

// Default version (v2)
router.use('/api', (req, res) => {
  // Redirect to the latest version
  const pathname = req.originalUrl.replace(/^\/api/, '');
  const newUrl = `/api/v2${pathname}`;
  
  // If this is a GET request, do a 302 redirect
  if (req.method === 'GET') {
    return res.redirect(302, newUrl);
  }
  
  // For non-GET requests, return a 400 with the correct URL
  res.status(400).json(createApiError(
    `API version is required. Use ${newUrl}`,
    400,
    'API_VERSION_REQUIRED',
    { 
      current_version: 'v2',
      supported_versions: ['v2'],
      docs: 'https://docs.satyaai.com/api/versions'
    }
  ));
});

// Root path redirect
router.get('/', (req: Request, res: Response) => {
  res.redirect('/api');
});

// REMOVED: Contract logger - No more deprecated routes
// REMOVED: Legacy redirect logic - Frontend must use canonical routes directly

// 404 handler for API routes (must be after all other routes)
router.use('/api', (req: ExtendedRequest, res: Response) => {
  res.status(404).json({
    error: {
      code: 'NOT_FOUND',
      message: `Cannot ${req.method} ${req.originalUrl}`,
      request_id: req.id,
      timestamp: new Date().toISOString(),
      docs: 'https://docs.satyaai.com/api/errors/NOT_FOUND'
    }
  });
});

// 404 handler for all other routes (must be the last route)
router.use((req: Request, res: Response) => {
  res.status(404).send(`
    <!DOCTYPE html>
    <html>
      <head>
        <title>404 Not Found</title>
        <style>
          body { font-family: Arial, sans-serif; text-align: center; padding: 50px; }
          h1 { color: #333; }
          p { color: #666; }
          a { color: #0066cc; text-decoration: none; }
        </style>
      </head>
      <body>
        <h1>404 - Page Not Found</h1>
        <p>The requested URL ${req.originalUrl} was not found on this server.</p>
        <p><a href="/">Go to Homepage</a> | <a href="/api">API Documentation</a></p>
      </body>
    </html>
  `);
});

// WebSocket route (PROTECTED)
v2Router.use('/ws', authenticateToken, websocketRouter);

// API v2 Routes export
export { v2Router };

// Main router with v2 prefix
router.use('/v2', v2Router);

export { router as routes };
