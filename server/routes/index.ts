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
import { statsRouter } from './stats';
import multer from 'multer';
import FormData from 'form-data';
import axios from 'axios';

interface ExtendedRequest extends Request {
  id?: string;
}

// Configure multer for disk storage with better error handling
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

// Analysis routes (PROTECTED)
v2Router.use('/analysis', authenticateToken, analysisRouter);
v2Router.use('/analyze', authenticateToken, analysisRouter);

// History routes (PROTECTED)
v2Router.use('/history', authenticateToken, historyRouter);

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
