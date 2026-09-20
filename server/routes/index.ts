import { Router, Request, Response } from 'express';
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
import { authenticateToken, optionalAuth } from '../middleware/auth.middleware';
import { authRouter } from './auth';
import { websocketRouter } from './websocket';
import { statsRouter } from './stats';
import fs from 'fs';
import path from 'path';

interface ExtendedRequest extends Request {
  id?: string;
}

const uploadDir = path.join(process.cwd(), 'uploads', 'temp');
if (!fs.existsSync(uploadDir)) {
  fs.mkdirSync(uploadDir, { recursive: true });
}

// Global API router
export const apiRouter = Router();

// Version 2 API router (current)
export const v2Router = Router();

const router = Router();

// Root API handler
apiRouter.get('/', (req: Request, res: Response) => {
  res.json({
    name: 'SatyaAI API Gateway',
    version: '2.0.0',
    status: 'operational',
    documentation: '/api/v2/docs',
    endpoints: {
      auth: '/api/v2/auth',
      analysis: '/api/v2/analysis',
      dashboard: '/api/v2/dashboard',
      history: '/api/v2/history',
      chat: '/api/v2/chat',
      results: '/api/v2/results',
      stats: '/api/v2/stats',
      health: '/api/v2/health'
    },
    timestamp: new Date().toISOString()
  });
});

// Health check routes (PUBLIC - NO AUTH)
v2Router.use('/health', healthRouter);

// Authentication routes (PUBLIC - rate limited internally)
v2Router.use('/auth', authRouter);

// Stats routes (PUBLIC - for system metrics)
v2Router.use('/stats', statsRouter);

// Dashboard routes (PROTECTED)
v2Router.use('/dashboard', authenticateToken, dashboardRouter);

// Analysis routes (OPTIONAL AUTH - user-aware when token present)
v2Router.use('/analysis', optionalAuth, analysisRouter);
v2Router.use('/analyze', optionalAuth, analysisRouter);

// History routes (OPTIONAL AUTH - returns user history if token present, empty array if guest)
v2Router.use('/history', optionalAuth, historyRouter);

// Chat routes (OPTIONAL AUTH - supports guest and logged in chat)
v2Router.use('/chat', optionalAuth, chatRouter);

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

// WebSocket route (PROTECTED)
v2Router.use('/ws', authenticateToken, websocketRouter);

// Versioned API routes
router.use('/', v2Router);

// Default version (v2)
router.use('/api', (req, res) => {
  const pathname = req.originalUrl.replace(/^\/api/, '');
  const newUrl = `/api/v2${pathname}`;
  
  if (req.method === 'GET') {
    return res.redirect(302, newUrl);
  }
  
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

// 404 handler for API routes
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

// 404 handler for all other routes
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

// Main router with v2 prefix
router.use('/v2', v2Router);

export { router as routes };
