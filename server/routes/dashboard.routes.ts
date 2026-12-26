import { Router, Response, Request } from 'express';
import { getSupabaseClient } from '../lib/supabase';
import { logger } from '../config/logger';
import rateLimit from 'express-rate-limit';
import { authenticateToken } from '../middleware/auth.middleware';
import { parseAnalysisResult } from '../utils/result-parser';
import { AuthenticatedRequest } from '../types/auth';

// Centralized table constant to prevent schema drift
const ANALYSIS_TABLE = 'tasks';

const router = Router();

// Rate limiter for dashboard endpoints
const dashboardRateLimit = rateLimit({
  windowMs: 15 * 60 * 1000, // 15 minutes
  max: 100, // 100 requests per window per IP
  message: 'Too many dashboard requests, please try again later',
  standardHeaders: true,
  legacyHeaders: false,
});

// 🔥 PRODUCTION: Enhanced auth middleware - ALWAYS REQUIRE AUTH
const checkAuth = (req: Request, res: Response, next: (err?: unknown) => void) => {
  // Always require authentication - remove development bypass
  return authenticateToken(req, res, next);
};

// GET /api/v2/dashboard/stats - Get dashboard statistics
// eslint-disable-next-line @typescript-eslint/no-explicit-any
router.get('/stats', dashboardRateLimit, checkAuth, async (req: AuthenticatedRequest, res: Response) => {
  try {
    // 🔥 PRODUCTION: Enhanced user detection
    let userId = req.user?.id;
    const supabase = req.supabase!;
    
    if (!userId) {
      return res.status(401).json({
        success: false,
        error: 'Unauthorized - No valid user session found'
      });
    }
    
    // 🔥 PRODUCTION: Log user access
    logger.info('[DASHBOARD_STATS] User access', {
      userId: userId,
      hasUserInReq: !!req.user,
      hasUserInAuth: !!userId
    });

    // 🔥 PRODUCTION: Null-safe database query with proper error handling
    let tasks: Array<{
      id: string;
      result: unknown;
      type: string;
      created_at: string;
      file_name?: string;
    }> = [];
    try {
      const { data: tasksData, error: tasksError } = await supabase
        .from(ANALYSIS_TABLE)
        .select('id, result, type, created_at, file_name')
        .eq('user_id', userId)
        .eq('type', 'analysis')
        .is('deleted_at', null) // 🔥 CRITICAL: Add soft delete filter
        .order('created_at', { ascending: false })
        .limit(1000);

      if (tasksError) {
        logger.error('[DASHBOARD_STATS] Database query failed', {
          userId,
          error: tasksError.message,
          code: tasksError.code
        });
        // Return safe fallback instead of throwing
        tasks = [];
      }

      tasks = tasksData || [];
    } catch (dbError) {
      logger.error('[DASHBOARD_STATS] Unexpected database error', {
        userId,
        error: dbError instanceof Error ? dbError.message : 'Unknown error'
      });
      // Return safe fallback instead of throwing
      tasks = [];
    }

    // Calculate statistics with safe defaults and null safety
    const totalAnalyses = tasks?.length || 0;
    
    // Safely parse results to prevent crashes
    const parsedResults = tasks?.map(task => {
      try {
        return parseAnalysisResult(task.result);
      } catch (error) {
        logger.warn('Failed to parse analysis result', { 
          taskId: task.id, 
          error: error instanceof Error ? error.message : 'Unknown error'
        });
        return { prediction: 'inconclusive', confidence: 0, reasoning: 'Parse error' };
      }
    }) || [];
    
    const deepfakeDetected = parsedResults.filter(r => r.prediction === 'fake').length;
    const realDetected = parsedResults.filter(r => r.prediction === 'real').length;
    
    // Calculate average confidence with safe defaults
    const validConfidences = parsedResults.filter(r => r.confidence > 0);
    const avgConfidence = validConfidences.length > 0 
      ? validConfidences.reduce((sum, r) => sum + r.confidence, 0) / validConfidences.length 
      : 0;

    // Get last 7 days activity with safe defaults
    const sevenDaysAgo = new Date();
    sevenDaysAgo.setDate(sevenDaysAgo.getDate() - 7);
    
    const last7Days = [];
    for (let i = 6; i >= 0; i--) {
      const date = new Date();
      date.setDate(date.getDate() - i);
      const dateStr = date.toISOString().split('T')[0];
      
      const dayCount = tasks?.filter((task: { created_at?: string }) => {
        const taskDate = new Date(task.created_at || '').toISOString().split('T')[0];
        return taskDate === dateStr;
      }).length || 0;
      
      last7Days.push({
        date: dateStr,
        count: dayCount
      });
    }

    const stats = {
      totalAnalyses: totalAnalyses || 0,
      authenticMedia: realDetected || 0,
      manipulatedMedia: deepfakeDetected || 0,
      uncertainAnalyses: 0, // Calculate if needed
      avgConfidence: Math.round(avgConfidence * 100) / 100,
      last_7_days: last7Days || []
    };

    res.json({
      success: true,
      data: stats
    });
  } catch (error: unknown) {
    const errorMessage = error instanceof Error ? error.message : 'Failed to fetch dashboard statistics';
    logger.error('Dashboard stats error:', error);
    res.status(500).json({
      success: false,
      error: errorMessage
    });
  }
});

// GET /api/v2/dashboard/analytics - Get user analytics (alias for user/analytics)
// eslint-disable-next-line @typescript-eslint/no-explicit-any
router.get('/analytics', dashboardRateLimit, async (req: AuthenticatedRequest, res: Response) => {
  try {
    const userId = req.user?.id;
    const supabase = req.supabase!;
    if (!userId) {
      return res.status(401).json({
        success: false,
        error: 'User not authenticated'
      });
    }

    // Get user's analysis data
    const { data: tasks, error: tasksError } = await supabase
      .from(ANALYSIS_TABLE)
      .select('id, type, created_at, file_name, result')
      .eq('user_id', userId)
      .eq('type', 'analysis')
      .is('deleted_at', null) // 🔥 CRITICAL: Add soft delete filter
      .order('created_at', { ascending: false })
      .limit(100); // Recent 50 activities

    if (tasksError) {
      logger.error('Dashboard analytics error:', tasksError);
      return res.status(500).json({
        success: false,
        error: 'Failed to fetch user analytics'
      });
    }

    // Calculate usage by type
    const usageByType = {
      image: tasks?.filter(t => t.type === 'image').length || 0,
      audio: tasks?.filter(t => t.type === 'audio').length || 0,
      video: tasks?.filter(t => t.type === 'video').length || 0,
      multimodal: tasks?.filter(t => t.type === 'multimodal').length || 0,
      webcam: tasks?.filter(t => t.type === 'webcam').length || 0
    };

    // Format recent activity with safe parsing
    const recentActivity = tasks?.map(task => {
      try {
        const parsedResult = parseAnalysisResult(task.result);
        return {
          id: task.id,
          modality: task.type,
          created_at: task.created_at,
          confidence: parsedResult.confidence,
          is_deepfake: parsedResult.prediction === 'fake',
          prediction: parsedResult.prediction,
          reasoning: parsedResult.reasoning,
          file_name: task.file_name || 'Unknown'
        };
      } catch (error) {
        logger.warn('Failed to format activity item', { 
          taskId: task.id, 
          error: error instanceof Error ? error.message : 'Unknown error'
        });
        return {
          id: task.id,
          modality: task.type,
          created_at: task.created_at,
          confidence: 0,
          is_deepfake: false,
          prediction: 'inconclusive',
          reasoning: 'Parse error',
          file_name: task.file_name || 'Unknown'
        };
      }
    }) || [];

    const analytics = {
      usage_by_type: usageByType,
      recent_activity: recentActivity
    };

    res.json({
      success: true,
      analytics
    });
  } catch (error: unknown) {
    const errorMessage = error instanceof Error ? error.message : 'Failed to fetch user analytics';
    logger.error('Dashboard analytics error:', error);
    res.status(500).json({
      success: false,
      error: errorMessage
    });
  }
});

// GET /api/v2/dashboard/recent-activity - Get recent user activity
// eslint-disable-next-line @typescript-eslint/no-explicit-any
router.get('/recent-activity', authenticateToken, dashboardRateLimit, async (req: AuthenticatedRequest, res: Response) => {
  try {
    const userId = req.user?.id;
    const supabase = req.supabase!;
    
    // Get recent analysis activities (last 10)
    const { data: activities, error: activitiesError } = await supabase
      .from(ANALYSIS_TABLE)
      .select('id, type, modality, result, created_at, file_name, confidence_score, report_code')
      .eq('user_id', userId)
      .eq('type', 'analysis')
      .is('deleted_at', null) // 🔥 CRITICAL: Add soft delete filter
      .order('created_at', { ascending: false })
      .limit(10);

    if (activitiesError) {
      logger.error('[DB] Recent activity query failed:', activitiesError);
      return res.status(500).json({
        success: false,
        error: 'Database query failed'
      });
    }

    const formattedScans = (activities || []).map(task => {
      const parsed = parseAnalysisResult(task.result);
      return {
        id: task.id,
        filename: task.file_name || 'Unknown',
        type: task.modality || task.type || 'image',
        confidenceScore: task.confidence_score !== undefined && task.confidence_score !== null 
          ? task.confidence_score 
          : parsed.confidence,
        result: parsed.prediction === 'fake' ? 'deepfake' : parsed.prediction === 'real' ? 'authentic' : 'suspicious',
        createdAt: task.created_at,
        reportCode: task.report_code
      };
    });

    res.json({
      success: true,
      data: {
        recentScans: formattedScans,
        activities: activities || []
      }
    });
  } catch (error) {
    logger.error('[ERROR] Recent activity endpoint error:', error);
    res.status(500).json({
      success: false,
      error: 'Internal server error'
    });
  }
});

export { router as dashboardRouter };
