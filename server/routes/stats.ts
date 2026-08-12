import { Router, Request, Response } from 'express';
import { getSupabaseClient } from '../lib/supabase';
import { authenticateToken } from '../middleware/auth.middleware';

const router = Router();

// Get system statistics
router.get('/stats', authenticateToken, async (req: Request, res: Response) => {
  try {
    const supabase = getSupabaseClient();
    
    // Get basic statistics from database
    const [
      tasksResult,
      usersResult
    ] = await Promise.all([
      supabase.from('tasks').select('id', { count: 'exact', head: true }),
      supabase.from('users').select('id', { count: 'exact', head: true })
    ]);
    
    const stats = {
      overview: {
        total_tasks: tasksResult.count || 0,
        total_users: usersResult.count || 0,
        total_analyses: tasksResult.count || 0
      },
      system: {
        uptime: process.uptime(),
        memory_usage: process.memoryUsage(),
        node_version: process.version,
        platform: process.platform
      },
      timestamp: new Date().toISOString()
    };
    
    res.json({
      success: true,
      data: stats
    });
    
  } catch (error) {
    console.error('Stats endpoint error:', error);
    res.status(500).json({
      success: false,
      error: 'Failed to retrieve statistics',
      message: (error as Error).message
    });
  }
});

export { router as statsRouter };
