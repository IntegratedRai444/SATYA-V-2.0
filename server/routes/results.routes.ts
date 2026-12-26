import { Router, Request, Response } from 'express';
import { getSupabaseClient } from '../lib/supabase';
import { logger } from '../config/logger';
import { JOB_TIMEOUTS } from '../config/job-timeouts';
import { safeJson } from '../utils/result-parser';
import { AuthenticatedRequest } from '../types/auth';

// Centralized table constant to prevent schema drift
const ANALYSIS_TABLE = 'tasks';

const router = Router();
const supabaseAdmin = getSupabaseClient();

// GET /api/v2/results/:id - Get analysis result by ID
router.get('/:id', async (req: AuthenticatedRequest, res: Response) => {
  try {
    const userId = req.user?.id;
    const { id } = req.params;
    const supabase = req.supabase!;

    if (!userId) {
      return res.status(401).json({
        success: false,
        error: 'User not authenticated'
      });
    }

    // Fetch analysis result from tasks table
    const { data: task, error } = await supabase
      .from('tasks')
      .select(`id, type, file_name, result, detection_details, metadata, created_at, updated_at`)
      .eq('id', id)
      .eq('user_id', userId)
      .eq('type', 'analysis')
      .is('deleted_at', null) // 🔥 CRITICAL FIX: Add soft delete filter like other routes
      .single();

    if (error || !task) {
      // 🔥 STEP 7 — ADD RACE CONDITION GUARD
      // Check if this is a race condition - job might still be inserting
      if (!task) {
        // Try to find job without user filter to check if it exists
        const { data: orphanJob } = await getSupabaseClient()
          .from('tasks')
          .select('id, result, created_at')
          .eq('id', id)
          .eq('type', 'analysis')
          .single();
          
        const orphanResult = orphanJob?.result as any;
        const orphanIsProcessing =
          orphanResult === 'processing' ||
          (typeof orphanResult === 'object' && orphanResult !== null && orphanResult.status === 'processing');
        if (orphanJob && orphanIsProcessing) {
          // Job exists but user_id not yet committed - return processing state
          return res.status(200).json({
            success: true,
            jobId: orphanJob.id,
            status: 'processing',
            result: null
          });
        }
      }
      
      return res.status(404).json({
        success: false,
        error: 'Analysis result not found'
      });
    }

    // 3-State Model: Handle processing jobs
    // result is JSONB - may be {status:'processing'} object or legacy 'processing' string
    const taskResult = task.result as any;
    const isProcessing =
      taskResult === 'processing' ||
      (typeof taskResult === 'object' && taskResult !== null && taskResult.status === 'processing');
    if (isProcessing) {
      // Check if job is stuck (timeout recovery)
      const jobAge = Date.now() - new Date(task.created_at).getTime();
      
      if (jobAge > JOB_TIMEOUTS.MAX_PROCESSING_TIME) {
        // 🔒 VERIFY OWNERSHIP BEFORE ADMIN UPDATE
        const { data: ownerCheck } = await supabaseAdmin
          .from('tasks')
          .select('user_id')
          .eq('id', id)
          .single();
          
        if (!ownerCheck || ownerCheck.user_id !== userId) {
          return res.status(403).json({ error: 'Access denied' });
        }
        
        // Job is stuck - mark as failed
        await supabaseAdmin
          .from('tasks')
          .update({
            result: safeJson({ status: 'failed', reason: 'timeout' }),
            updated_at: new Date().toISOString()
          })
          .eq('id', id);
          
        return res.status(200).json({
          success: true,
          jobId: task.id,
          status: 'failed',
          result: null
        });
      }
      
      return res.status(200).json({
        success: true,
        jobId: task.id,
        status: 'processing',
        result: null
      });
    }

    // Canonical response shape - NO nested wrappers, NO extra fields
    const normalizedStatus = typeof task.result === 'string'
      ? task.result
      : ((task as any).status || (task.result && typeof task.result === 'object' && (task.result as any).status) || 'completed');

    const result = {
      jobId: task.id,
      status: normalizedStatus,
      result: task.detection_details ?? (typeof task.result === 'object' ? task.result : null)
    };

    logger.info('[RESULT_FETCH]', { 
      jobId: task.id, 
      status: normalizedStatus,
      hasResult: !!(task.detection_details || task.result) 
    });

    res.status(200).json({
      success: true,
      ...result // 🔥 FLATTENED RESPONSE - NO {data: {...}} wrapper
    });
  } catch (error) {
    logger.error('Error fetching analysis result:', error);
    res.status(500).json({
      success: false,
      error: 'Internal server error'
    });
  }
});

// DELETE /api/v2/results/:id - Delete analysis result
router.delete('/:id', async (req: AuthenticatedRequest, res: Response) => {
  try {
    const userId = req.user?.id;
    const { id } = req.params;
    const supabase = req.supabase!;

    if (!userId) {
      return res.status(401).json({
        success: false,
        error: 'User not authenticated'
      });
    }

    // Check if task belongs to user
    const { data: task, error: checkError } = await supabase
      .from(ANALYSIS_TABLE)
      .select('id')
      .eq('id', id)
      .eq('user_id', userId)
      .eq('type', 'analysis')
      .is('deleted_at', null) // 🔥 CRITICAL FIX: Add soft delete filter for consistency
      .single();

    if (checkError || !task) {
      return res.status(404).json({
        success: false,
        error: 'Analysis result not found'
      });
    }

    // Soft delete the task (consistent with all other routes)
    const { error: deleteError } = await supabase
      .from(ANALYSIS_TABLE)
      .update({ deleted_at: new Date().toISOString() })
      .eq('id', id)
      .eq('user_id', userId);

    if (deleteError) {
      logger.error('Failed to delete analysis result:', deleteError);
      return res.status(500).json({
        success: false,
        error: 'Failed to delete analysis result'
      });
    }

    res.status(200).json({
      success: true,
      message: 'Analysis result deleted successfully'
    });
  } catch (error) {
    logger.error('Error deleting analysis result:', error);
    res.status(500).json({
      success: false,
      error: 'Internal server error'
    });
  }
});

export { router as resultsRouter };
