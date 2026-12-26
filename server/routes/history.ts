import { Router, Request, Response } from 'express';
import { getSupabaseClient } from '../lib/supabase';
import { logger } from '../config/logger';
import { randomUUID } from 'node:crypto';
import { safeJson, parseAnalysisResult } from '../utils/result-parser';
import { AuthenticatedRequest } from '../types/auth';

// Centralized table constant to prevent schema drift
const ANALYSIS_TABLE = 'tasks';

// Admin client (service role) - only for internal helper functions without request context
const supabaseAdmin = getSupabaseClient();

const router = Router();

// GET /api/v2/history - Get paginated list of user's analysis jobs
router.get('/',
  async (req: AuthenticatedRequest, res: Response) => {
    try {
      const userId = req.user?.id;
      const supabase = req.supabase!;
      const page = parseInt(req.query.page as string) || 1;
      const limit = parseInt(req.query.limit as string) || 50;
      const offset = (page - 1) * limit;

      if (!userId) {
        return res.json({
          success: true,
          data: {
            jobs: [],
            isGuest: true,
            pagination: {
              page: 1,
              limit,
              total: 0,
              totalPages: 0,
              hasNext: false,
              hasPrev: false
            }
          }
        });
      }

      // Fetch user's analysis jobs with pagination
      const { data: jobs, error } = await supabase
        .from(ANALYSIS_TABLE)
        .select(`
          id,
          type,
          modality,
          status,
          file_name,
          report_code,
          confidence_score,
          result,
          detection_details,
          metadata,
          created_at,
          updated_at
        `)
        .eq('user_id', userId)
        .is('deleted_at', null) // Soft delete filter
        .order('created_at', { ascending: false })
        .range(offset, offset + limit - 1);

      if (error) {
        logger.error('Failed to fetch analysis history:', error);
        return res.status(500).json({
          success: false,
          error: 'Failed to fetch analysis history'
        });
      }

      // Get total count for pagination
      const { count } = await supabase
        .from(ANALYSIS_TABLE)
        .select('*', { count: 'exact', head: true })
        .eq('user_id', userId)
        .is('deleted_at', null);

      const totalPages = Math.ceil((count || 0) / limit);

      res.json({
        success: true,
        data: {
          jobs: jobs?.map((job: {
            id: string;
            type: string;
            modality: string;
            file_name: string;
            report_code: string;
            confidence_score: number;
            result: any;
            detection_details: any;
            metadata: Record<string, unknown>;
            created_at: string;
            updated_at: string;
          }) => {
            const parsedResult = parseAnalysisResult(job.result);
            const isDeepfake = (job.result?.details?.isDeepfake) ?? 
              (job.result?.prediction === 'FAKE' || job.result?.prediction === 'likely_fake' || job.result?.prediction === 'AI-GENERATED' || parsedResult.is_deepfake || parsedResult.prediction === 'fake');
            
            return {
              ...job,
              modality: job.modality || job.type || 'image',
              filename: job.file_name,
              confidence: job.confidence_score || parsedResult.confidence || 0,
              detectionDetails: job.detection_details,
              metadata: job.metadata,
              reportCode: job.report_code || `REP-${job.id.slice(0, 8).toUpperCase()}`,
              is_deepfake: !!isDeepfake,
              authenticity: isDeepfake ? 'MANIPULATED MEDIA' : 'AUTHENTIC MEDIA',
            };
          }) || [],
          pagination: {
            page,
            limit,
            total: count || 0,
            totalPages,
            hasNext: page < totalPages,
            hasPrev: page > 1
          }
        }
      });
    } catch (error) {
      logger.error('History route error:', error);
      res.status(500).json({
        success: false,
        error: 'Internal server error'
      });
    }
  }
);

// 🔥 REMOVED: Legacy redirect - Frontend must use canonical /api/v2/results/:id endpoint

// DELETE /api/v2/history/:jobId - Delete a specific analysis job
router.delete('/:jobId',
  async (req: AuthenticatedRequest, res: Response) => {
    try {
      const userId = req.user?.id;
      const { jobId } = req.params;
      const supabase = req.supabase!;

      if (!userId) {
        return res.status(401).json({
          success: false,
          error: 'User not authenticated'
        });
      }

      // First check if job belongs to user
      const { data: job, error: checkError } = await supabase
        .from(ANALYSIS_TABLE)
        .select('id')
        .eq('id', jobId)
        .eq('user_id', userId)
        .eq('type', 'analysis')
        .is('deleted_at', null)
        .single();

      if (checkError || !job) {
        return res.status(404).json({
          success: false,
          error: 'Analysis job not found'
        });
      }

      // Soft delete the job (set deleted_at timestamp)
      const { error: deleteError } = await supabase
        .from(ANALYSIS_TABLE)
        .update({ deleted_at: new Date().toISOString() })
        .eq('id', jobId)
        .eq('user_id', userId)
        .eq('type', 'analysis');

      if (deleteError) {
        logger.error('Failed to delete analysis job:', deleteError);
        return res.status(500).json({
          success: false,
          error: 'Failed to delete analysis job'
        });
      }

      res.json({
        success: true,
        message: 'Analysis job deleted successfully'
      });
    } catch (error) {
      logger.error('History delete route error:', error);
      res.status(500).json({
        success: false,
        error: 'Internal server error'
      });
    }
  }
);

// DELETE /api/v2/history - Bulk delete all analysis jobs for user
router.delete('/',
  async (req: AuthenticatedRequest, res: Response) => {
    try {
      const userId = req.user?.id;
      const supabase = req.supabase!;

      if (!userId) {
        return res.status(401).json({
          success: false,
          error: 'User not authenticated'
        });
      }

      // Soft delete all analysis jobs for user
      const { error: deleteError } = await supabase
        .from(ANALYSIS_TABLE)
        .update({ deleted_at: new Date().toISOString() })
        .eq('user_id', userId)
        .eq('type', 'analysis')
        .is('deleted_at', null);

      if (deleteError) {
        logger.error('Failed to clear analysis history:', deleteError);
        return res.status(500).json({
          success: false,
          error: 'Failed to clear analysis history'
        });
      }

      res.json({
        success: true,
        message: 'Analysis history cleared successfully'
      });
    } catch (error) {
      logger.error('History bulk delete route error:', error);
      res.status(500).json({
        success: false,
        error: 'Internal server error'
      });
    }
  }
);

// Helper function to generate unique report code
function generateReportCode(): string {
  const date = new Date();
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, '0');
  const day = String(date.getDate()).padStart(2, '0');
  const dateStr = `${year}${month}${day}`;
  
  // Generate a random 4-digit sequence
  const sequence = Math.floor(1000 + Math.random() * 9000);
  
  return `SATYA-${dateStr}-${sequence}`;
}

// Helper function to create analysis job (used by analysis routes)
export const createAnalysisJob = async (
  userId: string,
  jobData: {
    modality: 'image' | 'audio' | 'video' | 'text';
    filename: string;
    mime_type: string;
    size_bytes: number;
    metadata?: Record<string, unknown>;
    status?: 'pending' | 'processing' | 'completed' | 'failed';
  },
  jobId?: string // Allow external jobId to be passed
) => {
  // Generate jobId if not provided (ensures consistency)
  const finalJobId = jobId || randomUUID();
  
  // 🔥 PRODUCTION: Enhanced error handling with retry logic
  const maxRetries = 3;
  let lastError: unknown;
  
  for (let attempt = 1; attempt <= maxRetries; attempt++) {
    try {
      const { data, error } = await supabaseAdmin
        .from(ANALYSIS_TABLE)
        .insert({
          id: finalJobId, // Use consistent ID
          user_id: userId,
          type: jobData.modality,
          filename: jobData.filename,
          result: safeJson({ status: 'processing' }),
          detection_details: null,
          metadata: {
            ...jobData.metadata,
            media_type: jobData.mime_type,
            file_size: jobData.size_bytes,
            report_code: generateReportCode(),
            source: 'satya_ai_v2',
            created_at: new Date().toISOString()
          },
          created_at: new Date().toISOString()
        })
        .select('id')
        .single();

      if (error) {
        // Check for specific error types
        if (error.code === '42501') { // RLS violation
          throw new Error(`Permission denied: Row Level Security violation for user ${userId}`);
        }
        
        if (error.code === '23505') { // Unique constraint violation
          throw new Error(`Duplicate job detected: ${finalJobId}`);
        }
        
        if (error.code === '23503') { // Foreign key violation
          throw new Error(`Invalid user reference: ${userId}`);
        }
        
        throw new Error(`Database insert failed: ${error.message} (Code: ${error.code})`);
      }

      if (!data || !data.id) {
        throw new Error('Job creation succeeded but no ID returned');
      }

      logger.info('[JOB_INSERT_SUCCESS]', { 
        jobId: finalJobId,
        returnedId: data.id,
        userId,
        attempt
      });

      return data;
      
    } catch (error) {
      lastError = error;
      
      if (attempt < maxRetries) {
        const delay = Math.pow(2, attempt - 1) * 1000; // Exponential backoff
        logger.warn('[JOB_INSERT_RETRY]', {
          jobId: finalJobId,
          attempt,
          maxRetries,
          delay,
          error: error instanceof Error ? error.message : 'Unknown error'
        });
        
        await new Promise(resolve => setTimeout(resolve, delay));
        continue;
      }
    }
  }
  
  // All retries failed
  logger.error('[JOB_INSERT_FAILED]', { 
    jobId: finalJobId, 
    userId,
    attempts: maxRetries,
    finalError: lastError instanceof Error ? lastError.message : 'Unknown error',
    errorDetails: lastError
  });
  
  throw new Error(`Failed to create analysis job after ${maxRetries} attempts: ${lastError instanceof Error ? lastError.message : 'Unknown error'}`);
};

export const getPaginatedAnalysisHistory = async (
  userId: string,
  page: number = 1,
  limit: number = 20
) => {
  const offset = (page - 1) * limit;

  const { data, error } = await supabaseAdmin
    .from(ANALYSIS_TABLE)
    .select(`
      id,
      type,
      file_name,
      result,
      detection_details,
      metadata,
      created_at,
      updated_at
    `)
    .eq('user_id', userId)
    .eq('type', 'analysis')
    .order('created_at', { ascending: false })
    .range(offset, offset + limit - 1);

  if (error) {
    logger.error('Failed to fetch analysis history:', error);
    return { items: [], total: 0 };
  }

  const { count } = await supabaseAdmin
    .from(ANALYSIS_TABLE)
    .select('*', { count: 'exact', head: true })
    .eq('user_id', userId)
    .eq('type', 'analysis');

  return { items: data || [], total: count || 0 };
};

export const updateAnalysisJobWithResults = async (
  jobId: string,
  results: {
    status: 'completed' | 'failed';
    confidence?: number;
    is_deepfake?: boolean;
    model_name?: string;
    model_version?: string;
    summary?: Record<string, unknown>;
    analysis_data?: Record<string, unknown>;
    proof_json?: Record<string, unknown>;
    error_message?: string;
  }
) => {
  // 🔥 FINALIZATION GUARD: Check current status to prevent duplicate updates
  const { data: currentJob } = await supabaseAdmin
    .from(ANALYSIS_TABLE)
    .select('result, updated_at')
    .eq('id', jobId)
    .single();

  // Skip update if already in final state
  if (currentJob && (currentJob.result === 'completed' || currentJob.result === 'failed')) {
    logger.warn('[FINALIZATION GUARD] Skipping duplicate update', {
      jobId,
      currentStatus: currentJob.result,
      attemptedStatus: results.status,
      lastUpdated: currentJob.updated_at
    });
    return currentJob;
  }

  const { data, error: jobUpdateError } = await supabaseAdmin
    .from(ANALYSIS_TABLE)
    .update({
      result: safeJson({ status: results.status }),
      detection_details: {
        confidence: results.confidence || 0,
        is_deepfake: results.is_deepfake || false,
        model_name: results.model_name || 'SatyaAI',
        model_version: results.model_version || '1.0.0',
        summary: results.summary || {},
        analysis_data: results.analysis_data || {},
        proof_json: results.proof_json || {},
        error_message: results.error_message
      },
      updated_at: new Date().toISOString()
    })
    .eq('id', jobId)
    .select('id, result, updated_at')
    .single();

  if (jobUpdateError) {
    logger.error('Failed to update analysis job:', jobUpdateError);
    throw new Error(`Failed to update analysis job: ${jobUpdateError.message}`);
  }

  logger.info('[JOB STATUS UPDATED]', {
    jobId,
    fromStatus: currentJob?.result || 'unknown',
    toStatus: results.status,
    updatedAt: data?.updated_at
  });

  return data;
};

export { router as historyRouter };
