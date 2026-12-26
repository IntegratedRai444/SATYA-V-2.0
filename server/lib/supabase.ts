import { createClient, SupabaseClient } from '@supabase/supabase-js';
import { config } from '../config/environment';
import { logger } from '../config/logger';

// Singleton instance
let supabaseInstance: SupabaseClient | null = null;

/**
 * Get centralized Supabase client with service role permissions
 */
export function getSupabaseClient(): SupabaseClient {
  if (!supabaseInstance) {
    logger.info('🔑 Initializing Supabase client with SERVICE ROLE permissions');
    
    supabaseInstance = createClient(
      config.SUPABASE_URL,
      config.SUPABASE_SERVICE_ROLE_KEY,
      {
        auth: {
          autoRefreshToken: false,
          persistSession: false,
          detectSessionInUrl: false,
        },
        db: {
          schema: 'public',
        },
        global: {
          headers: {
            'x-application-name': 'satyaai-server',
            'x-service-role': 'backend',
            'x-client-version': '2.0.0',
          },
        },
      }
    );

    logger.info('✅ Supabase client initialized with service role permissions');
  }
  
  return supabaseInstance;
}

/**
 * Get a user-scoped Supabase client using the anon key + user's JWT.
 * This respects Row Level Security (RLS) — users can only access their own data.
 * Use this for user-scoped operations; reserve getSupabaseClient() (service role) for admin ops.
 */
export function getUserSupabaseClient(accessToken: string): SupabaseClient {
  return createClient(
    config.SUPABASE_URL,
    config.SUPABASE_ANON_KEY,
    {
      auth: {
        autoRefreshToken: false,
        persistSession: false,
        detectSessionInUrl: false,
      },
      db: {
        schema: 'public',
      },
      global: {
        headers: {
          Authorization: `Bearer ${accessToken}`,
          'x-application-name': 'satyaai-server',
          'x-client-version': '2.0.0',
        },
      },
    }
  );
}

/**
 * Ensure user exists in public.users table to satisfy foreign key constraints
 */
export async function ensureUserExists(userId: string, email?: string, name?: string): Promise<void> {
  const supabase = getSupabaseClient();
  try {
    const { data: existingUser } = await supabase
      .from('users')
      .select('id')
      .eq('id', userId)
      .maybeSingle();

    if (!existingUser) {
      let userEmail = email;
      let userName = name;

      if (!userEmail) {
        try {
          const { data: authUser } = await supabase.auth.admin.getUserById(userId);
          if (authUser?.user) {
            userEmail = authUser.user.email;
            userName = (authUser.user.user_metadata?.full_name || authUser.user.user_metadata?.name || userEmail?.split('@')[0]) as string | undefined;
          }
        } catch {
          // Admin API lookup fallback
        }
      }

      const emailVal = userEmail || `${userId}@user.satya.ai`;
      const baseName = (userName || emailVal.split('@')[0] || 'user').toLowerCase().replace(/[^a-z0-9]/g, '');
      const uniqueSuffix = userId.replace(/[^a-zA-Z0-9]/g, '').slice(0, 8);
      const usernameVal = `${baseName.slice(0, 15)}_${uniqueSuffix}`;

      // Check if a row with this email already exists under a different ID
      const { data: emailUser } = await supabase
        .from('users')
        .select('id')
        .eq('email', emailVal)
        .maybeSingle();

      if (!emailUser) {
        await supabase.from('users').upsert({
          id: userId,
          email: emailVal,
          username: usernameVal,
          full_name: userName || baseName,
          role: 'user',
          is_active: true,
          updated_at: new Date().toISOString()
        }, { onConflict: 'id' });
      }
    }
  } catch (err) {
    logger.warn('Failed to ensure user in public.users table:', err);
  }
}

/**
 * Extract and validate user from JWT token
 */
export async function getUserFromJWT(authHeader: string | undefined): Promise<{ 
  valid: boolean; 
  user?: { id: string; email?: string }; 
  error?: string;
}> {
  if (!authHeader || !authHeader.startsWith('Bearer ')) {
    return { valid: false, error: 'Invalid authorization header' };
  }

  const token = authHeader.split(' ')[1];
  
  try {
    const supabase = getSupabaseClient();
    const { data: { user }, error } = await supabase.auth.getUser(token);
    
    if (error || !user) {
      return { valid: false, error: error?.message || 'Invalid token' };
    }
    
    ensureUserExists(
      user.id, 
      user.email, 
      (user.user_metadata?.full_name || user.user_metadata?.name) as string | undefined
    ).catch(() => {});

    return { valid: true, user: { id: user.id, email: user.email } };
  } catch (error) {
    logger.error('JWT validation error:', error);
    return { valid: false, error: 'Token verification failed' };
  }
}

/**
 * Create new task in tasks table
 */
export async function insertTask(userId: string, taskData: {
  type: 'analysis';
  modality: 'image' | 'video' | 'audio' | 'text';
  file_name: string;
  file_type: string;
  file_size: number;
  metadata?: Record<string, unknown>;
}) {
  const supabase = getSupabaseClient();
  await ensureUserExists(userId);
  
  const { data, error } = await supabase
    .from('tasks')
    .insert({
      user_id: userId,
      type: taskData.type,
      modality: taskData.modality,
      status: 'pending',
      file_name: taskData.file_name,
      file_type: taskData.file_type,
      file_size: taskData.file_size,
      report_code: `SATYA-${new Date().toISOString().slice(0,10).replace(/-/g, '')}-${Math.floor(1000 + Math.random() * 9000)}`,
      result: { status: 'pending' },
      confidence_score: 0,
      detection_details: null,
      metadata: {
        ...taskData.metadata,
        source: 'satya_ai_v2',
        created_at: new Date().toISOString()
      },
      created_at: new Date().toISOString()
    })
    .select('id')
    .single();

  if (error) {
    logger.error('Task creation failed:', { userId, error: error.message });
    throw new Error(`Failed to create task: ${error.message}`);
  }

  if (!data?.id) {
    throw new Error('Task creation succeeded but no ID returned');
  }

  logger.info('Task created successfully:', { taskId: data.id, userId });
  return data;
}

/**
 * Update task with results or status changes (with validation)
 */
export async function updateTask(taskId: string, updates: {
  result?: Record<string, unknown>;
  detection_details?: Record<string, unknown> | null;
  error?: string | null;
  status?: 'pending' | 'processing' | 'completed' | 'failed';
}) {
  const supabase = getSupabaseClient();
  
  const updateData: Record<string, unknown> = {
    updated_at: new Date().toISOString()
  };

  if (updates.status) {
    updateData.status = updates.status;
    if (updates.status === 'completed' || updates.status === 'failed') {
      updateData.completed_at = new Date().toISOString();
    }
  }

  if (updates.result !== undefined) {
    if (updates.result && typeof updates.result === 'object') {
      const resultObj = { ...updates.result };
      if (!resultObj.status) {
        resultObj.status = updates.status || 'completed';
      }

      if ('confidence_score' in resultObj && typeof resultObj.confidence_score === 'number') {
        updateData.confidence_score = resultObj.confidence_score;
      } else if ('confidence' in resultObj && typeof resultObj.confidence === 'number') {
        updateData.confidence_score = resultObj.confidence;
      } else if ('metrics' in resultObj && typeof (resultObj.metrics as any)?.confidence === 'number') {
        updateData.confidence_score = (resultObj.metrics as any).confidence;
      }

      updateData.result = resultObj;
    } else {
      updateData.result = updates.result;
    }
  } else if (updates.status) {
    const currentTask = await getTask(taskId);
    updateData.result = {
      ...(currentTask?.result || {}),
      status: updates.status
    };
  }

  if (updates.detection_details !== undefined) {
    updateData.detection_details = updates.detection_details;
  }

  if (updates.error !== undefined) {
    updateData.error = updates.error;
    if (updates.error && !updates.status) {
      updateData.status = 'failed';
      updateData.result = {
        ...(updateData.result as Record<string, unknown> || {}),
        status: 'failed',
        failed_at: new Date().toISOString()
      };
    }
  }

  const { data, error } = await supabase
    .from('tasks')
    .update(updateData)
    .eq('id', taskId)
    .select('id, result, updated_at, confidence_score')
    .single();

  if (error) {
    logger.error('Task update failed:', { taskId, error: error.message, updateData });
    throw new Error(`Failed to update task: ${error.message}`);
  }

  logger.info('Task updated successfully:', { taskId, status: updates.status, updateData });
  return data;
}

/**
 * Mark task as failed with error details
 */
export async function failTask(taskId: string, error: string | Error, metadata?: Record<string, unknown>) {
  const errorMessage = error instanceof Error ? error.message : error;
  
  return await updateTask(taskId, {
    result: {
      status: 'failed',
      error_message: errorMessage,
      failed_at: new Date().toISOString(),
      ...metadata
    },
    error: errorMessage
  });
}

/**
 * Get task by ID with optional user ownership enforcement and soft delete filter
 */
export async function getTask(taskId: string, userId?: string) {
  const supabase = getSupabaseClient();

  let query = supabase
    .from('tasks')
    .select('*')
    .eq('id', taskId)
    .is('deleted_at', null);

  if (userId) {
    query = query.eq('user_id', userId);
  }

  const { data, error } = await query.single();

  if (error) {
    logger.error('Task fetch failed:', { taskId, userId, error: error.message });
    throw new Error(`Failed to fetch task: ${error.message}`);
  }

  return data;
}

/**
 * Get user tasks with pagination
 */
export async function getUserTasks(
  userId: string, 
  page: number = 1, 
  limit: number = 20
) {
  const supabase = getSupabaseClient();
  const offset = (page - 1) * limit;

  const { data: tasks, error } = await supabase
    .from('tasks')
    .select(`
      id,
      type,
      modality,
      file_name,
      result,
      confidence_score,
      detection_details,
      metadata,
      created_at,
      updated_at
    `)
    .eq('user_id', userId)
    .eq('type', 'analysis')
    .is('deleted_at', null) // Soft delete filter
    .order('created_at', { ascending: false })
    .range(offset, offset + limit - 1);

  if (error) {
    logger.error('Tasks fetch failed:', { userId, error: error.message });
    throw new Error(`Failed to fetch tasks: ${error.message}`);
  }

  // Get total count for pagination
  const { count } = await supabase
    .from('tasks')
    .select('*', { count: 'exact', head: true })
    .eq('user_id', userId)
    .eq('type', 'analysis')
    .is('deleted_at', null);

  const totalPages = Math.ceil((count || 0) / limit);

  return {
    tasks: tasks || [],
    pagination: {
      page,
      limit,
      total: count || 0,
      totalPages,
      hasNext: page < totalPages,
      hasPrev: page > 1
    }
  };
}

/**
 * Delete task (soft delete)
 */
export async function deleteTask(taskId: string, userId: string) {
  const supabase = getSupabaseClient();
  
  const { error } = await supabase
    .from('tasks')
    .update({ deleted_at: new Date().toISOString() })
    .eq('id', taskId)
    .eq('user_id', userId); // RLS enforcement

  if (error) {
    logger.error('Task deletion failed:', { taskId, userId, error: error.message });
    throw new Error(`Failed to delete task: ${error.message}`);
  }

  logger.info('Task deleted successfully:', { taskId, userId });
  return true;
}

/**
 * Get statistics for dashboard with soft delete filter
 */
export async function getUserStats(userId: string) {
  const supabase = getSupabaseClient();
  
  const { data, error } = await supabase
    .from('tasks')
    .select('modality, result, confidence_score')
    .eq('user_id', userId)
    .eq('type', 'analysis')
    .is('deleted_at', null); // CRITICAL: Soft delete filter

  if (error) {
    logger.error('Stats fetch failed:', { userId, error: error.message });
    throw new Error(`Failed to fetch stats: ${error.message}`);
  }

  const tasks = data || [];
  const total = tasks.length;
  const completed = tasks.filter(t => t.result?.status === 'completed').length;
  const failed = tasks.filter(t => t.result?.status === 'failed').length;
  const processing = tasks.filter(t => t.result?.status === 'processing').length;
  
  const modalityCounts = tasks.reduce((acc, task) => {
    acc[task.modality] = (acc[task.modality] || 0) + 1;
    return acc;
  }, {} as Record<string, number>);

  return {
    total,
    completed,
    failed,
    processing,
    pending: total - completed - failed - processing,
    modality_counts: modalityCounts,
    avg_confidence: tasks.length > 0 
      ? tasks.reduce((sum, t) => sum + (t.confidence_score || 0), 0) / tasks.length 
      : 0
  };
}

/**
 * Test Supabase connection
 */
export async function testSupabaseConnection(): Promise<boolean> {
  try {
    const supabase = getSupabaseClient();
    const { error } = await supabase.from('tasks').select('count').limit(1);
    
    if (error) {
      logger.warn('⚠️ Supabase connection test failed', { error: error.message });
      return false;
    }
    
    logger.info('✅ Supabase client connected successfully');
    return true;
  } catch (error) {
    logger.warn('⚠️ Supabase connection test error', { 
      error: (error as Error).message 
    });
    return false;
  }
}

// Export the singleton instance getter
export { getSupabaseClient as supabase };
