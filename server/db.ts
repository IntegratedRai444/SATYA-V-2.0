import { getSupabaseClient } from './lib/supabase';

// Database connection using Supabase
export const supabase = getSupabaseClient();

// Helper function for database operations
export const executeQuery = async (query: string, params?: unknown[]) => {
  try {
    const { data, error } = await supabase.rpc('execute_sql', { query, params });
    if (error) throw error;
    return data;
  } catch (error) {
    console.error('Database query error:', error);
    throw error;
  }
};

export default supabase;