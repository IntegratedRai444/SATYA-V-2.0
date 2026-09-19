export type Json =
  | string
  | number
  | boolean
  | null
  | { [key: string]: Json | undefined }
  | Json[]

export interface Database {
  public: {
    Tables: {
      users: {
        Row: {
          id: string
          username: string
          email: string
          full_name: string | null
          avatar_url: string | null
          role: string
          is_active: boolean
          last_login: string | null
          created_at: string
          updated_at: string
          deleted_at: string | null
        }
        Insert: {
          id?: string
          username: string
          email: string
          full_name?: string | null
          avatar_url?: string | null
          role?: string
          is_active?: boolean
          last_login?: string | null
          created_at?: string
          updated_at?: string
          deleted_at?: string | null
        }
        Update: {
          id?: string
          username?: string
          email?: string
          full_name?: string | null
          avatar_url?: string | null
          role?: string
          is_active?: boolean
          last_login?: string | null
          created_at?: string
          updated_at?: string
          deleted_at?: string | null
        }
      }
      tasks: {
        Row: {
          id: string
          user_id: string
          type: string
          modality: string
          status: 'pending' | 'queued' | 'processing' | 'completed' | 'failed' | 'cancelled'
          progress: number
          file_name: string
          file_type: string
          file_size: number
          file_path: string
          report_code: string
          result: Json | null
          confidence_score: number
          detection_details: Json | null
          metadata: Json | null
          error: string | null
          started_at: string | null
          completed_at: string | null
          created_at: string
          updated_at: string
          deleted_at: string | null
        }
        Insert: {
          id?: string
          user_id: string
          type?: string
          modality?: string
          status?: 'pending' | 'queued' | 'processing' | 'completed' | 'failed' | 'cancelled'
          progress?: number
          file_name: string
          file_type: string
          file_size: number
          file_path?: string
          report_code?: string
          result?: Json | null
          confidence_score?: number
          detection_details?: Json | null
          metadata?: Json | null
          error?: string | null
          started_at?: string | null
          completed_at?: string | null
          created_at?: string
          updated_at?: string
          deleted_at?: string | null
        }
        Update: {
          id?: string
          user_id?: string
          type?: string
          modality?: string
          status?: 'pending' | 'queued' | 'processing' | 'completed' | 'failed' | 'cancelled'
          progress?: number
          file_name?: string
          file_type?: string
          file_size?: number
          file_path?: string
          report_code?: string
          result?: Json | null
          confidence_score?: number
          detection_details?: Json | null
          metadata?: Json | null
          error?: string | null
          started_at?: string | null
          completed_at?: string | null
          created_at?: string
          updated_at?: string
          deleted_at?: string | null
        }
      }
      chat_conversations: {
        Row: {
          id: string
          user_id: string
          title: string
          created_at: string
          updated_at: string
          deleted_at: string | null
        }
        Insert: {
          id?: string
          user_id: string
          title: string
          created_at?: string
          updated_at?: string
          deleted_at?: string | null
        }
        Update: {
          id?: string
          user_id?: string
          title?: string
          created_at?: string
          updated_at?: string
          deleted_at?: string | null
        }
      }
      chat_messages: {
        Row: {
          id: string
          conversation_id: string
          role: string
          content: string
          created_at: string
          updated_at: string
          deleted_at: string | null
        }
        Insert: {
          id?: string
          conversation_id: string
          role: string
          content: string
          created_at?: string
          updated_at?: string
          deleted_at?: string | null
        }
        Update: {
          id?: string
          conversation_id?: string
          role?: string
          content?: string
          created_at?: string
          updated_at?: string
          deleted_at?: string | null
        }
      }
      notifications: {
        Row: {
          id: string
          user_id: string
          type: string
          title: string
          message: string
          is_read: boolean
          created_at: string
          updated_at: string
          deleted_at: string | null
        }
        Insert: {
          id?: string
          user_id: string
          type: string
          title: string
          message: string
          is_read?: boolean
          created_at?: string
          updated_at?: string
          deleted_at?: string | null
        }
        Update: {
          id?: string
          user_id?: string
          type?: string
          title?: string
          message?: string
          is_read?: boolean
          created_at?: string
          updated_at?: string
          deleted_at?: string | null
        }
      }
      user_preferences: {
        Row: {
          id: string
          user_id: string
          theme: string
          language: string
          confidence_threshold: number
          enable_notifications: boolean
          auto_analyze: boolean
          sensitivity_level: string
          chat_model: string | null
          created_at: string
          updated_at: string
          deleted_at: string | null
        }
        Insert: {
          id?: string
          user_id: string
          theme?: string
          language?: string
          confidence_threshold?: number
          enable_notifications?: boolean
          auto_analyze?: boolean
          sensitivity_level?: string
          chat_model?: string | null
          created_at?: string
          updated_at?: string
          deleted_at?: string | null
        }
        Update: {
          id?: string
          user_id?: string
          theme?: string
          language?: string
          confidence_threshold?: number
          enable_notifications?: boolean
          auto_analyze?: boolean
          sensitivity_level?: string
          chat_model?: string | null
          created_at?: string
          updated_at?: string
          deleted_at?: string | null
        }
      }
      api_keys: {
        Row: {
          id: string
          user_id: string
          key_hash: string
          name: string
          expires_at: string | null
          rate_limit_per_minute: number
          last_used_at: string | null
          last_used_ip: string | null
          created_at: string
          updated_at: string
          deleted_at: string | null
        }
        Insert: {
          id?: string
          user_id: string
          key_hash: string
          name?: string
          expires_at?: string | null
          rate_limit_per_minute?: number
          last_used_at?: string | null
          last_used_ip?: string | null
          created_at?: string
          updated_at?: string
          deleted_at?: string | null
        }
        Update: {
          id?: string
          user_id?: string
          key_hash?: string
          name?: string
          expires_at?: string | null
          rate_limit_per_minute?: number
          last_used_at?: string | null
          last_used_ip?: string | null
          created_at?: string
          updated_at?: string
          deleted_at?: string | null
        }
      }
      login_attempts: {
        Row: {
          id: string
          email: string
          ip_address: string
          user_agent: string | null
          success: boolean
          error_message: string | null
          created_at: string
        }
        Insert: {
          id?: string
          email: string
          ip_address: string
          user_agent?: string | null
          success: boolean
          error_message?: string | null
          created_at?: string
        }
        Update: {
          id?: string
          email?: string
          ip_address?: string
          user_agent?: string | null
          success?: boolean
          error_message?: string | null
          created_at?: string
        }
      }
      auth_sessions: {
        Row: {
          id: string
          user_id: string
          refresh_token_hash: string
          ip_address: string
          user_agent: string | null
          expires_at: string
          created_at: string
          is_active: boolean
        }
        Insert: {
          id?: string
          user_id: string
          refresh_token_hash: string
          ip_address: string
          user_agent?: string | null
          expires_at: string
          created_at?: string
          is_active?: boolean
        }
        Update: {
          id?: string
          user_id?: string
          refresh_token_hash?: string
          ip_address?: string
          user_agent?: string | null
          expires_at?: string
          created_at?: string
          is_active?: boolean
        }
      }
      password_reset_tokens: {
        Row: {
          id: string
          token_hash: string
          email: string
          expires_at: string
          used_at: string | null
          created_at: string
        }
        Insert: {
          id?: string
          token_hash: string
          email: string
          expires_at: string
          used_at?: string | null
          created_at?: string
        }
        Update: {
          id?: string
          token_hash?: string
          email?: string
          expires_at?: string
          used_at?: string | null
          created_at?: string
        }
      }
      settings: {
        Row: {
          key: string
          value: string
          created_at: string
          updated_at: string
        }
        Insert: {
          key: string
          value: string
          created_at?: string
          updated_at?: string
        }
        Update: {
          key?: string
          value?: string
          created_at?: string
          updated_at?: string
        }
      }
      audit_logs: {
        Row: {
          id: string
          user_id: string | null
          action: string
          resource_type: string
          resource_id: string | null
          ip_address: string | null
          user_agent: string | null
          details: Json | null
          created_at: string
        }
        Insert: {
          id?: string
          user_id?: string | null
          action: string
          resource_type: string
          resource_id?: string | null
          ip_address?: string | null
          user_agent?: string | null
          details?: Json | null
          created_at?: string
        }
        Update: {
          id?: string
          user_id?: string | null
          action?: string
          resource_type?: string
          resource_id?: string | null
          ip_address?: string | null
          user_agent?: string | null
          details?: Json | null
          created_at?: string
        }
      }
    }
    Views: {
      active_users: {
        Row: {
          id: string
          username: string
          email: string
          full_name: string | null
          avatar_url: string | null
          role: string
          last_login: string | null
          created_at: string
        }
        Insert: never
        Update: never
        Delete: never
      }
      user_tasks_summary: {
        Row: {
          user_id: string
          username: string
          email: string
          total_tasks: number
          active_tasks: number
          completed_tasks: number
          failed_tasks: number
          last_task_date: string | null
        }
        Insert: never
        Update: never
        Delete: never
      }
    }
    Functions: {
      [_ in never]: never
    }
    Enums: {
      [_ in never]: never
    }
  }
}
