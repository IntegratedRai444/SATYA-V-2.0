import { config } from 'dotenv';
import { z } from 'zod';
import { logger } from '../config/logger';

// Define the schema for environment variables
const envSchema = z.object({
  NODE_ENV: z.enum(['development', 'production', 'test']).default('development'),
  PORT: z.string().default('5001'),
  
  // Database (Supabase) - CRITICAL
  SUPABASE_URL: z.string().min(1, 'SUPABASE_URL is required'),
  SUPABASE_SERVICE_ROLE_KEY: z.string().min(1, 'SUPABASE_SERVICE_ROLE_KEY is required'),
  
  // Authentication - CRITICAL
  JWT_SECRET: z.string().min(32, 'JWT_SECRET must be at least 32 characters'),
  JWT_EXPIRES_IN: z.string().default('1d'),
  
  // Redis - CRITICAL
  REDIS_URL: z.string().min(1, 'REDIS_URL is required'),
  REDIS_HOST: z.string().default('127.0.0.1'),
  REDIS_PORT: z.string().default('6379'),
  REDIS_PASSWORD: z.string().optional(),
  
  // Python ML Service - CRITICAL
  PYTHON_SERVICE_URL: z.string().url().default('http://localhost:8000'),
  
  // Model Paths - CRITICAL
  MODEL_PATH: z.string().min(1, 'MODEL_PATH is required'),
  MODEL_CONFIG_PATH: z.string().min(1, 'MODEL_CONFIG_PATH is required'),
  
  // Security
  CORS_ORIGIN: z.string().default('http://localhost:5175'),
  RATE_LIMIT_WINDOW_MS: z.string().default('15 * 60 * 1000'),
  RATE_LIMIT_MAX_REQUESTS: z.string().default('100'),
  
  // Production Settings
  LOG_LEVEL: z.enum(['error', 'warn', 'info', 'debug']).default('info'),
  ENABLE_METRICS: z.string().default('true'),
  STRICT_MODE: z.string().default('true'),
});

type EnvVars = z.infer<typeof envSchema>;

// Load environment variables
const envVars = config().parsed;

// Validate environment variables
export const validateEnvironment = (): EnvVars => {
  try {
    const validatedVars = envSchema.parse(process.env);
    
    // CRITICAL: Production environment validation
    if (validatedVars.NODE_ENV === 'production') {
      // Ensure no development defaults in production
      if (validatedVars.JWT_SECRET.length < 64) {
        throw new Error('JWT_SECRET must be at least 64 characters in production');
      }
      
      if (validatedVars.CORS_ORIGIN === '*' || validatedVars.CORS_ORIGIN === 'http://localhost:5175') {
        throw new Error('CORS_ORIGIN must be explicitly set in production');
      }
      
      if (validatedVars.STRICT_MODE !== 'true') {
        throw new Error('STRICT_MODE must be enabled in production');
      }
      
      // Check for production Redis URL
      if (!validatedVars.REDIS_URL || validatedVars.REDIS_URL.includes('localhost')) {
        throw new Error('REDIS_URL must be a production Redis instance');
      }
      
      // Check for production Supabase URL
      if (!validatedVars.SUPABASE_URL || validatedVars.SUPABASE_URL.includes('localhost')) {
        throw new Error('SUPABASE_URL must be a production Supabase instance');
      }
    }
    
    // Set process.env with validated values
    Object.entries(validatedVars).forEach(([key, value]) => {
      if (process.env[key] === undefined) {
        process.env[key] = value;
      }
    });
    
    logger.info('✅ Environment variables validated successfully', {
      node_env: validatedVars.NODE_ENV,
      strict_mode: validatedVars.STRICT_MODE,
      redis_configured: !!validatedVars.REDIS_URL,
      supabase_configured: !!validatedVars.SUPABASE_URL,
      python_service: validatedVars.PYTHON_SERVICE_URL
    });
    
    return validatedVars;
  } catch (error: unknown) {
    if (error instanceof z.ZodError) {
      const errorMessage = '❌ CRITICAL: Invalid environment variables:';
      const errorDetails = error.issues.map(issue => ({
        path: issue.path.join('.'),
        message: issue.message,
        code: issue.code
      }));
      
      logger.error(errorMessage, { errors: errorDetails });
      console.error('\n' + '='.repeat(80));
      console.error('🚨 ENVIRONMENT VALIDATION FAILED');
      console.error('='.repeat(80));
      console.error(errorMessage);
      errorDetails.forEach(detail => {
        console.error(`  ❌ ${detail.path}: ${detail.message}`);
      });
      console.error('='.repeat(80));
      console.error('💡 Fix the above errors and restart the server');
      console.error('='.repeat(80) + '\n');
      
      throw new Error(`${errorMessage}\n${JSON.stringify(errorDetails, null, 2)}`);
    }
    
    logger.error('❌ Failed to validate environment variables', { error });
    throw new Error(`Environment validation failed: ${error}`);
  }
};

// Export validated environment variables
export const env = envSchema.parse(process.env);

export default env;
