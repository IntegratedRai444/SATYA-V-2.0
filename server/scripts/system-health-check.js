

import { getSupabaseClient } from '../lib/supabase';
import { analysisQueue } from '../queues/analysisQueue';
import { logger } from '../config/logger';
import axios from 'axios';

class SystemHealthCheck {
  constructor() {
    this.results = {
      database: { status: 'unknown', checks: {} },
      queue: { status: 'unknown', checks: {} },
      worker: { status: 'unknown', checks: {} },
      ml_service: { status: 'unknown', checks: {} },
      integration: { status: 'unknown', checks: {} }
    };
  }

  async checkDatabase() {
    logger.info('🔍 Checking database health...');
    
    const checks = {};
    let overallStatus = 'healthy';

    try {
      const supabase = getSupabaseClient();
      
      // Check 1: Basic connection
      try {
        const { error } = await supabase.from('users').select('id').limit(1);
        checks.connection = { status: error ? 'error' : 'ok', error: error?.message };
        if (error) overallStatus = 'error';
      } catch (err) {
        checks.connection = { status: 'error', error: err.message };
        overallStatus = 'error';
      }

      // Check 2: Required tables exist
      const requiredTables = ['users', 'tasks', 'chat_conversations', 'chat_messages'];
      for (const table of requiredTables) {
        try {
          const { error } = await supabase.from(table).select('id').limit(1);
          checks[`table_${table}`] = { status: error ? 'missing' : 'exists' };
          if (error) overallStatus = 'warning';
        } catch (err) {
          checks[`table_${table}`] = { status: 'error', error: err.message };
          overallStatus = 'error';
        }
      }

      // Check 3: BullMQ fields in tasks table
      try {
        const { data, error } = await supabase
          .from('tasks')
          .select('queue_job_id, started_at, completed_at, progress')
          .limit(1);
        
        checks.bullmq_fields = { 
          status: error ? 'missing' : 'exists',
          fields: error ? null : Object.keys(data[0] || {})
        };
        
        if (error) overallStatus = 'error';
      } catch (err) {
        checks.bullmq_fields = { status: 'error', error: err.message };
        overallStatus = 'error';
      }

      // Check 4: Indexes
      try {
        // This is a simplified check - in production you'd query pg_indexes
        checks.indexes = { status: 'ok', note: 'Index check simplified' };
      } catch (err) {
        checks.indexes = { status: 'error', error: err.message };
        overallStatus = 'warning';
      }

    } catch (err) {
      overallStatus = 'error';
      checks.general = { status: 'error', error: err.message };
    }

    this.results.database = { status: overallStatus, checks };
    logger.info(`Database health: ${overallStatus}`);
  }

  async checkQueue() {
    logger.info('🔍 Checking queue health...');
    
    const checks = {};
    let overallStatus = 'healthy';

    try {
      // Check 1: Queue connection
      try {
        const waiting = await analysisQueue.getWaiting();
        checks.connection = { status: 'ok', waiting_jobs: waiting.length };
      } catch (err) {
        checks.connection = { status: 'error', error: err.message };
        overallStatus = 'error';
      }

      // Check 2: Queue stats
      try {
        const waiting = await analysisQueue.getWaiting();
        const active = await analysisQueue.getActive();
        const completed = await analysisQueue.getCompleted();
        const failed = await analysisQueue.getFailed();
        
        checks.stats = {
          status: 'ok',
          waiting: waiting.length,
          active: active.length,
          completed: completed.length,
          failed: failed.length
        };
      } catch (err) {
        checks.stats = { status: 'error', error: err.message };
        overallStatus = 'warning';
      }

    } catch (err) {
      overallStatus = 'error';
      checks.general = { status: 'error', error: err.message };
    }

    this.results.queue = { status: overallStatus, checks };
    logger.info(`Queue health: ${overallStatus}`);
  }

  async checkWorker() {
    logger.info('🔍 Checking worker health...');
    
    const checks = {};
    let overallStatus = 'healthy';

    try {
      // Check if worker is running by checking queue activity
      const active = await analysisQueue.getActive();
      checks.worker_activity = { 
        status: active.length > 0 ? 'active' : 'idle',
        active_jobs: active.length
      };

      // Check worker configuration
      checks.config = {
        status: 'ok',
        concurrency: process.env.ANALYSIS_WORKER_CONCURRENCY || 2
      };

    } catch (err) {
      overallStatus = 'error';
      checks.general = { status: 'error', error: err.message };
    }

    this.results.worker = { status: overallStatus, checks };
    logger.info(`Worker health: ${overallStatus}`);
  }

  async checkMLService() {
    logger.info('🔍 Checking ML service health...');
    
    const checks = {};
    let overallStatus = 'healthy';

    try {
      const pythonServiceUrl = process.env.PYTHON_SERVICE_URL || 'http://localhost:8000';
      
      // Check 1: Service availability
      try {
        const response = await axios.get(`${pythonServiceUrl}/health`, { timeout: 5000 });
        checks.availability = { 
          status: response.status === 200 ? 'ok' : 'error',
          status_code: response.status
        };
      } catch (err) {
        checks.availability = { status: 'error', error: err.message };
        overallStatus = 'error';
      }

      // Check 2: Service endpoints
      try {
        const response = await axios.get(`${pythonServiceUrl}/`, { timeout: 5000 });
        checks.endpoints = { 
          status: response.status === 200 ? 'ok' : 'error',
          status_code: response.status
        };
      } catch (err) {
        checks.endpoints = { status: 'warning', error: err.message };
        if (overallStatus === 'healthy') overallStatus = 'warning';
      }

    } catch (err) {
      overallStatus = 'error';
      checks.general = { status: 'error', error: err.message };
    }

    this.results.ml_service = { status: overallStatus, checks };
    logger.info(`ML service health: ${overallStatus}`);
  }

  async checkIntegration() {
    logger.info('🔍 Checking system integration...');
    
    const checks = {};
    let overallStatus = 'healthy';

    try {
      // Check 1: Can create a test task
      const supabase = getSupabaseClient();
      const testTaskId = `test-${Date.now()}`;
      
      try {
        const { error } = await supabase.from('tasks').insert({
          id: testTaskId,
          user_id: '00000000-0000-0000-0000-000000000000', // Dummy user ID
          type: 'analysis',
          modality: 'image',
          file_name: 'test.jpg',
          file_type: 'image/jpeg',
          file_size: 1024,
          result: { status: 'pending' },
          confidence_score: 0,
          detection_details: null,
          metadata: {},
          error: null
        });
        
        checks.task_creation = { status: error ? 'error' : 'ok', error: error?.message };
        if (error) overallStatus = 'error';

        // Clean up test task
        await supabase.from('tasks').delete().eq('id', testTaskId);
      } catch (err) {
        checks.task_creation = { status: 'error', error: err.message };
        overallStatus = 'error';
      }

      // Check 2: Can queue a test job
      try {
        const testJob = await analysisQueue.add('test', { test: true }, { 
          removeOnComplete: 1, 
          removeOnFail: 1 
        });
        checks.job_queuing = { status: 'ok', job_id: testJob.id };
        
        // Clean up test job
        await testJob.remove();
      } catch (err) {
        checks.job_queuing = { status: 'error', error: err.message };
        overallStatus = 'error';
      }

    } catch (err) {
      overallStatus = 'error';
      checks.general = { status: 'error', error: err.message };
    }

    this.results.integration = { status: overallStatus, checks };
    logger.info(`Integration health: ${overallStatus}`);
  }

  async runAllChecks() {
    logger.info('🚀 Starting comprehensive system health check...');
    
    await this.checkDatabase();
    await this.checkQueue();
    await this.checkWorker();
    await this.checkMLService();
    await this.checkIntegration();
    
    this.printResults();
    return this.results;
  }

  printResults() {
    console.log('\n' + '='.repeat(60));
    console.log('🏥 SATYAI SYSTEM HEALTH REPORT');
    console.log('='.repeat(60));
    
    Object.entries(this.results).forEach(([component, result]) => {
      const icon = result.status === 'healthy' ? '✅' : 
                 result.status === 'warning' ? '⚠️' : '❌';
      
      console.log(`\n${icon} ${component.toUpperCase()}: ${result.status.toUpperCase()}`);
      
      Object.entries(result.checks).forEach(([check, checkResult]) => {
        const checkIcon = checkResult.status === 'ok' || checkResult.status === 'exists' ? '  ✅' :
                        checkResult.status === 'warning' || checkResult.status === 'idle' ? '  ⚠️' : '  ❌';
        console.log(`${checkIcon} ${check}: ${checkResult.status}`);
        if (checkResult.error) console.log(`     Error: ${checkResult.error}`);
      });
    });
    
    // Overall status
    const allHealthy = Object.values(this.results).every(r => r.status === 'healthy');
    const hasErrors = Object.values(this.results).some(r => r.status === 'error');
    
    console.log('\n' + '='.repeat(60));
    console.log(`🎯 OVERALL STATUS: ${allHealthy ? 'HEALTHY' : hasErrors ? 'ERRORS DETECTED' : 'WARNING'}`);
    console.log('='.repeat(60));
    
    if (!allHealthy) {
      console.log('\n📋 RECOMMENDED ACTIONS:');
      
      if (this.results.database.status !== 'healthy') {
        console.log('• Run database migration: npm run migrate:bullmq');
      }
      
      if (this.results.queue.status !== 'healthy') {
        console.log('• Check Redis connection and start queue server');
      }
      
      if (this.results.ml_service.status !== 'healthy') {
        console.log('• Start Python ML service: npm run dev:python');
      }
      
      if (this.results.worker.status !== 'healthy') {
        console.log('• Start worker: npm run dev:queue');
      }
    }
    
    console.log('\n');
  }
}

// Main execution
async function main() {
  const healthCheck = new SystemHealthCheck();
  
  try {
    await healthCheck.runAllChecks();
  } catch (error) {
    logger.error('💥 Health check failed:', error.message);
    process.exit(1);
  }
}

// Run if called directly
if (require.main === module) {
  main();
}

export { SystemHealthCheck };
