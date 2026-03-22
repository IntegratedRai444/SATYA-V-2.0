/**
 * Queue Server - Starts BullMQ Queue and Workers
 * 
 * Run this alongside the main API server for async processing
 */

import { analysisQueue } from './queues/analysisQueue';
import { analysisWorker } from './workers/analysisWorker';
import { logger } from './config';

async function startQueueServer() {
  try {
    logger.info('🚀 Starting SatyaAI Queue Server...');
    
    // Start the worker
    await analysisWorker.run();
    
    logger.info('✅ Queue server started successfully');
    logger.info('📝 Queue System Status:');
    logger.info('   - Analysis Queue: Active');
    logger.info('   - Analysis Worker: Running');
    logger.info('   - Redis Connection: Established');
    
    // Graceful shutdown handlers
    process.on('SIGTERM', async () => {
      logger.info('📴 Received SIGTERM, shutting down queue server...');
      await analysisQueue.close();
      await analysisWorker.close();
      process.exit(0);
    });
    
    process.on('SIGINT', async () => {
      logger.info('📴 Received SIGINT, shutting down queue server...');
      await analysisQueue.close();
      await analysisWorker.close();
      process.exit(0);
    });
    
    // Keep the process running
    logger.info('⏳ Queue server is running. Press CTRL+C to stop.');
    
  } catch (error) {
    logger.error('❌ Failed to start queue server:', error);
    process.exit(1);
  }
}

// Start the queue server
if (require.main === module) {
  startQueueServer();
}

export { startQueueServer };
