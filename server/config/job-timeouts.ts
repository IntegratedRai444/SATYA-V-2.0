/**
 * Job Timeout Configuration - Single Source of Truth
 * 
 * TIMEOUT CONTRACT: All timeout values must reference these constants
 * to ensure consistency across job manager, routes, and polling.
 * TIMEOUT ALIGNMENT: Node timeouts aligned with Python ML service limits
 */

export const JOB_TIMEOUTS = {
  // Maximum processing time for any job type
  MAX_PROCESSING_TIME: 15 * 60 * 1000, // 15 minutes
  
  // Cleanup intervals - JOB CLEANUP RELIABILITY: Faster cleanup
  CLEANUP_INTERVAL: 1 * 60 * 1000, // 1 minute - JOB CLEANUP RELIABILITY: Faster cleanup
  MAX_JOB_AGE: 30 * 60 * 1000, // 30 minutes before cleanup
  
  // Polling timeouts
  POLLING_TIMEOUT: 5 * 60 * 1000, // 5 minutes polling timeout
  POLLING_MAX_INTERVAL: 30 * 1000, // 30 seconds max polling interval
  
  // Request timeouts - TIMEOUT ALIGNMENT: Aligned with Python ML service limits
  PYTHON_REQUEST_TIMEOUT: 15 * 60 * 1000, // 15 minutes - TIMEOUT ALIGNMENT: Match Python service
  PYTHON_INFERENCE_TIMEOUT: 15 * 60 * 1000, // 15 minutes - TIMEOUT ALIGNMENT: Match Python service
  PYTHON_ASYNCIO_TIMEOUT: 15 * 60 * 1000, // 15 minutes - TIMEOUT ALIGNMENT: Match Python service
  
  // Media-specific timeouts - TIMEOUT ALIGNMENT: Shorter for faster media
  IMAGE_INFERENCE_TIMEOUT: 5 * 60 * 1000, // 5 minutes for images
  VIDEO_INFERENCE_TIMEOUT: 15 * 60 * 1000, // 15 minutes for videos
  AUDIO_INFERENCE_TIMEOUT: 10 * 60 * 1000, // 10 minutes for audio
} as const;

// Export individual constants for easier importing
export const {
  MAX_PROCESSING_TIME,
  CLEANUP_INTERVAL,
  MAX_JOB_AGE,
  POLLING_TIMEOUT,
  POLLING_MAX_INTERVAL,
  PYTHON_REQUEST_TIMEOUT,
  PYTHON_INFERENCE_TIMEOUT,
  IMAGE_INFERENCE_TIMEOUT,
  VIDEO_INFERENCE_TIMEOUT,
  AUDIO_INFERENCE_TIMEOUT,
} = JOB_TIMEOUTS;
