"""
Job Management Routes
API endpoints for job cancellation and management
"""

import logging
from typing import Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter()

# In-memory job tracking (in production, use Redis or database)
ACTIVE_JOBS: Dict[str, Dict] = {}

class JobCancelRequest(BaseModel):
    """Request model for job cancellation"""
    job_id: str

class JobCancelResponse(BaseModel):
    """Response model for job cancellation"""
    success: bool
    message: str
    job_status: Optional[str] = None

class JobStatusResponse(BaseModel):
    """Response model for job status"""
    job_id: str
    status: str
    progress: Optional[float] = None
    started_at: Optional[str] = None
    estimated_completion: Optional[str] = None

@router.post("/cancel", response_model=JobCancelResponse)
async def cancel_job(request: JobCancelRequest):
    """
    Cancel a running analysis job
    
    Args:
        request: Job cancellation request with job_id
        
    Returns:
        Success status and message
    """
    try:
        job_id = request.job_id
        
        if job_id not in ACTIVE_JOBS:
            raise HTTPException(
                status_code=404,
                detail=f"Job {job_id} not found or already completed"
            )
        
        job = ACTIVE_JOBS[job_id]
        
        # Update job status to cancelled
        job['status'] = 'cancelled'
        job['cancelled_at'] = logging.time.time()
        
        # Here you would implement actual cancellation logic:
        # - Kill the process/thread
        # - Clean up resources
        # - Update database
        
        logger.info(f"Job {job_id} cancelled successfully")
        
        return JobCancelResponse(
            success=True,
            message=f"Job {job_id} cancelled successfully",
            job_status="cancelled"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to cancel job {request.job_id}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to cancel job: {str(e)}"
        )

@router.get("/status/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """
    Get the status of a specific job
    
    Args:
        job_id: Unique job identifier
        
    Returns:
        Current job status and progress
    """
    try:
        if job_id not in ACTIVE_JOBS:
            raise HTTPException(
                status_code=404,
                detail=f"Job {job_id} not found"
            )
        
        job = ACTIVE_JOBS[job_id]
        
        return JobStatusResponse(
            job_id=job_id,
            status=job.get('status', 'unknown'),
            progress=job.get('progress'),
            started_at=job.get('started_at'),
            estimated_completion=job.get('estimated_completion')
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get job status {job_id}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get job status: {str(e)}"
        )

@router.get("/active", response_model=List[str])
async def get_active_jobs():
    """
    Get list of all active job IDs
    
    Returns:
        List of active job IDs
    """
    try:
        active_jobs = [
            job_id for job_id, job in ACTIVE_JOBS.items()
            if job.get('status') in ['running', 'pending']
        ]
        return active_jobs
        
    except Exception as e:
        logger.error(f"Failed to get active jobs: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get active jobs: {str(e)}"
        )

# Helper functions for job management
def register_job(job_id: str, metadata: Dict = None):
    """Register a new job"""
    ACTIVE_JOBS[job_id] = {
        'status': 'pending',
        'started_at': logging.time.time(),
        'progress': 0.0,
        'metadata': metadata or {}
    }
    logger.info(f"Job {job_id} registered")

def update_job_status(job_id: str, status: str, progress: float = None):
    """Update job status and progress"""
    if job_id in ACTIVE_JOBS:
        ACTIVE_JOBS[job_id]['status'] = status
        if progress is not None:
            ACTIVE_JOBS[job_id]['progress'] = progress
        logger.info(f"Job {job_id} status updated to {status}")

def complete_job(job_id: str):
    """Mark job as completed and remove from active jobs"""
    if job_id in ACTIVE_JOBS:
        ACTIVE_JOBS[job_id]['status'] = 'completed'
        ACTIVE_JOBS[job_id]['completed_at'] = logging.time.time()
        # Optionally remove after cleanup
        # del ACTIVE_JOBS[job_id]
        logger.info(f"Job {job_id} completed")

def cleanup_old_jobs(max_age_hours: int = 24):
    """Clean up old completed jobs"""
    import time
    current_time = time.time()
    max_age_seconds = max_age_hours * 3600
    
    jobs_to_remove = []
    for job_id, job in ACTIVE_JOBS.items():
        if job.get('status') in ['completed', 'cancelled', 'failed']:
            completed_at = job.get('completed_at') or job.get('cancelled_at') or job.get('started_at')
            if current_time - completed_at > max_age_seconds:
                jobs_to_remove.append(job_id)
    
    for job_id in jobs_to_remove:
        del ACTIVE_JOBS[job_id]
        logger.info(f"Cleaned up old job {job_id}")
