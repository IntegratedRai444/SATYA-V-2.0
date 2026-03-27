"""Simplified Python API for System Testing"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from datetime import datetime

app = FastAPI(title="SatyaAI Test API", version="1.0.0")

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5175", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health_check():
    """Simple health check for testing"""
    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "service": "satyai-test-api"
    }

@app.post("/api/v2/analyze")
async def analyze_file():
    """Mock analysis endpoint for testing pipeline"""
    import time
    import uuid
    
    # Simulate processing time
    time.sleep(1)
    
    task_id = str(uuid.uuid4())
    
    return {
        "success": True,
        "data": {
            "taskId": task_id,
            "jobId": f"job_{task_id}",
            "status": "queued"
        },
        "message": "Analysis job queued successfully"
    }

@app.get("/api/v2/tasks/{task_id}")
async def get_task_status(task_id: str):
    """Mock task status endpoint"""
    import random
    
    return {
        "success": True,
        "data": {
            "id": task_id,
            "status": "completed",
            "confidence_score": random.uniform(0.7, 0.95),
            "result": {
                "prediction": "likely_real" if random.random() > 0.5 else "likely_fake",
                "confidence": random.uniform(0.7, 0.95)
            },
            "detection_details": {
                "modality": "image",
                "processing_time": 1.2,
                "model_version": "test-1.0"
            }
        }
    }

if __name__ == "__main__":
    print("🚀 Starting SatyaAI Test API on http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
