#!/bin/bash
set -e

echo "=================================================="
echo "🚀 Starting SATYA AI Unified Production Services"
echo "=================================================="

# Ensure proper port assignments
export PYTHON_PORT=${PYTHON_PORT:-8000}
export PORT=${PORT:-5001}
export PYTHON_SERVICE_URL="http://127.0.0.1:${PYTHON_PORT}"
export PYTHON_URL="http://127.0.0.1:${PYTHON_PORT}"
export PYTHON_HEALTH_CHECK_URL="http://127.0.0.1:${PYTHON_PORT}/health"
export NODE_PATH="/app/node_modules:/app/server/node_modules"
export JWT_SECRET="${JWT_SECRET:-${SECRET_KEY:-2f8bdba763d278c23a8e9999f2a37f3e2571952edc660bdd98c87ca58ee3a26d3}}"
export JWT_SECRET_KEY="${JWT_SECRET_KEY:-$JWT_SECRET}"
export SUPABASE_JWT_SECRET="${SUPABASE_JWT_SECRET:-$JWT_SECRET}"
export CORS_ORIGIN="${CORS_ORIGIN:-*}"
export HF_TOKEN="${HF_TOKEN:-${HUGGINGFACE_TOKEN:-${HUGGINGFACE_API_KEY:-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}}}"
export HUGGINGFACE_TOKEN="$HF_TOKEN"
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"

# Ensure runtime directories exist
mkdir -p /app/uploads/temp /app/logs /app/server/python/uploads

# Function to handle shutdown
cleanup() {
    echo "Shutting down processes..."
    if [ -n "$PYTHON_PID" ]; then kill -TERM "$PYTHON_PID" 2>/dev/null || true; fi
    if [ -n "$NODE_PID" ]; then kill -TERM "$NODE_PID" 2>/dev/null || true; fi
}
trap cleanup INT TERM EXIT

# Start Python FastAPI ML Engine in the background
echo "🤖 Starting Python ML Engine on port ${PYTHON_PORT}..."
cd /app/server/python
python3 -m uvicorn main_api:app --host 0.0.0.0 --port ${PYTHON_PORT} &
PYTHON_PID=$!

# Wait for Python engine to be healthy
echo "⏳ Waiting for Python ML microservice to be ready..."
for i in $(seq 1 60); do
    if curl -s -f "http://127.0.0.1:${PYTHON_PORT}/health" > /dev/null 2>&1; then
        echo "✅ Python ML Engine is ready (took ${i}s)"
        break
    fi
    sleep 1
done

# Start Node.js API Gateway in the background
echo "🌐 Starting Node.js API Gateway on port ${PORT}..."
cd /app
node dist/index.js &
NODE_PID=$!

# Wait for both processes
wait -n $PYTHON_PID $NODE_PID
