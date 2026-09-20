#!/bin/sh
set -e

echo "=================================================="
echo "🚀 Starting SATYA AI Unified Production Services"
echo "=================================================="

# Default ports
export PYTHON_PORT=${PYTHON_PORT:-8000}
export PORT=${PORT:-5001}
export PYTHON_SERVICE_URL="http://127.0.0.1:${PYTHON_PORT}"
export PYTHON_URL="http://127.0.0.1:${PYTHON_PORT}"

# Start Python FastAPI ML Engine in the background
echo "🤖 Starting Python ML Engine on port ${PYTHON_PORT}..."
cd /app/server/python
python3 -m uvicorn main_api:app --host 0.0.0.0 --port ${PYTHON_PORT} &
PYTHON_PID=$!

# Wait for Python service to initialize
echo "⏳ Waiting for Python ML Engine to become ready..."
sleep 4

# Start Node.js API Gateway in the foreground
echo "🌐 Starting Node.js API Gateway on port ${PORT}..."
cd /app
node dist/index.js &
NODE_PID=$!

# Handle graceful shutdown
trap "kill -TERM $PYTHON_PID $NODE_PID 2>/dev/null" SIGINT SIGTERM

# Wait for both processes
wait -n $PYTHON_PID $NODE_PID
