#!/bin/bash
set -e

echo "🚀 Deploying SATYA AI..."

# Load environment variables
if [ -f .env ]; then
  export $(cat .env | grep -v '^#' | xargs)
fi

# Build Docker images
echo "🔨 Building Docker images..."
docker-compose build

# Run database migrations
echo "🗄️  Running database migrations..."
# TODO: Add migration command here

# Start services
echo "▶️  Starting services..."
docker-compose up -d

# Wait for services to be healthy
echo "⏳ Waiting for services to be healthy..."
sleep 30

# Run health checks
echo "🏥 Running health checks..."
curl -f http://localhost:5001/api/health || exit 1
curl -f http://localhost:8000/health || exit 1

echo "✅ Deployment complete!"
echo "Frontend: http://localhost:3000"
echo "API: http://localhost:5001/api/v2"
echo "Python ML: http://localhost:8000"
