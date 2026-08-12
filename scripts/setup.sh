#!/bin/bash
set -e

echo "🚀 Setting up SATYA AI development environment..."

# Check prerequisites
command -v node >/dev/null 2>&1 || { echo "❌ Node.js is required but not installed. Aborting."; exit 1; }
command -v npm >/dev/null 2>&1 || { echo "❌ npm is required but not installed. Aborting."; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "❌ Python 3.10+ is required but not installed. Aborting."; exit 1; }
command -v pip >/dev/null 2>&1 || { echo "❌ pip is required but not installed. Aborting."; exit 1; }

# Check Node.js version
NODE_VERSION=$(node -v | cut -d'v' -f2 | cut -d'.' -f1)
if [ "$NODE_VERSION" -lt 18 ]; then
  echo "❌ Node.js 18+ is required. Current: $(node -v)"
  exit 1
fi

# Check Python version
PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
if [ "$(printf '%s\n' '3.10' "$PYTHON_VERSION" | sort -V | head -n1)" != '3.10' ]; then
  echo "❌ Python 3.10+ is required. Current: $PYTHON_VERSION"
  exit 1
fi

echo "✅ Prerequisites check passed"

# Install root dependencies
echo "📦 Installing root dependencies..."
npm install

# Install client dependencies
echo "📦 Installing client dependencies..."
cd client && npm install && cd ..

# Install server dependencies
echo "📦 Installing server dependencies..."
cd server && npm install && cd ..

# Install Python dependencies
echo "📦 Installing Python dependencies..."
cd server/python && pip install -r requirements.txt && cd ../..

# Create environment files if they don't exist
if [ ! -f .env ]; then
  echo "📝 Creating root .env from .env.example..."
  cp .env.example .env
  echo "⚠️  Please edit .env with your actual credentials"
fi

if [ ! -f client/.env ]; then
  echo "📝 Creating client .env from .env.example..."
  cp client/.env.example client/.env
fi

if [ ! -f server/.env ]; then
  echo "📝 Creating server .env from .env.example..."
  cp server/.env.example server/.env
fi

# Create required directories
echo "📁 Creating required directories..."
mkdir -p uploads logs database/migrations

echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Edit .env files with your actual credentials"
echo "2. Run 'npm run dev' to start all services"
echo "3. Visit http://localhost:3000 to access the app"
