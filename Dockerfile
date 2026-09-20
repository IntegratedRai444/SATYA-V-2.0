# =======================================================
# SatyaAI Unified Production Dockerfile (Node.js + Python ML)
# =======================================================
FROM python:3.11-slim-bookworm

WORKDIR /app

# Prevent Python from writing pyc files and buffering stdout
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NODE_ENV=production \
    PORT=5001 \
    PYTHON_PORT=8000

# Install system dependencies + Node.js 20 + FFmpeg
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    gnupg \
    build-essential \
    ffmpeg \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && mkdir -p /etc/apt/keyrings \
    && curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.key | gpg --dearmor -o /etc/apt/keyrings/nodesource.gpg \
    && echo "deb [signed-by=/etc/apt/keyrings/nodesource.gpg] https://deb.nodesource.com/node_20.x nodistro main" | tee /etc/apt/sources.list.d/nodesource.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends nodejs \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first (speeds up build & keeps image lightweight)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Copy Python requirements and install
COPY server/python/requirements.txt ./server/python/
RUN pip install --no-cache-dir -r ./server/python/requirements.txt

# Copy root & server package manifests
COPY package*.json tsconfig.json ./
COPY server/package*.json ./server/

# Install root & server Node dependencies (including devDependencies for esbuild)
RUN npm install --include=dev --legacy-peer-deps && \
    cd server && npm install --ignore-scripts --include=dev --legacy-peer-deps && \
    cp -rn node_modules/* /app/node_modules/ 2>/dev/null || true && \
    cd /app

ENV NODE_PATH=/app/node_modules:/app/server/node_modules

COPY server/ ./server/
COPY shared/ ./shared/
RUN npm run build:server

# Copy Python service code
COPY server/python/ ./server/python/

# Create runtime directories & startup script
RUN mkdir -p /app/uploads /app/logs /app/server/python/uploads
COPY start.sh ./start.sh
RUN chmod +x ./start.sh

# Expose Gateway port
EXPOSE 5001

# Healthcheck
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD curl -f http://localhost:${PORT:-5001}/health || exit 1

# Start both Node & Python services
CMD ["/bin/bash", "./start.sh"]
