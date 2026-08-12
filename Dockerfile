# Multi-stage Dockerfile for SatyaAI

# Stage 1: Build frontend
FROM node:20.11.0-alpine3.19 AS frontend-builder

WORKDIR /app/client

# Copy client package files
COPY client/package*.json ./

# Install client dependencies
RUN npm ci --omit=dev

# Copy client source
COPY client/ ./

# Build client
RUN npm run build

# Stage 2: Build backend
FROM node:20.11.0-alpine3.19 AS backend-builder

WORKDIR /app

# Copy package files
COPY package*.json ./

# Install dependencies
RUN npm ci --omit=dev

# Copy server source
COPY server/ ./server/
COPY tsconfig.json ./

# Build server
RUN npm run build

# Stage 3: Production image
FROM node:20.11.0-alpine3.19

# Install Python
RUN apk add --no-cache python3 py3-pip

# Create non-root user
RUN addgroup -g 1001 -S nodejs && \
    adduser -S nodejs -u 1001

WORKDIR /app

# Copy Node.js dependencies
COPY --from=backend-builder /app/node_modules ./node_modules
COPY --from=backend-builder /app/dist ./dist
COPY --from=backend-builder /app/package.json ./

# Copy frontend build
COPY --from=frontend-builder /app/client/dist ./client/dist

# Create necessary directories and set ownership
RUN mkdir -p /app/uploads /app/database /app/logs && \
    chown -R nodejs:nodejs /app

# Switch to non-root user
USER nodejs

# Set environment variables
ENV NODE_ENV=production
ENV PORT=5001
ENV PYTHON_PORT=8000

# Expose ports
EXPOSE 5001

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=40s --retries=3 \
  CMD node -e "require('http').get('http://localhost:5001/health', (r) => {process.exit(r.statusCode === 200 ? 0 : 1)})"

# Start application
CMD ["npm", "start"]
