# Multi-stage Dockerfile for SatyaAI

# Stage 1: Build frontend
FROM node:20.11.0-alpine3.19 AS frontend-builder

WORKDIR /app/client

# Copy client package files
COPY client/package*.json ./

# Install all client dependencies (including devDependencies required for vite build)
RUN npm ci

# Copy client source
COPY client/ ./

# Build client
RUN npm run build

# Stage 2: Build backend
FROM node:20.11.0-alpine3.19 AS backend-builder

WORKDIR /app

# Copy root package files and tsconfig
COPY package*.json tsconfig.json ./

# Install all dependencies required to build the server
RUN npm ci

# Copy server source
COPY server/ ./server/

# Build server bundle
RUN npm run build:server

# Stage 3: Production image
FROM node:20.11.0-alpine3.19

WORKDIR /app

# Copy package files and install only production dependencies
COPY package*.json ./
RUN npm ci --omit=dev

# Create non-root user
RUN addgroup -g 1001 -S nodejs && \
    adduser -S nodejs -u 1001

# Copy compiled server code from backend-builder
COPY --from=backend-builder /app/dist ./dist

# Copy static frontend build from frontend-builder
COPY --from=frontend-builder /app/client/dist ./client/dist

# Create necessary runtime directories and set ownership
RUN mkdir -p /app/uploads /app/logs && \
    chown -R nodejs:nodejs /app

# Switch to non-root user
USER nodejs

# Set environment variables
ENV NODE_ENV=production
ENV PORT=5001

# Expose port
EXPOSE 5001

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=40s --retries=3 \
  CMD node -e "require('http').get('http://localhost:5001/health', (r) => {process.exit(r.statusCode === 200 ? 0 : 1)})"

# Start application
CMD ["node", "dist/index.js"]
