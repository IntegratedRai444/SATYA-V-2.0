import { Server as HttpServer } from 'http';
import { WebSocket, WebSocketServer as WSServer } from 'ws';
import { v4 as uuidv4 } from 'uuid';
import { logger } from '../config/logger';
import { getSupabaseClient } from '../lib/supabase';
import { setInterval, clearInterval } from 'timers';
import { URL } from 'url';
import { validateSupabaseToken } from '../middleware/auth.middleware';

// Get centralized Supabase client
const supabaseAdmin = getSupabaseClient();

interface WebSocketClient extends WebSocket {
  id: string;
  userId?: string;
  isAlive: boolean;
  lastPing?: number;
  metadata?: Record<string, unknown>;
  ip?: string;
  userAgent?: string;
  connectedAt?: string;
  subscriptions?: string[];
  authenticated?: boolean;
}

export class WebSocketManager {
  private wss: WSServer | null = null;
  private clients: Set<WebSocketClient> = new Set();
  private heartbeatInterval: ReturnType<typeof setInterval> | null = null;
  private readonly HEARTBEAT_INTERVAL = 30000; // 30 seconds
  private readonly PING_TIMEOUT = 10000; // 10 seconds
  private readonly MAX_CONNECTIONS = 1000;
  private readonly MAX_CONNECTIONS_PER_IP = 10;

  constructor(server?: HttpServer) {
    if (server) {
      this.wss = new WSServer({ 
        server,
        path: '/api/v2/dashboard/ws',
        clientTracking: true,
        verifyClient: this.verifyClient.bind(this),
        maxPayload: 1024 * 1024, // 1MB max payload
        perMessageDeflate: {
          zlibDeflateOptions: {
            chunkSize: 1024,
            memLevel: 7,
            level: 3
          },
          zlibInflateOptions: {
            chunkSize: 10 * 1024
          },
          clientNoContextTakeover: true,
          serverNoContextTakeover: true,
          serverMaxWindowBits: 10,
          concurrencyLimit: 10,
          threshold: 1024
        }
      });

      this.setupEventHandlers();
      this.setupHeartbeat();
      
      logger.info('WebSocket server initialized with enhanced security settings');
    }
  }

  private setupEventHandlers() {
    if (!this.wss) return;
    
    this.wss.on('connection', (ws: WebSocketClient, req) => {
      const ip = req.socket.remoteAddress || 'unknown';
      const userAgent = req.headers['user-agent'] || 'unknown';

      // Set client metadata
      ws.id = uuidv4();
      ws.isAlive = true;
      ws.ip = ip;
      ws.userAgent = userAgent;
      ws.connectedAt = new Date().toISOString();

      // Add rate limiting and connection limits
      if (this.clients.size >= this.MAX_CONNECTIONS) {
        logger.warn(`Connection rejected: Maximum connections (${this.MAX_CONNECTIONS}) reached`);
        ws.close(1013, 'Server busy');
        return;
      }

      if (this.getClientCountByIp(ip) >= this.MAX_CONNECTIONS_PER_IP) {
        logger.warn(`Connection rejected: Too many connections from IP ${ip}`);
        ws.close(1008, 'Too many connections from your IP');
        return;
      }

      this.clients.add(ws);

      // Setup message handler with rate limiting
      let lastMessageTime = 0;
      const MESSAGE_RATE_LIMIT = 100; // ms between messages

      ws.on('message', (data: string) => {
        try {
          const now = Date.now();
          if (now - lastMessageTime < MESSAGE_RATE_LIMIT) {
            logger.warn(`Rate limit exceeded for client ${ws.id}`);
            this.sendError(ws, 'Rate limit exceeded', 429);
            return;
          }
          lastMessageTime = now;

          const message = JSON.parse(data);
          this.handleMessage(ws, message);
        } catch (error) {
          logger.error(`Error processing message from ${ws.id}:`, error);
          this.sendError(ws, 'Invalid message format');
        }
      });

      // Heartbeat handlers
      ws.on('pong', () => {
        ws.isAlive = true;
        ws.lastPing = Date.now();
      });

      // Close handler with cleanup
      ws.on('close', (code, reason) => {
        this.handleClose(ws, code, reason.toString());
      });

      // Error handler
      ws.on('error', (error) => {
        logger.error(`WebSocket error for client ${ws.id}:`, error);
        this.handleClose(ws, 1011, 'Internal server error');
      });

      logger.info(`Client connected: ${ws.id} (IP: ${ip}, User-Agent: ${userAgent})`);

      // Send connection established message
      this.send(ws, {
        type: 'connection_established',
        clientId: ws.id,
        timestamp: Date.now(),
        maxMessageSize: '1MB',
        heartbeatInterval: this.HEARTBEAT_INTERVAL / 1000 + 's'
      });

      // Set up initial ping
      ws.ping();
    });

    // Handle server errors
    this.wss.on('error', (error) => {
      logger.error('WebSocket server error:', error);
    });
  }

  public isHealthy(): boolean {
    return this.wss !== null && this.clients.size < this.MAX_CONNECTIONS;
  }

  public getConnectedClientsCount(): number {
    return this.clients.size;
  }

  public getConnectionStats() {
    return {
      totalConnections: this.clients.size,
      maxConnections: this.MAX_CONNECTIONS,
      connectionsByIp: this.getConnectionsByIp(),
      uptime: process.uptime()
    };
  }

  private getConnectionsByIp(): Record<string, number> {
    const ipCounts: Record<string, number> = {};
    this.clients.forEach(client => {
      if (client.ip) {
        ipCounts[client.ip] = (ipCounts[client.ip] || 0) + 1;
      }
    });
    return ipCounts;
  }

  private async verifyClient(
    info: { origin: string; secure: boolean; req: import('http').IncomingMessage },
    callback: (res: boolean, code?: number, message?: string) => void
  ) {
    try {
      const req = info.req as import('http').IncomingMessage & {
        user?: unknown;
      };
      
      // Check total connections
      if (this.clients.size >= this.MAX_CONNECTIONS) {
        logger.warn('Connection rejected: Maximum connections reached');
        return callback(false, 401, 'Server busy');
      }

      // Try to extract token from query param or Authorization header
      const token = this.getTokenFromRequest(req);
      
      if (!token) {
        logger.info('WebSocket connection accepted without token - awaiting auth message', {
          origin: info.origin,
          ip: req.socket.remoteAddress
        });
        return callback(true);
      }

      // Validate token with Supabase
      const user = await validateSupabaseToken(token);
      
      if (!user) {
        logger.warn('WebSocket connection rejected: Invalid token', {
          origin: info.origin,
          ip: req.socket.remoteAddress
        });
        return callback(false, 401, 'Invalid token');
      }

      // Store user info for later use
      req.user = user;

      // Connection accepted
      callback(true);

    } catch (error) {
      logger.error('WebSocket verification error:', error);
      callback(false, 500, 'Internal server error');
    }
  }

  private getTokenFromRequest(req: import('http').IncomingMessage): string | null {
    // Check Authorization header
    const authHeader = req.headers['authorization'];
    if (authHeader && authHeader.startsWith('Bearer ')) {
      return authHeader.split(' ')[1];
    }

    // Check query parameter
    if (req.url) {
      const url = new URL(req.url, `http://${req.headers.host}`);
      return url.searchParams.get('token');
    }

    return null;
  }

  private async handleMessage(ws: WebSocketClient, message: Record<string, unknown>) {
    // Validate message structure
    if (typeof message !== 'object' || message === null) {
      this.sendError(ws, 'Invalid message format');
      return;
    }

    // Log message for debugging (without sensitive data)
    const logMessage = { ...message };
    if (logMessage.token) logMessage.token = '***';
    if (logMessage.password) logMessage.password = '***';

    logger.debug(`Message from ${ws.id}:`, logMessage);

    // Require authentication for all non-auth and non-ping messages
    if (!ws.authenticated && message.type !== 'auth' && message.type !== 'ping') {
      this.sendError(ws, 'Authentication required. Send an auth message first.');
      return;
    }

    // Handle different message types
    try {
      switch (message.type) {
        case 'ping':
          this.send(ws, {
            type: 'pong',
            timestamp: Date.now(),
            serverTime: new Date().toISOString()
          });
          break;

        case 'subscribe':
          this.handleSubscribe(ws, message);
          break;

        case 'unsubscribe':
          this.handleUnsubscribe(ws, message);
          break;

        case 'echo':
          // Simple echo service for testing
          this.send(ws, {
            type: 'echo',
            timestamp: Date.now(),
            data: message.data
          });
          break;

        case 'auth':
          this.handleAuth(ws, message);
          break;

        case 'SUBSCRIBE_JOB':
          this.handleSubscribeJob(ws, message);
          break;

        default:
          if (message.jobId) {
            await supabaseAdmin
              .from('tasks')
              .select('id,result')
              .eq('id', message.jobId)
              .single();
          }
          this.sendError(ws, 'Unknown message type', 4004);
      }
    } catch (error) {
      logger.error(`Error handling message from ${ws.id}:`, error);
      this.sendError(ws, 'Internal server error', 5001);
    }
  }

  private getClientCountByIp(ip: string): number {
    let count = 0;
    for (const client of this.clients) {
      if (client.ip === ip) {
        count++;
      }
    }
    return count;
  }

  private async handleAuth(ws: WebSocketClient, message: Record<string, unknown>) {
    try {
      const token = message.token as string | undefined;
      
      if (!token) {
        this.sendError(ws, 'Token is required for authentication');
        return;
      }

      const user = await validateSupabaseToken(token);
      
      if (!user) {
        this.sendError(ws, 'Invalid authentication token');
        return;
      }

      ws.userId = (user as { id: string }).id;
      ws.authenticated = true;

      this.send(ws, {
        type: 'auth_success',
        userId: ws.userId,
        timestamp: Date.now()
      });

      logger.info(`WebSocket client ${ws.id} authenticated as user ${ws.userId}`);
    } catch (error) {
      logger.error(`WebSocket auth error for ${ws.id}:`, error);
      this.sendError(ws, 'Authentication failed');
    }
  }

  private handleSubscribe(ws: WebSocketClient, data: Record<string, unknown>) {
    try {
      if (!data.channel) {
        throw new Error('Channel is required');
      }
      
      // Initialize subscriptions array if it doesn't exist
      if (!ws.subscriptions) {
        ws.subscriptions = [];
      }
      
      // Check subscription limit (e.g., max 10 subscriptions per client)
      const MAX_SUBSCRIPTIONS = 10;
      if (ws.subscriptions.length >= MAX_SUBSCRIPTIONS) {
        throw new Error(`Maximum of ${MAX_SUBSCRIPTIONS} subscriptions allowed`);
      }
      
      // Add to subscriptions if not already subscribed
      if (!ws.subscriptions.includes(data.channel as string)) {
        ws.subscriptions.push(data.channel as string);
        logger.debug(`Client ${ws.id} subscribed to channel: ${data.channel as string}`);
      }
      
      this.send(ws, {
        type: 'subscription_success',
        channel: data.channel,
        subscriptionCount: ws.subscriptions.length
      });
    } catch (error) {
      this.sendError(ws, error instanceof Error ? error.message : 'Unknown error');
    }
  }

  private handleSubscribeJob(ws: WebSocketClient, message: Record<string, unknown>) {
    try {
      const jobId = (message.payload as Record<string, unknown>)?.jobId as string | undefined;
      if (!jobId) {
        return this.sendError(ws, 'jobId is required', 4003);
      }

      if (!ws.subscriptions) {
        ws.subscriptions = [];
      }

      const channel = `job:${jobId}`;
      if (!ws.subscriptions.includes(channel)) {
        ws.subscriptions.push(channel);
        logger.debug(`Client ${ws.id} subscribed to job: ${jobId}`);
      }

      this.send(ws, {
        type: 'subscription_success',
        channel,
        subscriptionCount: ws.subscriptions.length
      });
    } catch (error) {
      this.sendError(ws, error instanceof Error ? error.message : 'Unknown error');
    }
  }

  private setupHeartbeat() {
    // Clear existing interval if any
    if (this.heartbeatInterval) {
      clearInterval(this.heartbeatInterval);
    }

    // Set up new interval
    this.heartbeatInterval = setInterval(() => {
      this.clients.forEach((ws) => {
        // Check if client is still alive
        if (!ws.isAlive) {
          logger.warn(`Client ${ws.id} did not respond to ping, terminating connection`);
          this.handleClose(ws, 4001, 'No ping response');
          return;
        }

        // Mark as not alive and send ping
        ws.isAlive = false;
        ws.ping();
      });
    }, this.HEARTBEAT_INTERVAL);
  }

  private send(ws: WebSocketClient, data: Record<string, unknown>) {
    if (ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(data));
    }
  }

  private sendError(ws: WebSocketClient, message: string, code: number = 4000) {
    const errorResponse = {
      type: 'error',
      error: {
        code,
        message,
        timestamp: new Date().toISOString(),
        requestId: `${ws.id}-${Date.now()}`
      }
    };

    // Log the error
    logger.warn(`Sending error to ${ws.id}:`, {
      code,
      message,
      ip: ws.ip,
      userAgent: ws.userAgent
    });

    // Send the error response
    this.send(ws, errorResponse);
  }

  private handleClose(ws: WebSocketClient, code?: number, reason?: string) {
    // Remove from clients set
    this.clients.delete(ws);
    
    // Log disconnection
    logger.info(`Client disconnected: ${ws.id} (Code: ${code}, Reason: ${reason || 'No reason provided'})`);
    
    // Clean up any resources
    if (ws.readyState === WebSocket.OPEN) {
      ws.terminate();
    }
  }

  private handleUnsubscribe(ws: WebSocketClient, data: Record<string, unknown>) {
    try {
      // Validate unsubscription request
      if (!data.channel || typeof data.channel !== 'string') {
        return this.sendError(ws, 'Invalid channel', 4003);
      }

      // Remove from subscriptions if it exists
      if (ws.subscriptions?.includes(data.channel)) {
        ws.subscriptions = ws.subscriptions.filter(ch => ch !== data.channel);
        logger.debug(`Client ${ws.id} unsubscribed from ${data.channel}`);
      }

      // Send acknowledgment
      this.send(ws, {
        type: 'unsubscription_ack',
        channel: data.channel,
        success: true,
        timestamp: Date.now(),
        subscriptionCount: ws.subscriptions?.length || 0
      });
    } catch (error) {
      this.sendError(ws, error instanceof Error ? error.message : 'Failed to process unsubscribe request');
    }
  }

  // Public methods for external use
  public sendEventToUser(userId: string, event: Record<string, unknown>): void {
    let sentCount = 0;
    let failedCount = 0;

    this.clients.forEach((ws) => {
      if (ws.userId === userId && ws.readyState === WebSocket.OPEN) {
        try {
          this.send(ws, event);
          sentCount++;
        } catch (error) {
          failedCount++;
          logger.error(`Failed to send event to user ${userId}:`, error);
        }
      }
    });

    if (sentCount > 0 || failedCount > 0) {
      logger.debug(`Event sent to user ${userId}`, {
        sentCount,
        failedCount,
        eventType: event.type
      });
    }
  }

  public sendJobUpdate(userId: string, jobId: string, status: string, progress?: number, message?: string): void {
    this.sendEventToUser(userId, {
      type: 'JOB_UPDATE',
      jobId,
      status,
      progress: progress || 0,
      message: message || '',
      timestamp: Date.now()
    });
  }

  public sendJobCompleted(userId: string, jobId: string, result: Record<string, unknown>): void {
    this.sendEventToUser(userId, {
      type: 'JOB_COMPLETED',
      jobId,
      status: 'completed',
      result,
      timestamp: Date.now()
    });
  }

  public sendJobCancelled(userId: string, jobId: string): void {
    this.sendEventToUser(userId, {
      type: 'JOB_CANCELLED',
      jobId,
      status: 'cancelled',
      timestamp: Date.now()
    });
  }

  public sendJobFailed(userId: string, jobId: string, error: string): void {
    this.sendEventToUser(userId, {
      type: 'JOB_FAILED',
      jobId,
      status: 'failed',
      error,
      timestamp: Date.now()
    });
  }

  public initialize(server: HttpServer): void {
    if (!this.wss) {
      this.wss = new WSServer({ 
        server,
        clientTracking: true,
        verifyClient: this.verifyClient.bind(this),
        maxPayload: 1024 * 1024, // 1MB max payload
        perMessageDeflate: {
          zlibDeflateOptions: {
            chunkSize: 1024,
            memLevel: 7,
            level: 3
          },
          zlibInflateOptions: {
            chunkSize: 10 * 1024
          },
          clientNoContextTakeover: true,
          serverNoContextTakeover: true,
          serverMaxWindowBits: 10,
          concurrencyLimit: 10,
          threshold: 1024
        }
      });

      this.setupEventHandlers();
      this.setupHeartbeat();
      
      logger.info('WebSocket server initialized with enhanced security settings');
    }
  }

  public shutdown(): void {
    if (this.heartbeatInterval) {
      clearInterval(this.heartbeatInterval);
      this.heartbeatInterval = null;
    }

    if (this.wss) {
      this.wss.close();
    }

    this.clients.clear();
    logger.info('[WS SERVER] WebSocket server shutdown complete');
  }
}

// Export singleton instance
const webSocketManager = new WebSocketManager();
export default webSocketManager;
