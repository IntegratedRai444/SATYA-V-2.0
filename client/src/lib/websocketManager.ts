/**
 * WebSocket Connection Manager - OPTIMIZED
 * 
 * Manages WebSocket lifecycle with execution mode awareness:
 * - DEV MODE: Faster reconnection, more lenient error handling
 * - PRODUCTION MODE: Strict connection management, proper backoff
 * - Prevents connection storms
 * - Implements proper backoff with jitter
 */

import { getSession } from './authStore';
import { API_CONFIG } from './config/urls';

// Get execution mode from environment
const isDevelopmentMode = () => {
  return process.env.NODE_ENV === 'development' || 
         import.meta.env.MODE === 'development';
};

export interface WebSocketManagerState {
  isConnecting: boolean;
  isConnected: boolean;
  connectionAttempts: number;
  lastError: string | null;
}

// Event callback type
type EventCallback = (data?: any) => void;

class WebSocketManager {
  private static instance: WebSocketManager;
  private state: WebSocketManagerState;
  private ws: WebSocket | null = null;
  private reconnectTimeout: number | null = null;
  private messageQueue: any[] = [];
  private eventListeners: Map<string, EventCallback[]> = new Map();
  private pendingAuthToken: string | null = null;
  
  // Execution mode specific settings
  private get maxReconnectAttempts() {
    return isDevelopmentMode() ? 5 : 3; // More attempts in DEV
  }
  
  private get baseReconnectDelay() {
    return isDevelopmentMode() ? 500 : 1000; // Faster retry in DEV
  }
  
  private get maxReconnectDelay() {
    return isDevelopmentMode() ? 10000 : 30000; // Shorter max delay in DEV
  }

  private constructor() {
    this.state = {
      isConnecting: false,
      isConnected: false,
      connectionAttempts: 0,
      lastError: null,
    };
    
    // Only auto-connect if WebSocket endpoint is explicitly enabled
    if (isDevelopmentMode() && import.meta.env.VITE_ENABLE_WEBSOCKET === 'true') {
      this.connect();
    }
  }

  public static getInstance(): WebSocketManager {
    if (!WebSocketManager.instance) {
      WebSocketManager.instance = new WebSocketManager();
    }
    return WebSocketManager.instance;
  }

  /**
   * Connect to WebSocket
   */
  public async connect(): Promise<void> {
    if (import.meta.env.VITE_ENABLE_WEBSOCKET !== 'true') {
      return;
    }
    if (this.state.isConnecting || this.state.isConnected) {
      console.log('WebSocket already connecting or connected');
      return;
    }

    try {
      this.state.isConnecting = true;
      this.state.connectionAttempts++;
      
      console.log(`Connecting to WebSocket (attempt ${this.state.connectionAttempts}/${this.maxReconnectAttempts})`);

      // Get auth token
      const session = await getSession();
      const token = session?.access_token;
      this.pendingAuthToken = token || null;

      // Create WebSocket connection without token in URL
      const wsUrl = this.getWebSocketUrl();
      this.ws = new WebSocket(wsUrl);

      // Connection timeout
      const connectionTimeout = setTimeout(() => {
        if (this.ws && this.ws.readyState === WebSocket.CONNECTING) {
          this.ws.close();
          this.handleConnectionError('Connection timeout');
        }
      }, isDevelopmentMode() ? 5000 : 10000); // Shorter timeout in DEV

      this.ws.onopen = () => {
        clearTimeout(connectionTimeout);
        console.log('WebSocket connected successfully');
        this.state.isConnected = true;
        this.state.isConnecting = false;
        this.state.connectionAttempts = 0;
        this.state.lastError = null;
        
        // Send auth message if token is available
        if (this.pendingAuthToken) {
          this.ws!.send(JSON.stringify({ type: 'auth', token: this.pendingAuthToken }));
          this.pendingAuthToken = null;
        }
        
        // Send queued messages
        this.flushMessageQueue();
        
        // Emit connected event
        this.emit('connected', { timestamp: Date.now() });
      };

      this.ws.onclose = (event: CloseEvent) => {
        clearTimeout(connectionTimeout);
        console.log('❌ WebSocket disconnected', { code: event.code, reason: event.reason });
        this.state.isConnected = false;
        this.state.isConnecting = false;
        this.ws = null;

        // Only reconnect if not a normal closure and we haven't exceeded max attempts
        if (event.code !== 1000 && this.state.connectionAttempts < this.maxReconnectAttempts) {
          this.scheduleReconnect();
        } else if (this.state.connectionAttempts >= this.maxReconnectAttempts) {
          console.error('🚫 Max reconnection attempts reached');
          this.emit('maxReconnectAttemptsReached', { attempts: this.state.connectionAttempts });
        }
        
        this.emit('disconnected', { code: event.code, reason: event.reason });
      };

      this.ws.onerror = (error: Event) => {
        clearTimeout(connectionTimeout);
        console.error('❌ WebSocket error:', error);
        this.state.lastError = 'Connection error';
        this.ws = null;
        this.state.isConnected = false;
        this.state.isConnecting = false;
        
        this.emit('error', { error });
      };

      this.ws.onmessage = (event: MessageEvent) => {
        try {
          const data = JSON.parse(event.data);
          console.log('📨 WebSocket message received:', data.type || 'unknown');
          
          // Emit message event
          this.emit('message', data);
          
          // Emit specific message type events
          if (data.type) {
            this.emit(data.type, data);
          }
        } catch (error) {
          console.error('❌ Failed to parse WebSocket message:', error);
          this.emit('parseError', { error, rawMessage: event.data });
        }
      };

    } catch (error) {
      console.error('❌ Failed to create WebSocket:', error);
      this.handleConnectionError('Failed to create connection');
    }
  }

  /**
   * Handle connection errors consistently
   */
  private handleConnectionError(message: string): void {
    this.state.lastError = message;
    this.state.isConnecting = false;
    this.ws = null;
    
    if (this.state.connectionAttempts < this.maxReconnectAttempts) {
      this.scheduleReconnect();
    }
  }

  /**
   * Schedule reconnection with exponential backoff and jitter
   */
  private scheduleReconnect(): void {
    if (this.reconnectTimeout || this.state.isConnecting) {
      return;
    }

    // Exponential backoff with jitter
    const baseDelay = this.baseReconnectDelay;
    const maxDelay = this.maxReconnectDelay;
    const exponentialDelay = Math.min(
      baseDelay * Math.pow(2, this.state.connectionAttempts - 1),
      maxDelay
    );
    
    // Add jitter to prevent thundering herd
    const jitter = Math.random() * 1000;
    const delay = exponentialDelay + jitter;

    console.log(`🔄 Scheduling reconnect in ${Math.round(delay)}ms`);
    
    this.reconnectTimeout = window.setTimeout(() => {
      this.reconnectTimeout = null;
      this.connect();
    }, delay);
  }

  /**
   * Disconnect WebSocket
   */
  public disconnect(): void {
    if (this.reconnectTimeout) {
      clearTimeout(this.reconnectTimeout);
      this.reconnectTimeout = null;
    }

    if (this.ws) {
      this.ws.close(1000, 'Manual disconnect');
      this.ws = null;
    }

    this.state.isConnected = false;
    this.state.isConnecting = false;
    this.state.connectionAttempts = 0;
    this.messageQueue = [];
    
    console.log('🔌 WebSocket disconnected manually');
  }

  /**
   * Send message if connected, queue otherwise
   */
  public send(message: any): void {
    if (this.state.isConnected && this.ws) {
      try {
        this.ws.send(JSON.stringify(message));
        console.log('📤 WebSocket message sent:', message.type || 'unknown');
      } catch (error) {
        console.error('❌ Failed to send WebSocket message:', error);
        this.messageQueue.push(message);
      }
    } else {
      console.log('📦 WebSocket not connected, queuing message');
      this.messageQueue.push(message);
    }
  }

  /**
   * Send message immediately (no queue)
   */
  public sendImmediate(message: any): boolean {
    if (this.state.isConnected && this.ws) {
      try {
        this.ws.send(JSON.stringify(message));
        return true;
      } catch (error) {
        console.error('❌ Failed to send WebSocket message immediately:', error);
        return false;
      }
    }
    return false;
  }

  /**
   * Flush queued messages
   */
  private flushMessageQueue(): void {
    if (this.messageQueue.length > 0) {
      console.log(`📤 Flushing ${this.messageQueue.length} queued messages`);
      
      const queue = [...this.messageQueue];
      this.messageQueue = [];
      
      queue.forEach(message => {
        this.send(message);
      });
    }
  }

  /**
   * Get WebSocket URL
   */
  private getWebSocketUrl(): string {
    const baseUrl = API_CONFIG.WS_URL;
    const url = new URL(baseUrl);
    
    return url.toString();
  }

  /**
   * Get current state
   */
  public getState(): WebSocketManagerState {
    return { ...this.state };
  }

  /**
   * Check if connected
   */
  public isConnected(): boolean {
    return this.state.isConnected;
  }

  /**
   * Event handling
   */
  public on(event: string, callback: EventCallback): void {
    if (!this.eventListeners.has(event)) {
      this.eventListeners.set(event, []);
    }
    this.eventListeners.get(event)!.push(callback);
  }

  public off(event: string, callback: EventCallback): void {
    const listeners = this.eventListeners.get(event);
    if (listeners) {
      const index = listeners.indexOf(callback);
      if (index > -1) {
        listeners.splice(index, 1);
      }
    }
  }

  private emit(event: string, data?: any): void {
    const listeners = this.eventListeners.get(event);
    if (listeners) {
      listeners.forEach(callback => {
        try {
          callback(data);
        } catch (error) {
          console.error(`❌ Error in WebSocket event listener for ${event}:`, error);
        }
      });
    }
  }
}

// Export singleton instance
export const websocketManager = WebSocketManager.getInstance();
