import { useEffect, useRef, useState, useCallback } from 'react';
import logger from '../lib/logger';
import { getAccessToken } from '../lib/auth/getAccessToken';

export interface WebSocketMessage {
    type: string;
    data?: unknown;
    payload?: unknown;
    error?: string;
    timestamp?: string;
    id?: string;
    jobId?: string;
}

export interface BaseWebSocketOptions {
    autoConnect?: boolean;
    reconnectAttempts?: number;
    reconnectInterval?: number;
    url?: string;
    onMessage?: (message: WebSocketMessage) => void;
    onError?: (error: Error) => void;
    onConnected?: () => void;
    onDisconnected?: () => void;
}

/**
 * Simplified Base WebSocket hook with proper cleanup and memory management
 * Focuses on core functionality without over-engineering
 */
export function useBaseWebSocket(options: BaseWebSocketOptions = {}) {
    const {
        autoConnect = true,
        reconnectAttempts = 5,
        reconnectInterval = 3000,
        url,
        onMessage,
        onError,
        onConnected,
        onDisconnected,
    } = options;

    const [isConnected, setIsConnected] = useState(false);
    const [connectionError, setConnectionError] = useState<string | null>(null);
    const [connectionStatus, setConnectionStatus] = useState<'connected' | 'connecting' | 'disconnected' | 'error'>('disconnected');

    const wsRef = useRef<WebSocket | null>(null);
    const reconnectCountRef = useRef(0);
    const reconnectTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
    const messageHandlersRef = useRef<Set<(message: WebSocketMessage) => void>>(new Set());
    const isMountedRef = useRef(true);
    const connectionAttemptedRef = useRef(false);
    const connectRef = useRef<() => void>(() => {});

    // Get WebSocket URL with authentication
    const getWebSocketUrlAndToken = useCallback(async () => {
        if (url) return { wsUrl: url, token: null as string | null };

        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const configured = import.meta.env.VITE_WS_URL;
        
        try {
            const token = await getAccessToken();

            if (configured) {
                const hasProtocol = /^wss?:\/\//i.test(configured);
                const baseUrl = hasProtocol ? configured : `${protocol}//${configured}`;
                const wsUrl = new URL(baseUrl);
                const path = wsUrl.pathname && wsUrl.pathname !== '/' ? wsUrl.pathname : '/api/v2/dashboard/ws';
                wsUrl.pathname = path;
                return { wsUrl: wsUrl.toString(), token };
            }

            // If VITE_API_URL is configured, derive WebSocket URL from it
            const apiUrl = import.meta.env.VITE_API_URL;
            if (apiUrl) {
                const wsBase = apiUrl.replace(/^http/, 'ws');
                const wsUrl = new URL(wsBase);
                const path = wsUrl.pathname.replace(/\/api\/v2\/?$/, '').replace(/\/api\/?$/, '');
                wsUrl.pathname = `${path}/api/v2/dashboard/ws`;
                return { wsUrl: wsUrl.toString(), token };
            }

            // Fallback for production (current host) or local development (localhost:5001)
            const host = window.location.hostname !== 'localhost' && window.location.hostname !== '127.0.0.1' && window.location.host
                ? window.location.host
                : 'localhost:5001';

            return { wsUrl: `${protocol}//${host}/api/v2/dashboard/ws`, token };
        } catch (error: unknown) {
            logger.error('Failed to get WebSocket URL:', error instanceof Error ? error : new Error(String(error)));
            throw error instanceof Error ? error : new Error(String(error));
        }
    }, [url]);

    // Handle incoming messages
    const handleMessage = useCallback((event: MessageEvent) => {
        try {
            const parsedMessage: WebSocketMessage = JSON.parse(event.data);
            
            // Call registered handlers
            messageHandlersRef.current.forEach(handler => {
                try {
                    handler(parsedMessage);
                } catch (error) {
                    logger.error('Error in message handler', error as Error);
                }
            });

            // Call global message handler
            onMessage?.(parsedMessage);
        } catch (error: unknown) {
            logger.error('Failed to parse WebSocket message:', error instanceof Error ? error : new Error(String(error)));
        }
    }, [onMessage]);

    // Handle WebSocket connection (disabled unless VITE_ENABLE_WEBSOCKET=true)
    const connect = useCallback(async () => {
        if (import.meta.env.VITE_ENABLE_WEBSOCKET !== 'true') {
            return;
        }
        if (connectionAttemptedRef.current || !isMountedRef.current) return;
        connectionAttemptedRef.current = true;

        try {
            setConnectionStatus('connecting');
            setConnectionError(null);

            const { wsUrl, token } = await getWebSocketUrlAndToken();
            const ws = new WebSocket(wsUrl);
            wsRef.current = ws;

            ws.onopen = () => {
                if (!isMountedRef.current) return;
                setIsConnected(true);
                setConnectionStatus('connected');
                setConnectionError(null);
                reconnectCountRef.current = 0;
                onConnected?.();
                logger.info('WebSocket connected');

                // Send auth message if token is available
                if (token) {
                    ws.send(JSON.stringify({ type: 'auth', token }));
                }
            };

            ws.onmessage = handleMessage;

            ws.onclose = (event) => {
                if (!isMountedRef.current) return;
                setIsConnected(false);
                setConnectionStatus('disconnected');
                onDisconnected?.();
                logger.info('WebSocket disconnected', { code: event.code, reason: event.reason });

                // Attempt reconnection if not explicitly closed
                if (event.code !== 1000 && reconnectCountRef.current < reconnectAttempts) {
                    reconnectCountRef.current++;
                    const delay = reconnectInterval * Math.pow(2, reconnectCountRef.current - 1);
                    
                    reconnectTimeoutRef.current = setTimeout(() => {
                        if (isMountedRef.current) {
                            connectionAttemptedRef.current = false;
                            connectRef.current();
                        }
                    }, delay);
                    
                    logger.info(`WebSocket reconnecting in ${delay}ms (attempt ${reconnectCountRef.current})`);
                }
            };

            ws.onerror = (error) => {
                if (!isMountedRef.current) return;
                const errorMessage = 'WebSocket connection error';
                setConnectionError(errorMessage);
                setConnectionStatus('error');
                onError?.(new Error(errorMessage));
                logger.error('WebSocket error:', error instanceof Error ? error : new Error('WebSocket error'));
            };

        } catch (error) {
            if (!isMountedRef.current) return;
            const errorMessage = error instanceof Error ? error.message : 'Failed to connect';
            setConnectionError(errorMessage);
            setConnectionStatus('error');
            onError?.(error instanceof Error ? error : new Error(errorMessage));
            logger.error('WebSocket connection failed:', error instanceof Error ? error : new Error(String(error)));
        }
    }, [getWebSocketUrlAndToken, handleMessage, onConnected, onDisconnected, onError, reconnectAttempts, reconnectInterval]);

    useEffect(() => {
        connectRef.current = connect;
    }, [connect]);

    // Disconnect WebSocket
    const disconnect = useCallback(() => {
        if (reconnectTimeoutRef.current) {
            clearTimeout(reconnectTimeoutRef.current);
            reconnectTimeoutRef.current = null;
        }

        if (wsRef.current) {
            wsRef.current.close(1000, 'Disconnected by user');
            wsRef.current = null;
        }

        setIsConnected(false);
        setConnectionStatus('disconnected');
        connectionAttemptedRef.current = false;
    }, []);

    // Send message
    const sendMessage = useCallback((message: WebSocketMessage) => {
        if (wsRef.current?.readyState === WebSocket.OPEN) {
            wsRef.current.send(JSON.stringify(message));
            return true;
        }
        return false;
    }, []);

    // Add message handler
    const addMessageHandler = useCallback((handler: (message: WebSocketMessage) => void) => {
        messageHandlersRef.current.add(handler);
        return () => {
            messageHandlersRef.current.delete(handler);
        };
    }, []);

    // Auto-connect on mount
    useEffect(() => {
        if (autoConnect) {
            connect();
        }

        return () => {
            isMountedRef.current = false;
            disconnect();
        };
    }, [autoConnect, connect, disconnect]);

    // Reconnect method
    const reconnect = useCallback(() => {
        disconnect();
        // Small delay to ensure complete disconnect before reconnecting
        setTimeout(() => connect(), 100);
    }, [connect, disconnect]);

    return {
        isConnected,
        connectionError,
        connectionStatus,
        connect,
        disconnect,
        sendMessage,
        addMessageHandler,
        reconnect,
    };
}
