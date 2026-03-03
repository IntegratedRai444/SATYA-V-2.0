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
 * Base WebSocket hook with core connection logic
 * Provides reconnection, subscription management, and message handling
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
    const reconnectTimeoutRef = useRef<number | null>(null);
    const messageHandlersRef = useRef<Set<(message: WebSocketMessage) => void>>(new Set());
    const isMountedRef = useRef(true);
    const connectionAttemptedRef = useRef(false); // Prevent double connections in Strict Mode

    // Get WebSocket URL with authentication
    const getWebSocketUrl = useCallback(async () => {
        if (url) return url;

        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const configured = import.meta.env.VITE_WS_URL;
        
        // Get authentication token
        const token = await getAccessToken();
        if (!token) {
            throw new Error('No authentication token available');
        }

        if (configured) {
            const hasProtocol = /^wss?:\/\//i.test(configured);
            const baseUrl = hasProtocol ? configured : `${protocol}//${configured}`;
            const wsUrl = new URL(baseUrl);
            const path = wsUrl.pathname && wsUrl.pathname !== '/' ? wsUrl.pathname : '/api/v2/dashboard/ws';
            wsUrl.pathname = path;
            wsUrl.searchParams.set('token', token);
            return wsUrl.toString();
        }

        return `${protocol}//localhost:5001/api/v2/dashboard/ws?token=${encodeURIComponent(token)}`;
    }, [url]);

    // Handle incoming messages
    const handleMessage = useCallback((event: MessageEvent) => {
        try {
            // Defer JSON parsing to prevent main thread blocking
            const data = event.data;
            let parsedMessage: WebSocketMessage;
            
            if (typeof data === 'string') {
                // Use setTimeout to defer parsing
                setTimeout(() => {
                    try {
                        parsedMessage = JSON.parse(data);
                        
                        // Call registered handlers
                        messageHandlersRef.current.forEach(handler => {
                            try {
                                handler(parsedMessage);
                            } catch (error) {
                                logger.error('Error in message handler', error as Error);
                            }
                        });

                        // Call option callback
                        onMessage?.(parsedMessage);
                    } catch (parseError) {
                        logger.error('Failed to parse WebSocket message', parseError instanceof Error ? parseError : new Error(String(parseError)));
                    }
                }, 0);
            } else {
                // Handle non-string data
                parsedMessage = data as WebSocketMessage;
                
                messageHandlersRef.current.forEach(handler => {
                    try {
                        handler(parsedMessage);
                    } catch (error) {
                        logger.error('Error in message handler', error as Error);
                    }
                });

                onMessage?.(parsedMessage);
            }
        } catch (error) {
            logger.error('Failed to handle WebSocket message', error instanceof Error ? error : new Error(String(error)));
        }
    }, [onMessage]);

    // Handle errors
    const handleError = useCallback((error: Error | Event) => {
        const errorObj = error instanceof Error ? error : new Error('WebSocket connection failed');
        logger.error('WebSocket error', errorObj);
        setConnectionError(errorObj.message);
        setConnectionStatus('error');
        onError?.(errorObj);
    }, [onError]);

    // Schedule reconnection with exponential backoff and jitter
    const scheduleReconnect = useCallback(() => {
        if (reconnectTimeoutRef.current || !isMountedRef.current) {
            return;
        }

        // Exponential backoff with jitter to prevent thundering herd
        const baseDelay = Math.min(
            reconnectInterval * Math.pow(2, reconnectCountRef.current),
            30000
        );
        
        // Add jitter (randomness) to prevent synchronized reconnections
        const jitter = Math.random() * 0.5 * baseDelay;
        const delay = Math.floor(baseDelay + jitter);
        
        reconnectCountRef.current += 1;

        logger.info(`Scheduling reconnect attempt ${reconnectCountRef.current} in ${delay}ms (with jitter)`);
        
        // Prevent infinite reconnection attempts
        if (reconnectCountRef.current >= reconnectAttempts) {
            logger.error(`Max reconnection attempts (${reconnectAttempts}) reached. Giving up.`);
            return;
        }

        reconnectTimeoutRef.current = window.setTimeout(() => {
            if (isMountedRef.current) {
                // We'll call connect directly here to avoid circular dependency
                // The actual connect function will be defined below
                (async () => {
                    try {
                        setConnectionStatus('connecting');
                        const wsUrl = await getWebSocketUrl();
                        const ws = new WebSocket(wsUrl);

                        ws.onopen = () => {
                            logger.info('WebSocket connected');
                            setIsConnected(true);
                            setConnectionStatus('connected');
                            reconnectCountRef.current = 0;
                            onConnected?.();
                        };

                        ws.onmessage = (event: MessageEvent) => {
                            try {
                                const data = JSON.parse(event.data);
                                handleMessage({
                                    ...data,
                                    timestamp: data.timestamp || new Date().toISOString()
                                });
                            } catch (error) {
                                logger.error('Failed to parse WebSocket message', error instanceof Error ? error : new Error(String(error)), { 
                                    data: event.data 
                                });
                            }
                        };

                        ws.onclose = (event: CloseEvent) => {
                            logger.info('WebSocket disconnected', { code: event.code, reason: event.reason });
                            setIsConnected(false);
                            setConnectionStatus('disconnected');
                            wsRef.current = null;
                            onDisconnected?.();

                            // Attempt to reconnect if not a normal closure
                            if (event.code !== 1000 && reconnectCountRef.current < reconnectAttempts) {
                                // Inline reconnection logic to avoid circular dependency
                                if (reconnectTimeoutRef.current) {
                                    clearTimeout(reconnectTimeoutRef.current);
                                }

                                if (isMountedRef.current) {
                                    const delay = Math.min(reconnectInterval * Math.pow(2, reconnectCountRef.current), 30000);
                                    reconnectCountRef.current += 1;

                                    logger.info(`Scheduling reconnect attempt ${reconnectCountRef.current} in ${delay}ms`);

                                    reconnectTimeoutRef.current = window.setTimeout(() => {
                                        if (isMountedRef.current) {
                                            // Create new connection directly
                                            (async () => {
                                                try {
                                                    setConnectionStatus('connecting');
                                                    const wsUrl = await getWebSocketUrl();
                                                    const ws = new WebSocket(wsUrl);

                                                    ws.onopen = () => {
                                                        logger.info('WebSocket connected');
                                                        setIsConnected(true);
                                                        setConnectionStatus('connected');
                                                        reconnectCountRef.current = 0;
                                                        onConnected?.();
                                                    };

                                                    ws.onmessage = (event: MessageEvent) => {
                                                        try {
                                                            const data = JSON.parse(event.data);
                                                            handleMessage({
                                                                ...data,
                                                                timestamp: data.timestamp || new Date().toISOString()
                                                            });
                                                        } catch (error) {
                                                            logger.error('Failed to parse WebSocket message', error instanceof Error ? error : new Error(String(error)), { 
                                                                data: event.data 
                                                            });
                                                        }
                                                    };

                                                    ws.onclose = (event: CloseEvent) => {
                                                        logger.info('WebSocket disconnected', { code: event.code, reason: event.reason });
                                                        setIsConnected(false);
                                                        setConnectionStatus('disconnected');
                                                        wsRef.current = null;
                                                        onDisconnected?.();

                                                        // Recursive reconnection
                                                        if (event.code !== 1000 && reconnectCountRef.current < reconnectAttempts) {
                                                            if (reconnectTimeoutRef.current) {
                                                                clearTimeout(reconnectTimeoutRef.current);
                                                            }

                                                            if (isMountedRef.current) {
                                                                const nextDelay = Math.min(reconnectInterval * Math.pow(2, reconnectCountRef.current), 30000);
                                                                reconnectCountRef.current += 1;

                                                                reconnectTimeoutRef.current = window.setTimeout(() => {
                                                                    if (isMountedRef.current) {
                                                                        // This will create another connection
                                                                    }
                                                                }, nextDelay);
                                                            }
                                                        }
                                                    };

                                                    ws.onerror = (event: Event) => {
                                                        handleError(event);
                                                    };

                                                    wsRef.current = ws;
                                                } catch (error) {
                                                    handleError(error as Error);
                                                }
                                            })();
                                        }
                                    }, delay);
                                }
                            }
                        };

                        ws.onerror = (event: Event) => {
                            handleError(event);
                        };

                        wsRef.current = ws;
                    } catch (error) {
                        handleError(error as Error);
                    }
                })();
            }
        }, delay);
    }, [getWebSocketUrl, handleMessage, handleError, reconnectAttempts, onConnected, onDisconnected, reconnectInterval]);

    // Connect to WebSocket
    const connect = useCallback(async () => {
        // Prevent double connections in React Strict Mode
        if (connectionAttemptedRef.current) {
            return;
        }
        
        if (wsRef.current?.readyState === WebSocket.OPEN) {
            return;
        }

        if (!isMountedRef.current) {
            return;
        }

        connectionAttemptedRef.current = true;

        try {
            setConnectionStatus('connecting');
            const wsUrl = await getWebSocketUrl();
            const ws = new WebSocket(wsUrl);

            ws.onopen = () => {
                logger.info('WS Connected');
                setIsConnected(true);
                setConnectionStatus('connected');
                reconnectCountRef.current = 0;
                onConnected?.();
            };

            ws.onmessage = (event: MessageEvent) => {
                try {
                    const data = JSON.parse(event.data);
                    handleMessage({
                        ...data,
                        timestamp: data.timestamp || new Date().toISOString()
                    });
                } catch (error) {
                    logger.error('Failed to parse WebSocket message', error instanceof Error ? error : new Error(String(error)));
                }
            };

            ws.onclose = (event: CloseEvent) => {
                logger.info('WS Disconnected', { code: event.code, reason: event.reason });
                setIsConnected(false);
                setConnectionStatus('disconnected');
                wsRef.current = null;
                onDisconnected?.();

                // Attempt to reconnect if not a normal closure
                if (event.code !== 1000 && reconnectCountRef.current < reconnectAttempts) {
                    scheduleReconnect();
                }
            };

            ws.onerror = (event: Event) => {
                handleError(event);
            };

            wsRef.current = ws;
        } catch (error) {
            handleError(error as Error);
        }
    }, [getWebSocketUrl, handleMessage, handleError, reconnectAttempts, onConnected, onDisconnected, scheduleReconnect]);

    // Disconnect from WebSocket
    const disconnect = useCallback(() => {
        if (reconnectTimeoutRef.current) {
            clearTimeout(reconnectTimeoutRef.current);
            reconnectTimeoutRef.current = null;
        }

        if (wsRef.current) {
            wsRef.current.close(1000, 'Manual disconnect');
            wsRef.current = null;
        }

        setIsConnected(false);
        setConnectionStatus('disconnected');
        connectionAttemptedRef.current = false; // Reset for reconnection
        onDisconnected?.();
    }, [onDisconnected]);

    // Send message
    const sendMessage = useCallback((message: unknown) => {
        if (wsRef.current?.readyState === WebSocket.OPEN) {
            try {
                const messageWithId: Record<string, unknown> = {
                    ...(typeof message === 'object' ? message : {}),
                    timestamp: new Date().toISOString(),
                    id: crypto.randomUUID()
                };
                wsRef.current.send(JSON.stringify(messageWithId));
                logger.debug('WebSocket message sent', { type: typeof message === 'object' && message !== null && 'type' in message ? (message as { type?: string }).type : 'unknown' });
                return true;
            } catch (error) {
                logger.error('Failed to send WebSocket message', error instanceof Error ? error : new Error(String(error)));
                return false;
            }
        } else {
            logger.warn('WebSocket is not connected, cannot send message');
            return false;
        }
    }, []);

    // Subscribe to messages
    const subscribe = useCallback((handler: (message: WebSocketMessage) => void) => {
        messageHandlersRef.current.add(handler);

        return () => {
            messageHandlersRef.current.delete(handler);
        };
    }, []);

    // Auto-connect on mount if enabled
    useEffect(() => {
        if (autoConnect) {
            // Defer connection to prevent blocking first paint
            const scheduleConnection = () => {
                if (typeof requestIdleCallback !== 'undefined') {
                    requestIdleCallback(() => {
                        connect().catch((error: Error) => {
                            logger.error('Auto-connect failed', error);
                        });
                    }, { timeout: 2000 }); // Fallback after 2s
                } else {
                    // Fallback for older browsers
                    setTimeout(() => {
                        connect().catch((error: Error) => {
                            logger.error('Auto-connect failed', error);
                        });
                    }, 100);
                }
            };

            scheduleConnection();

            return () => {
                if (reconnectTimeoutRef.current) {
                    clearTimeout(reconnectTimeoutRef.current);
                }
                isMountedRef.current = false;
                disconnect();
            };
        }

        return () => {
            isMountedRef.current = false;
            disconnect();
        };
    }, [autoConnect, connect, disconnect]);

    // Cleanup on unmount
    useEffect(() => {
        return () => {
            if (reconnectTimeoutRef.current) {
                clearTimeout(reconnectTimeoutRef.current);
            }
        };
    }, []);

    return {
        isConnected,
        connectionError,
        connectionStatus,
        connect: () => connect().catch((error: Error) => {
            logger.error('Connection failed', error);
            setConnectionError('Connection failed');
            setConnectionStatus('error');
        }),
        disconnect,
        sendMessage,
        subscribe,
        reconnect: connect,
    };
}
