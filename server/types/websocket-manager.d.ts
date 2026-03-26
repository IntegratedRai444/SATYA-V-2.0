import { Server as HttpServer } from 'http';

declare module '../services/websocket-manager' {
  export interface WebSocketManager {
    init: (server: HttpServer) => void;
    broadcast: (event: string, data: Record<string, unknown>) => void;
    // Add other methods as needed
  }

  export const webSocketManager: WebSocketManager;
}
