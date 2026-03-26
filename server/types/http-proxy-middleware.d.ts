declare module 'http-proxy-middleware' {
  import { RequestHandler } from 'express';
  
  interface Options {
    target?: string;
    changeOrigin?: boolean;
    pathRewrite?: { [key: string]: string } | ((path: string) => string);
    onProxyReq?: (proxyReq: Record<string, unknown>, req: Record<string, unknown>, res: Record<string, unknown>) => void;
    onError?: (err: Error, req: Record<string, unknown>, res: Record<string, unknown>) => void;
  }

  export function createProxyMiddleware(options: Options): RequestHandler;
  
  // For older versions that use the factory pattern
  export default function createProxyMiddleware(
    options: Options
  ): RequestHandler;
}

declare module 'http-proxy-middleware/dist/types' {
  export * from 'http-proxy-middleware';
}
