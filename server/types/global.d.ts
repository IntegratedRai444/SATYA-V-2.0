// Global type declarations for untyped third-party modules
declare module 'check-disk-space' {
  function checkSync(path: string): number;
  function check(path: string, callback?: (err: Error | null, used?: number, available?: number) => void): void;
  export default check;
}

declare module 'xss-clean' {
  import { RequestHandler } from 'express';
  const xssClean: () => RequestHandler;
  export default xssClean;
}

