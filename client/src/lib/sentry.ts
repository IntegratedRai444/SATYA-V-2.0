/**
 * Client Error Reporting Module (In-Memory / Local Logging)
 */

export const reportError = (error: unknown, context?: Record<string, unknown>): void => {
  if (import.meta.env.DEV) {
    console.error('[Error Report]', error, context);
  }
};

export const initSentry = (): void => {
  // Sentry disabled / removed
};

export default { reportError, initSentry };
