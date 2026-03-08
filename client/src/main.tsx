// Validate environment variables before anything else
import { validateEnvironment } from './lib/config/validate-env';

// Production console guard - silence all console.log in production
if ((import.meta as any).env?.PROD) {
  console.log = () => {};
  console.debug = () => {};
}

// Add global error handlers to prevent crashes
if (typeof window !== 'undefined') {
  // Handle unhandled promise rejections
  window.addEventListener('unhandledrejection', (event) => {
    // Suppress common errors that don't affect functionality
    const message = event.reason?.message || event.reason?.toString() || '';
    if (
      message.includes('AbortError') ||
      message.includes('signal is aborted') ||
      message.includes('IndexedDB') ||
      message.includes('GoTrueClient') ||
      message.includes('supabase') ||
      message.includes('polyfill') ||
      message.includes('wrappedSendMessageCallback') ||
      message.includes('web-vitals') ||
      message.includes('interactionCount') ||
      message.includes('getFirstHiddenTime')
    ) {
      event.preventDefault(); // Prevent error from showing in console
      return;
    }
    
    // Log other errors but don't crash
    if ((import.meta as any).env?.DEV) {
      console.warn('Unhandled promise rejection (suppressed):', event.reason);
    }
  });

  // Handle uncaught errors
  window.addEventListener('error', (event) => {
    const message = event.message || '';
    if (
      message.includes('AbortError') ||
      message.includes('signal is aborted') ||
      message.includes('IndexedDB') ||
      message.includes('GoTrueClient') ||
      message.includes('supabase') ||
      message.includes('polyfill') ||
      message.includes('wrappedSendMessageCallback') ||
      message.includes('web-vitals')
    ) {
      event.preventDefault();
      return;
    }
  });
}

// Run environment validation with error handling
try {
  validateEnvironment();
} catch (error) {
  if ((import.meta as any).env?.DEV) {
    console.error('Environment validation failed:', error);
  }
  // Continue anyway for development
}

import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { HelmetProvider } from 'react-helmet-async';
import * as Sentry from '@sentry/react';
import { AppProvider } from '@/contexts/AppContext';
import { NotificationProvider } from '@/contexts/NotificationContext';
import { RealtimeProvider } from '@/contexts/RealtimeContext';
import { BatchProcessingProvider } from '@/contexts/BatchProcessingContext';
import { RouterProvider } from 'react-router-dom';
import { router } from './utils/router';
import React from 'react';
// import { PerformanceMonitor, MemoryMonitor } from './utils/performanceOptimizer';
// import { initSentry } from './lib/sentry'; // Temporarily disabled
import './index.css';
import { SimpleThemeProvider } from './components/ThemeProvider';
import { FallbackComponent } from './components/ErrorFallback';

// Initialize Sentry
// initSentry(); // Temporarily disabled to debug browser freezing

// Start performance monitoring
// PerformanceMonitor.mark('app-init-start');

// Create a client
const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: 1,
      staleTime: 5 * 60 * 1000, // 5 minutes
      gcTime: 10 * 60 * 1000, // 10 minutes (renamed from cacheTime)
    },
    mutations: {
      retry: 1,
    },
  },
});

// Get the root element
const container = document.getElementById('root');

if (!container) {
  throw new Error('Failed to find the root element');
}

const root = createRoot(container);

// Create a fallback component for errors - moved to ErrorFallback.tsx

// Create error boundary
const SentryErrorBoundary = Sentry.ErrorBoundary || (({ children }: { children: React.ReactNode }) => <>{children}</>);

// Render the app with all context providers
// Provider order: outer to inner (general to specific)
// 1. HelmetProvider - Document head management
// 2. QueryClientProvider - React Query for data fetching
// 3. ThemeProvider - Theme management (FIXED: use dark theme)
// 4. AuthProvider - Authentication state
// 5. AppProvider - Global app state (notifications, preferences)
// 6. RealtimeProvider - Real-time updates and WebSocket management
// 7. BatchProcessingProvider - Batch processing state
// 8. Router - Application routing
root.render(
  <StrictMode>
    <SentryErrorBoundary fallback={FallbackComponent}>
      <HelmetProvider>
        <QueryClientProvider client={queryClient}>
          <SimpleThemeProvider>
            <NotificationProvider>
              <AppProvider>
                {/* 6. RealtimeProvider - Real-time updates and WebSocket management */}
                <RealtimeProvider>
                  <BatchProcessingProvider>
                    <RouterProvider router={router}>
                    </RouterProvider>
                  </BatchProcessingProvider>
                </RealtimeProvider>
              </AppProvider>
            </NotificationProvider>
          </SimpleThemeProvider>
        </QueryClientProvider>
      </HelmetProvider>
    </SentryErrorBoundary>
  </StrictMode>
);

// End performance monitoring
// PerformanceMonitor.mark('app-init-end');
// PerformanceMonitor.measure('app-initialization', 'app-init-start', 'app-init-end');

// Log memory usage in development
if ((import.meta as any).env?.DEV) {
  setTimeout(() => {
    // MemoryMonitor.logMemoryUsage('Initial Load');
    // logger.debug('Performance Metrics', PerformanceMonitor.getMetrics());
  }, 2000);
}
