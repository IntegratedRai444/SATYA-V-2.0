// Validate environment variables before anything else
import { validateEnvironment } from './lib/config/validate-env';

// Production console guard - silence all console.log in production
if ((import.meta as any).env?.PROD) {
  console.log = () => {};
  console.debug = () => {};
}

// Add global error handlers to prevent crashes
if (typeof window !== 'undefined') {
  window.addEventListener('unhandledrejection', (event) => {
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
      event.preventDefault();
      return;
    }

    if ((import.meta as any).env?.DEV) {
      console.warn('Unhandled promise rejection (suppressed):', event.reason);
    }
  });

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
const envValidation = validateEnvironment();
if (!envValidation.valid) {
  const errorMessage = envValidation.errors.join('\n  - ');
  if ((import.meta as any).env?.DEV) {
    console.error('Environment validation failed:', errorMessage);
  }
}

import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { HelmetProvider } from 'react-helmet-async';
import * as Sentry from '@sentry/react';
import { AppProvider } from '@/contexts/AppContext';
import { AuthProvider } from '@/contexts/AuthContext';
import { NotificationProvider } from '@/contexts/NotificationContext';
import { RealtimeProvider } from '@/contexts/RealtimeContext';
import { BatchProcessingProvider } from '@/contexts/BatchProcessingContext';
import { TooltipProvider } from '@/components/ui/tooltip';
import { RouterProvider } from 'react-router-dom';
import { Toaster } from '@/components/ui/toaster';
import { router } from './utils/router';
import React, { useEffect } from 'react';
import { PerformanceMonitor } from './utils/performanceOptimizer';
import { initSentry } from './lib/sentry';
import './index.css';
import { SimpleThemeProvider } from './components/ThemeProvider';
import { FallbackComponent } from './components/ErrorFallback';

// Initialize Sentry
initSentry();

// Start performance monitoring
PerformanceMonitor.mark('app-init-start');

// Create a client
const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: 1,
      staleTime: 5 * 60 * 1000,
      gcTime: 10 * 60 * 1000,
    },
    mutations: {
      retry: 1,
    },
  },
});

// Analytics wrapper component
const AnalyticsWrapper = ({ children }: { children: React.ReactNode }) => {
  const location = window.location;

  useEffect(() => {
    if (import.meta.env.DEV) {
      console.log('Page view:', location.pathname);
    }
  }, [location.pathname]);

  return <>{children}</>;
};

// Get the root element
const container = document.getElementById('root');

if (!container) {
  throw new Error('Failed to find the root element');
}

const root = createRoot(container);

// Create error boundary
const SentryErrorBoundary = Sentry.ErrorBoundary || (({ children }: { children: React.ReactNode }) => <>{children}</>);

// Render the app with all context providers
// Provider order: outer to inner (general to specific)
root.render(
  <StrictMode>
    <SentryErrorBoundary fallback={FallbackComponent}>
      <HelmetProvider>
        <QueryClientProvider client={queryClient}>
          <SimpleThemeProvider>
            <TooltipProvider>
              <AuthProvider>
                <AppProvider>
                  <NotificationProvider>
                    <RealtimeProvider>
                      <BatchProcessingProvider>
                        <AnalyticsWrapper>
                          <RouterProvider router={router}>
                            <Toaster />
                          </RouterProvider>
                        </AnalyticsWrapper>
                      </BatchProcessingProvider>
                    </RealtimeProvider>
                  </NotificationProvider>
                </AppProvider>
              </AuthProvider>
            </TooltipProvider>
          </SimpleThemeProvider>
        </QueryClientProvider>
      </HelmetProvider>
    </SentryErrorBoundary>
  </StrictMode>
);

// Mark app initialization complete
PerformanceMonitor.mark('app-init-end');

performance.measure('app-initialization', 'app-init-start', 'app-init-end');

if ((import.meta as any).env?.DEV) {
  setTimeout(() => {}, 2000);
}
