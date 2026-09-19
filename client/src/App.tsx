import { RouterProvider } from 'react-router-dom';
import { HelmetProvider } from 'react-helmet-async';
import { Toaster } from '@/components/ui/toaster';
import { AppProvider } from '@/contexts/AppContext';
import { AuthProvider } from '@/contexts/AuthContext';
import { RealtimeProvider } from '@/contexts/RealtimeContext';
import { ErrorBoundary } from '@/components/ui/ErrorBoundary';
import { useEffect } from 'react';
import { router } from './utils/router';
import { TooltipProvider } from '@/components/ui/tooltip';
import React from 'react';

// Simple Theme Provider to replace next-themes
const SimpleThemeProvider = ({ children }: { children: React.ReactNode }) => {
  useEffect(() => {
    // Force dark theme
    document.documentElement.classList.add('dark');
    document.documentElement.setAttribute('data-theme', 'dark');
  }, []);
  
  return <>{children}</>;
};

// Telemetry & Route Analytics dispatcher
interface TelemetryEvent {
  eventType: 'page_view' | 'session_start' | 'performance_metric';
  path: string;
  timestamp: string;
  sessionId: string;
  referrer?: string;
  durationMs?: number;
}

const getOrCreateSessionId = (): string => {
  let sid = sessionStorage.getItem('satya_session_id');
  if (!sid) {
    sid = 'sess_' + Math.random().toString(36).substring(2, 11) + '_' + Date.now();
    sessionStorage.setItem('satya_session_id', sid);
  }
  return sid;
};

const dispatchTelemetry = (event: TelemetryEvent) => {
  const sessionId = getOrCreateSessionId();
  const payload = { ...event, sessionId };
  
  // Custom event broadcast for app telemetry subscribers
  window.dispatchEvent(new CustomEvent('satya_telemetry', { detail: payload }));
  
  if (import.meta.env.DEV) {
    console.debug(`[Telemetry: ${event.eventType}]`, payload);
  }
};

const AnalyticsWrapper = ({ children }: { children: React.ReactNode }) => {
  const location = window.location;

  useEffect(() => {
    const startTime = performance.now();
    dispatchTelemetry({
      eventType: 'page_view',
      path: location.pathname,
      timestamp: new Date().toISOString(),
      sessionId: getOrCreateSessionId(),
      referrer: document.referrer || undefined
    });

    return () => {
      const durationMs = Math.round(performance.now() - startTime);
      dispatchTelemetry({
        eventType: 'performance_metric',
        path: location.pathname,
        timestamp: new Date().toISOString(),
        sessionId: getOrCreateSessionId(),
        durationMs
      });
    };
  }, [location.pathname]);

  return <>{children}</>;
};

function App() {
  return (
    <ErrorBoundary>
      <HelmetProvider>
        <SimpleThemeProvider>
          <TooltipProvider>
            <AppProvider>
              <AuthProvider>
                <RealtimeProvider>
                  <AnalyticsWrapper>
                    <RouterProvider router={router} />
                    <Toaster />
                  </AnalyticsWrapper>
                </RealtimeProvider>
              </AuthProvider>
            </AppProvider>
          </TooltipProvider>
        </SimpleThemeProvider>
      </HelmetProvider>
    </ErrorBoundary>
  );
}

export default App;
