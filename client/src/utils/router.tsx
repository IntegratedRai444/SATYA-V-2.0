import { createBrowserRouter, Navigate } from 'react-router-dom';
import { Suspense, lazy } from 'react';
import LoadingState from '@/components/ui/LoadingState';
import ErrorBoundary from '@/components/ui/ErrorBoundary';
import React from 'react';
import AppLayout from '@/components/layout/AppLayout';
import { ProtectedRoute } from '@/components/auth/ProtectedRoute';

// Lazy load page components with custom loading
const lazyWithRetry = (componentImport: () => Promise<{ default: React.ComponentType }>) =>
  lazy(async () => {
    try {
      const component = await componentImport();
      // Clear any previous force refresh flag on success
      try {
        window.localStorage.setItem('page-has-been-force-refreshed', 'false');
      } catch (e) {
        // Ignore localStorage errors
      }
      return component;
    } catch (error) {
      // Check if we should force refresh - defer localStorage access
      let pageHasAlreadyBeenForceRefreshed = false;
      try {
        pageHasAlreadyBeenForceRefreshed = JSON.parse(
          window.localStorage.getItem('page-has-been-force-refreshed') || 'false'
        );
      } catch (e) {
        // Ignore localStorage errors, assume not refreshed
      }

      if (!pageHasAlreadyBeenForceRefreshed) {
        // Assuming that user is not on the latest version of application.
        // Let's refresh page immediately.
        window.location.reload();
        return new Promise<{ default: React.ComponentType }>(() => {});
      }

      // The page has already been reloaded
      // User will be redirected to the error page
      throw error;
    }
  });

// Lazy load page components with retry
const Home = lazyWithRetry(() => import('@/pages/Home'));
const Dashboard = lazyWithRetry(() => import('@/pages/Dashboard'));
const Login = lazyWithRetry(() => import('@/pages/Login'));
const Register = lazyWithRetry(() => import('@/pages/auth/Register'));
const VerifyEmail = lazyWithRetry(() => import('@/pages/auth/VerifyEmail'));
const Analytics = lazyWithRetry(() => import('@/pages/Analytics'));
// DISABLED: Multimodal Analysis
// const MultimodalAnalysis = lazyWithRetry(() => import('../pages/MultimodalAnalysis'));
const TextAnalysis = lazyWithRetry(() => import('@/pages/TextAnalysis'));
const History = lazyWithRetry(() => import('@/pages/History'));
const Settings = lazyWithRetry(() => import('@/pages/Settings'));
const Help = lazyWithRetry(() => import('@/pages/Help'));

const ImageAnalysis = lazyWithRetry(() => import('@/pages/ImageAnalysis'));
const VideoAnalysis = lazyWithRetry(() => import('@/pages/VideoAnalysis'));
const AudioAnalysis = lazyWithRetry(() => import('@/pages/AudioAnalysis'));
const DetectionGuide = lazyWithRetry(() => import('@/pages/DetectionGuide'));
const WiringVerification = lazyWithRetry(() => import('@/pages/dev/WiringVerification'));
const NotFound = lazyWithRetry(() => import('@/pages/NotFound'));

// Layout components
// Shared components (these will be used within their respective pages)
// These are imported directly in the components that use them

// UI Components


// Create and export the router
export const router = createBrowserRouter([
  // Public routes
  // Auth routes
  {
    path: '/register',
    element: (
      <Suspense fallback={<LoadingState variant="page" message="Loading registration..." />}>
        <Register />
      </Suspense>
    ),
  },
  {
    path: '/verify-email',
    element: (
      <Suspense fallback={<LoadingState variant="page" message="Loading verification..." />}>
        <VerifyEmail />
      </Suspense>
    ),
  },
  {
    path: '/login',
    element: (
      <Suspense fallback={<LoadingState variant="page" message="Loading login..." />}>
        <Login />
      </Suspense>
    ),
  },
  {
    path: '/forgot-password',
    element: (
      <ErrorBoundary level="page">
        <Suspense fallback={<LoadingState variant="page" message="Loading password reset..." />}>
          <div>Forgot Password Page</div>
        </Suspense>
      </ErrorBoundary>
    ),
  },
  {
    path: '/reset-password/:token',
    element: (
      <ErrorBoundary level="page">
        <Suspense fallback={<LoadingState variant="page" message="Loading password reset..." />}>
          <div>Reset Password Page</div>
        </Suspense>
      </ErrorBoundary>
    ),
  },
  {
    path: '/about',
    element: (
      <ErrorBoundary level="page">
        <Suspense fallback={<LoadingState message="Loading..." isLoading={true} />}>
          <div>About Page</div>
        </Suspense>
      </ErrorBoundary>
    ),
  },

  // Protected routes with MainLayout
  {
    path: '/',
    element: (
      <ProtectedRoute>
        <AppLayout />
      </ProtectedRoute>
    ),
    children: [
      // Redirect root to dashboard
      {
        index: true,
        element: <Navigate to="/dashboard" replace />
      },
      // Dashboard route - Single instance with error boundary
      {
        path: 'dashboard',
        element: (
          <ErrorBoundary level="page">
            <Suspense fallback={<LoadingState message="Loading dashboard..." />}>
              <Dashboard />
            </Suspense>
          </ErrorBoundary>
        ),
      },
      {
        path: 'home',
        element: (
          <ErrorBoundary level="page">
            <Suspense fallback={<LoadingState message="Loading home..." />}>
              <Home />
            </Suspense>
          </ErrorBoundary>
        ),
      },
      {
        path: 'analytics',
        element: (
          <ErrorBoundary level="page">
            <Suspense fallback={<LoadingState message="Loading analytics..." />}>
              <Analytics />
            </Suspense>
          </ErrorBoundary>
        ),
      },
      {
        path: 'text-analysis',
        element: (
          <ErrorBoundary level="page">
            <Suspense fallback={<LoadingState message="Loading Text Analysis..." />}>
              <TextAnalysis />
            </Suspense>
          </ErrorBoundary>
        ),
      },
      {
        path: 'scan',
        element: <Navigate to="/text-analysis" replace />,
      },
      {
        path: 'scan/:id',
        element: <Navigate to="/text-analysis" replace />,
      },
      {
        path: 'history',
        element: (
          <ErrorBoundary level="page">
            <Suspense fallback={<LoadingState message="Loading history..." />}>
              <History />
            </Suspense>
          </ErrorBoundary>
        ),
      },
      {
        path: 'settings',
        element: (
          <ErrorBoundary level="page">
            <Suspense fallback={<LoadingState message="Loading settings..." />}>
              <Settings />
            </Suspense>
          </ErrorBoundary>
        ),
      },
      {
        path: 'help',
        element: (
          <ErrorBoundary level="page">
            <Suspense fallback={<LoadingState message="Loading help..." />}>
              <Help />
            </Suspense>
          </ErrorBoundary>
        ),
      },
      {
        path: 'scan-history',
        element: (
          <ErrorBoundary level="page">
            <Suspense fallback={<LoadingState message="Loading scan history..." />}>
              <History />
            </Suspense>
          </ErrorBoundary>
        ),
      },
      {
        path: 'system-status',
        element: <Navigate to="/dashboard" replace />,
      },
      // {
      //   path: 'batch-analysis',
      //   element: (
      //     <ErrorBoundary level="page">
      //       <Suspense fallback={<LoadingState message="Loading batch analysis..." />}>
      //         <BatchAnalysis />
      //       </Suspense>
      //     </ErrorBoundary>
      //   ),
      // }, // DISABLED
      {
        path: 'image-analysis',
        element: (
          <ErrorBoundary level="page">
            <Suspense fallback={<LoadingState message="Loading image analysis..." />}>
              <ImageAnalysis />
            </Suspense>
          </ErrorBoundary>
        ),
      },
      {
        path: 'video-analysis',
        element: (
          <ErrorBoundary level="page">
            <Suspense fallback={<LoadingState message="Loading video analysis..." />}>
              <VideoAnalysis />
            </Suspense>
          </ErrorBoundary>
        ),
      },
      {
        path: 'audio-analysis',
        element: (
          <ErrorBoundary level="page">
            <Suspense fallback={<LoadingState message="Loading audio analysis..." />}>
              <AudioAnalysis />
            </Suspense>
          </ErrorBoundary>
        ),
      },
      {
        path: 'multimodal-analysis',
        element: <Navigate to="/text-analysis" replace />,
      },
      {
        path: 'detection-guide',
        element: (
          <ErrorBoundary level="page">
            <Suspense fallback={<LoadingState message="Loading detection guide..." />}>
              <DetectionGuide />
            </Suspense>
          </ErrorBoundary>
        ),
      },
    ],
  },

  // Dev Verification Route
  {
    path: '/dev-wiring',
    element: (
      <ErrorBoundary level="page">
        <Suspense fallback={<LoadingState variant="page" message="Loading verification..." />}>
          <WiringVerification />
        </Suspense>
      </ErrorBoundary>
    ),
  },

  // 404 route - must be last
  {
    path: '/404',
    element: (
      <ErrorBoundary>
        <Suspense fallback={<LoadingState variant="page" message="Loading..." />}>
          <NotFound />
        </Suspense>
      </ErrorBoundary>
    ),
  },
  // Redirect all unknown paths to 404
  {
    path: '*',
    element: <Navigate to="/404" replace />,
  },
]);

// Router is already exported above
