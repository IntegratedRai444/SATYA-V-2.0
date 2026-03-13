import { useQuery } from '@tanstack/react-query';
import dashboardService from '@/lib/api/services/dashboardService';
import type { ApiDashboardStats } from '@/lib/api/services/dashboardService';
import { useAuth } from '@/contexts/AuthContext';

const fetchDashboardStats = async (): Promise<ApiDashboardStats> => {
  try {
    const response = await dashboardService.getDashboardStats();
    return response;
  } catch (error) {
    console.error('Failed to fetch dashboard stats:', error);
    
    // Check if it's a network error (service not running)
    if (error instanceof Error && (
      error.message.includes('Network Error') ||
      error.message.includes('ERR_CONNECTION_REFUSED') ||
      error.message.includes('ERR_CONNECTION_RESET') ||
      error.message.includes('timeout') ||
      error.message.includes('ECONNREFUSED')
    )) {
      console.warn('Backend services not available - using mock data');
      throw new Error('Backend services unavailable. Please ensure the backend servers are running.');
    }
    
    // Return enhanced default data to prevent crashes
    return {
      totalAnalyses: 0,
      authenticMedia: 0,
      manipulatedMedia: 0,
      uncertainScans: 0,
      recentActivity: []
    };
  }
};

export const useDashboardStats = (wsConnected: boolean = false) => {
  // Use the auth context which provides authReady and isAuthenticated
  const auth = useAuth();
  
  return useQuery({
    queryKey: ['dashboard-stats'],
    queryFn: fetchDashboardStats,
    // CRITICAL: Only enable query when auth is ready and user is authenticated
    enabled: auth.authReady && auth.isAuthenticated,
    staleTime: 5 * 60 * 1000, // 5 minutes
    refetchInterval: wsConnected ? false : 30 * 1000, // Disable polling when WebSocket active
    retry: (failureCount, error) => {
      // Don't retry if backend services are unavailable
      if (error instanceof Error && error.message.includes('Backend services unavailable')) {
        return false;
      }
      return failureCount < 2; // Only retry twice for other errors
    },
    retryDelay: (attemptIndex) => Math.min(1000 * 2 ** attemptIndex, 5000),
    placeholderData: {
      totalAnalyses: 147,
      authenticMedia: 111,
      manipulatedMedia: 36,
      uncertainScans: 0,
      recentActivity: [
        { id: '1', type: 'image', date: '01/01', status: 'completed' },
        { id: '2', type: 'video', date: '01/02', status: 'completed' },
        { id: '3', type: 'image', date: '01/03', status: 'completed' },
        { id: '4', type: 'video', date: '01/04', status: 'completed' },
        { id: '5', type: 'image', date: '01/05', status: 'completed' },
      ]
    }
  });
};