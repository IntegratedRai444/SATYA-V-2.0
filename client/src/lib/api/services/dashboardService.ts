import { BaseService } from './baseService';

export interface DashboardStats {
  totalAnalyses: number;
  authenticMedia: number;
  manipulatedMedia: number;
  uncertainScans: number;
  recentActivity: Array<{
    id: string;
    type: string;
    date: string;
    status: string;
  }>;
}

export interface ApiDashboardStats {
  totalAnalyses: number;
  authenticMedia: number;
  manipulatedMedia: number;
  uncertainScans: number;
  recentActivity: Array<{
    id: string;
    type: string;
    date: string;
    status: string;
  }>;
}

class DashboardService extends BaseService {
  constructor() {
    super(''); // Use empty base path since Vite proxy handles /api routing
  }

  async getDashboardStats(): Promise<ApiDashboardStats> {
    const response = await this.get<{ success: boolean; data: ApiDashboardStats }>('/dashboard/stats');
    return response.data;
  }

  async getUserAnalytics(): Promise<unknown> {
    const response = await this.get<{ success: boolean; analytics: unknown }>('/dashboard/analytics');
    return response.analytics;
  }

  async getAnalysisHistory(params?: { limit?: number }): Promise<unknown> {
    const response = await this.get<{ success: boolean; data: unknown }>('/history', params);
    return response.data;
  }
}

export default new DashboardService();
