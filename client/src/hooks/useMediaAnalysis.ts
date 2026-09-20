import { useState, useCallback } from 'react';
import analysisService from '@/lib/api/services/analysisService';
import logger from '../lib/logger';
import type { AnalysisResult } from '@/lib/api/services/analysisService';

type MediaType = 'image' | 'video' | 'audio';

export function useMediaAnalysis(type: MediaType) {
    const [isAnalyzing, setIsAnalyzing] = useState(false);
    const [analysisResult, setAnalysisResult] = useState<AnalysisResult | null>(null);
    const [error, setError] = useState<string>('');

    const analyze = useCallback(async (file: File) => {
        if (!file) return;

        setIsAnalyzing(true);
        setError('');

        try {
            logger.info(`Starting ${type} analysis`, {
                filename: file.name,
                size: file.size,
                authenticated: true // Assuming user is authenticated if they can access this hook
            });

            let response: any;
            switch (type) {
                case 'image':
                    response = await analysisService.analyzeImage(file);
                    break;
                case 'video':
                    response = await analysisService.analyzeVideo(file);
                    break;
                case 'audio':
                    response = await analysisService.analyzeAudio(file);
                    break;
                default:
                    throw new Error(`Unsupported media type: ${type}`);
            }

            // Check if analysis completed directly (sync/dev mode)
            const directResult = response?.data?.result || response?.result;
            const extractedJobId = response?.data?.jobId || response?.jobId || (typeof response === 'string' ? response : null);

            logger.info('Analysis response received', { success: true, hasDirectResult: !!directResult, jobId: extractedJobId });

            if (directResult) {
                // Map the direct result to the expected AnalysisResult structure
                const details = directResult?.details || directResult?.data?.details || {};
                const metrics = directResult?.metrics || directResult?.data?.metrics || {};
                const isFake = details.isDeepfake ?? details.is_manipulated ?? details.is_deepfake ?? (
                    String(directResult.prediction || directResult.authenticity || '').toLowerCase().includes('fake') ||
                    String(directResult.prediction || directResult.authenticity || '').toLowerCase().includes('manipulated')
                );
                const confidence = metrics.confidence ?? directResult.confidence ?? 0.5;

                const mappedResult: AnalysisResult = {
                    id: extractedJobId || `DIRECT_${Date.now()}`,
                    type,
                    status: 'completed',
                    result: {
                        isAuthentic: !isFake,
                        confidence: confidence,
                        details: details,
                        metrics: {
                            processingTime: metrics.processingTime || details.processing_time_seconds || 0,
                            modelVersion: metrics.modelVersion || '2.0.0-REAL-ML'
                        }
                    },
                    createdAt: new Date().toISOString(),
                    updatedAt: new Date().toISOString()
                };

                setAnalysisResult(mappedResult);
                return;
            }

            if (!extractedJobId) {
                throw new Error('Analysis request succeeded but no result or job ID was returned');
            }

            // Poll for results if asynchronous
            const pollForResults = async (): Promise<AnalysisResult> => {
                const maxAttempts = 60; // 5 minutes with 5-second intervals
                let attempts = 0;
                
                while (attempts < maxAttempts) {
                    const result = await analysisService.getAnalysisResult(extractedJobId);
                    
                    if (result.status === 'completed') {
                        return result;
                    } else if (result.status === 'failed') {
                        throw new Error(result.error || 'Analysis failed');
                    }
                    
                    // Wait before next poll
                    await new Promise(resolve => setTimeout(resolve, 3000));
                    attempts++;
                }
                
                throw new Error('Analysis timeout');
            };

            const result = await pollForResults();
            setAnalysisResult(result);
        } catch (error: unknown) {
            const errorMessage = error instanceof Error ? error.message : 'Unknown error';
            const response = error instanceof Error && 'response' in error ? (error as Error & { response?: { data?: unknown; status?: number } }).response : undefined;
            logger.error('Analysis failed', error instanceof Error ? error : new Error(String(error)), {
                message: errorMessage,
                response: response?.data,
                status: response?.status
            });

            // Show detailed error message
            if (response?.status === 401) {
                setError('Authentication required. Please log in first.');
            } else if (response?.status === 429) {
                setError('Rate limit exceeded. Please try again in a minute.');
            } else if (errorMessage.includes('Network Error') || (error as { code?: string }).code === 'ECONNREFUSED') {
                setError('Cannot connect to server. Start all services with: npm run start:all');
            } else if (errorMessage.includes('Python') || errorMessage.includes('fallback')) {
                setError('Python AI server is not running. Start it with: python server/python/app.py');
            } else {
                setError(errorMessage || 'Analysis failed. Please try again.');
            }
        } finally {
            setIsAnalyzing(false);
        }
    }, [type]);

    const resetAnalysis = useCallback(() => {
        setAnalysisResult(null);
        setError('');
    }, []);

    return {
        isAnalyzing,
        analysisResult,
        error,
        analyze,
        resetAnalysis,
        setError,
    };
}
