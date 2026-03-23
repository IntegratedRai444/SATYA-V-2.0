import { useState } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Upload, History, AlertTriangle, Lock } from 'lucide-react';

const BatchAnalysis = () => {
  // Feature completely disabled - show proper message
  const [isFeatureEnabled] = useState(false);

  return (
    <div className="container mx-auto px-4 py-8">
      <div className="mb-8">
        <h1 className="text-3xl font-bold mb-2">Batch Analysis</h1>
        <p className="text-muted-foreground">
          Process multiple files simultaneously for efficient deepfake detection
        </p>
      </div>

      {!isFeatureEnabled && (
        <Card className="mb-6 border-gray-200 bg-gray-50">
          <CardContent className="pt-6">
            <div className="flex items-center space-x-3">
              <Lock className="h-5 w-5 text-gray-600" />
              <div>
                <h3 className="font-semibold text-gray-800">Coming Soon</h3>
                <p className="text-sm text-gray-600 mt-1">
                  Batch analysis is currently under development. This feature will be available in a future release.
                </p>
              </div>
            </div>
          </CardContent>
        </Card>
      )}

      <Tabs defaultValue="upload" className="space-y-6">
        <TabsList className="grid w-full grid-cols-2">
          <TabsTrigger value="upload" disabled={!isFeatureEnabled}>
            <Upload className="h-4 w-4 mr-2" />
            Upload Files
          </TabsTrigger>
          <TabsTrigger value="history" disabled={!isFeatureEnabled}>
            <History className="h-4 w-4 mr-2" />
            History
          </TabsTrigger>
        </TabsList>

        <TabsContent value="upload">
          <Card>
            <CardHeader>
              <CardTitle>Upload Multiple Files</CardTitle>
              <CardDescription>
                Select multiple files to analyze them in a batch process
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="text-center py-12 text-gray-500">
                <AlertTriangle className="h-12 w-12 mx-auto mb-4 text-gray-400" />
                <h3 className="text-lg font-semibold mb-2">Feature Not Available</h3>
                <p>Batch analysis is currently disabled. Please use individual file analysis for now.</p>
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="history">
          <Card>
            <CardHeader>
              <CardTitle>Analysis History</CardTitle>
              <CardDescription>
                View your previous batch analysis results
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="text-center py-12 text-gray-500">
                <AlertTriangle className="h-12 w-12 mx-auto mb-4 text-gray-400" />
                <h3 className="text-lg font-semibold mb-2">No History Available</h3>
                <p>Batch analysis history will be available when the feature is enabled.</p>
              </div>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </div>
  );
};

export default BatchAnalysis;
