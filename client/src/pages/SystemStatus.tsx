import { Activity, Cpu, Server, Layers } from 'lucide-react';
import { Card } from '@/components/ui/card';

interface SystemHealth {
  aiEngine: 'Online' | 'Offline';
  inferenceMode: 'CPU' | 'GPU';
  environment: 'Development' | 'Production';
  models: {
    image: { status: 'Available' | 'Standby' | 'Idle'; primary: string; notes: string };
    video: { status: 'Available' | 'Standby' | 'Idle'; primary: string; notes: string };
    audio: { status: 'Available' | 'Standby' | 'Idle'; primary: string; notes: string };
    text: { status: 'Available' | 'Standby' | 'Idle'; primary: string; notes: string };
  };
  runtime: {
    apiGateway: 'Ready' | 'Not Started';
    pythonService: 'Configured' | 'Connected';
    database: 'Configured' | 'Connected';
    lastAnalysis: string | null;
  };
}

export default function SystemStatus() {
  const systemHealth: SystemHealth = {
    aiEngine: 'Online',
    inferenceMode: 'CPU',
    environment: 'Development',
    models: {
      image: { status: 'Available', primary: 'EfficientNet-B0', notes: 'Loaded and ready' },
      video: { status: 'Standby', primary: '3D CNN + Temporal Attention', notes: 'Lazy loaded' },
      audio: { status: 'Standby', primary: 'Wav2Vec2 + XLSR', notes: 'Lazy loaded' },
      text: { status: 'Available', primary: 'RoBERTa', notes: 'Loaded and ready' },
    },
    runtime: {
      apiGateway: 'Ready',
      pythonService: 'Configured',
      database: 'Configured',
      lastAnalysis: null,
    },
  };

  return (
    <div className="p-6 space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold text-white">System Status</h1>
          <p className="text-gray-400 mt-1">Real-time system health and model status</p>
        </div>
        <div className="flex items-center space-x-2">
          <span className={`w-2 h-2 rounded-full ${systemHealth.aiEngine === 'Online' ? 'bg-green-400' : 'bg-red-400'}`} />
          <span className="text-sm text-gray-300">{systemHealth.aiEngine}</span>
        </div>
      </div>

      <div className="grid md:grid-cols-3 gap-4">
        <Card className="bg-slate-800/50 border-slate-700 p-4">
          <div className="flex items-center space-x-3">
            <Activity className="w-8 h-8 text-blue-400" />
            <div>
              <p className="text-sm text-gray-400">AI Engine</p>
              <p className="text-lg font-semibold text-white">{systemHealth.aiEngine}</p>
            </div>
          </div>
        </Card>

        <Card className="bg-slate-800/50 border-slate-700 p-4">
          <div className="flex items-center space-x-3">
            <Cpu className="w-8 h-8 text-blue-400" />
            <div>
              <p className="text-sm text-gray-400">Inference Mode</p>
              <p className="text-lg font-semibold text-white">{systemHealth.inferenceMode}</p>
            </div>
          </div>
        </Card>

        <Card className="bg-slate-800/50 border-slate-700 p-4">
          <div className="flex items-center space-x-3">
            <Server className="w-8 h-8 text-blue-400" />
            <div>
              <p className="text-sm text-gray-400">Environment</p>
              <p className="text-lg font-semibold text-white">{systemHealth.environment}</p>
            </div>
          </div>
        </Card>
      </div>

      <Card className="bg-slate-800/50 border-slate-700 p-6">
        <div className="flex items-center space-x-3 mb-6">
          <Layers className="w-6 h-6 text-blue-400" />
          <h2 className="text-xl font-semibold text-white">Model Status</h2>
        </div>

        <div className="space-y-4">
          {Object.entries(systemHealth.models).map(([key, model]) => (
            <div key={key} className="flex items-center justify-between p-4 bg-slate-700/30 rounded-lg">
              <div>
                <p className="font-medium text-white capitalize">{key} Detection</p>
                <p className="text-sm text-gray-400">{model.primary}</p>
              </div>
              <div className="text-right">
                <span className={`inline-block px-2 py-1 rounded text-xs font-medium ${
                  model.status === 'Available' ? 'bg-green-900/30 text-green-300' :
                  model.status === 'Standby' ? 'bg-yellow-900/30 text-yellow-300' :
                  'bg-gray-700 text-gray-300'
                }`}>
                  {model.status}
                </span>
                <p className="text-xs text-gray-500 mt-1">{model.notes}</p>
              </div>
            </div>
          ))}
        </div>
      </Card>

      <Card className="bg-slate-800/50 border-slate-700 p-6">
        <h2 className="text-xl font-semibold text-white mb-4">Runtime</h2>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div>
            <p className="text-sm text-gray-400">API Gateway</p>
            <p className="text-white font-medium">{systemHealth.runtime.apiGateway}</p>
          </div>
          <div>
            <p className="text-sm text-gray-400">Python Service</p>
            <p className="text-white font-medium">{systemHealth.runtime.pythonService}</p>
          </div>
          <div>
            <p className="text-sm text-gray-400">Database</p>
            <p className="text-white font-medium">{systemHealth.runtime.database}</p>
          </div>
          <div>
            <p className="text-sm text-gray-400">Last Analysis</p>
            <p className="text-white font-medium">{systemHealth.runtime.lastAnalysis || 'Never'}</p>
          </div>
        </div>
      </Card>
    </div>
  );
}
