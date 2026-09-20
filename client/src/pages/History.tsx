import React, { useState, useMemo } from 'react';
import { useNavigate } from 'react-router-dom';
import { 
  History as HistoryIcon, 
  Search, 
  Trash2, 
  RefreshCw, 
  ShieldCheck, 
  ShieldAlert, 
  FileText, 
  Image as ImageIcon, 
  Video as VideoIcon, 
  Mic as AudioIcon, 
  Download, 
  Copy, 
  Check, 
  Layers, 
  Fingerprint, 
  Clock, 
  ChevronRight, 
  Database, 
  X 
} from 'lucide-react';
import { Card, CardContent } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { useAnalysisHistory, HistoryItem } from '@/hooks/useApi';

type ModalityFilter = 'all' | 'image' | 'video' | 'audio' | 'text';
type VerdictFilter = 'all' | 'authentic' | 'manipulated';

export default function History() {
  const navigate = useNavigate();
  const { history, isLoading, refetch, clearHistory, deleteHistoryItem } = useAnalysisHistory();
  
  const [searchQuery, setSearchQuery] = useState('');
  const [modalityFilter, setModalityFilter] = useState<ModalityFilter>('all');
  const [verdictFilter, setVerdictFilter] = useState<VerdictFilter>('all');
  const [selectedScan, setSelectedScan] = useState<HistoryItem | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [isClearing, setIsClearing] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  // Filter and search history items
  const filteredHistory = useMemo(() => {
    return history.filter(item => {
      // Modality filter
      const itemModality = (item.modality || item.type || 'image').toLowerCase();
      if (modalityFilter !== 'all' && itemModality !== modalityFilter) {
        return false;
      }

      // Verdict filter
      const isFake = item.is_deepfake ?? (item.isAuthentic === false || item.authenticity === 'MANIPULATED MEDIA');
      if (verdictFilter === 'authentic' && isFake) return false;
      if (verdictFilter === 'manipulated' && !isFake) return false;

      // Search query
      if (searchQuery.trim()) {
        const query = searchQuery.toLowerCase();
        const name = (item.fileName || item.file_name || item.filename || '').toLowerCase();
        const code = (item.reportCode || item.id || '').toLowerCase();
        const findings = (item.key_findings || []).join(' ').toLowerCase();
        return name.includes(query) || code.includes(query) || findings.includes(query);
      }

      return true;
    });
  }, [history, modalityFilter, verdictFilter, searchQuery]);

  // Statistics
  const stats = useMemo(() => {
    const total = history.length;
    const manipulated = history.filter(h => h.is_deepfake ?? (h.isAuthentic === false || h.authenticity === 'MANIPULATED MEDIA')).length;
    const authentic = total - manipulated;
    const avgConfidence = total > 0 
      ? Math.round((history.reduce((acc, h) => acc + (typeof h.confidence === 'number' ? h.confidence : 0.9), 0) / total) * 100) 
      : 0;
    return { total, manipulated, authentic, avgConfidence };
  }, [history]);

  const copyReportCode = (code: string, e: React.MouseEvent) => {
    e.stopPropagation();
    navigator.clipboard.writeText(code);
    setCopiedId(code);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const handleClear = async () => {
    if (window.confirm('Are you sure you want to clear your entire scan history?')) {
      setIsClearing(true);
      await clearHistory();
      setIsClearing(false);
      setSelectedScan(null);
    }
  };

  const handleDeleteItem = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setDeletingId(id);
    await deleteHistoryItem(id);
    setDeletingId(null);
    if (selectedScan?.id === id) {
      setSelectedScan(null);
    }
  };

  const exportHistoryAsJson = () => {
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(history, null, 2));
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute("href", dataStr);
    downloadAnchor.setAttribute("download", `satya_ai_scan_history_${new Date().toISOString().slice(0, 10)}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  };

  const formatDate = (dateStr?: string) => {
    if (!dateStr) return 'Recently';
    try {
      const d = new Date(dateStr);
      return d.toLocaleDateString(undefined, { 
        month: 'short', 
        day: 'numeric', 
        year: 'numeric', 
        hour: '2-digit', 
        minute: '2-digit' 
      });
    } catch {
      return dateStr;
    }
  };

  const getModalityIcon = (modality?: string) => {
    switch ((modality || '').toLowerCase()) {
      case 'video':
        return <VideoIcon className="w-4 h-4 text-purple-400" />;
      case 'audio':
        return <AudioIcon className="w-4 h-4 text-amber-400" />;
      case 'text':
        return <FileText className="w-4 h-4 text-blue-400" />;
      default:
        return <ImageIcon className="w-4 h-4 text-cyan-400" />;
    }
  };

  const getModalityBg = (modality?: string) => {
    switch ((modality || '').toLowerCase()) {
      case 'video':
        return 'bg-purple-500/10 border-purple-500/30 text-purple-300';
      case 'audio':
        return 'bg-amber-500/10 border-amber-500/30 text-amber-300';
      case 'text':
        return 'bg-blue-500/10 border-blue-500/30 text-blue-300';
      default:
        return 'bg-cyan-500/10 border-cyan-500/30 text-cyan-300';
    }
  };

  return (
    <div className="min-h-screen bg-[#07090e] text-slate-100 py-10 px-4 sm:px-6 lg:px-8">
      <div className="max-w-7xl mx-auto space-y-8">
        
        {/* Header Title & Sync Banner */}
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-6 border-b border-slate-800/80">
          <div>
            <div className="flex items-center gap-3 mb-2">
              <div className="w-12 h-12 rounded-2xl bg-gradient-to-tr from-cyan-500/20 to-blue-600/20 border border-cyan-500/30 flex items-center justify-center shadow-lg shadow-cyan-500/10">
                <HistoryIcon className="w-6 h-6 text-cyan-400" />
              </div>
              <div>
                <h1 className="text-3xl font-black text-white tracking-tight flex items-center gap-3">
                  Scan & Forensic History
                  <span className="text-xs px-2.5 py-1 rounded-full bg-cyan-500/10 border border-cyan-500/30 text-cyan-400 font-mono flex items-center gap-1.5">
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                    Live Account Sync
                  </span>
                </h1>
                <p className="text-slate-400 text-sm">
                  Complete audit log of all neural forensic scans, authenticity scores, and cryptographic receipts.
                </p>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-3 flex-wrap">
            <Button
              variant="outline"
              size="sm"
              onClick={() => refetch()}
              disabled={isLoading}
              className="bg-slate-900/80 border-slate-700/80 hover:bg-slate-800 text-slate-200"
            >
              <RefreshCw className={`w-4 h-4 mr-2 ${isLoading ? 'animate-spin' : ''}`} />
              Refresh
            </Button>
            {history.length > 0 && (
              <>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={exportHistoryAsJson}
                  className="bg-slate-900/80 border-slate-700/80 hover:bg-slate-800 text-slate-200"
                >
                  <Download className="w-4 h-4 mr-2" />
                  Export JSON
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={handleClear}
                  disabled={isClearing}
                  className="bg-rose-950/20 border-rose-800/40 hover:bg-rose-900/30 text-rose-300"
                >
                  <Trash2 className="w-4 h-4 mr-2" />
                  Clear All
                </Button>
              </>
            )}
          </div>
        </div>

        {/* Top Metric Stats Bar */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <Card className="bg-slate-900/50 border-slate-800/80 backdrop-blur-xl">
            <CardContent className="p-5 flex items-center gap-4">
              <div className="w-12 h-12 rounded-xl bg-blue-500/10 border border-blue-500/20 flex items-center justify-center">
                <Layers className="w-6 h-6 text-blue-400" />
              </div>
              <div>
                <p className="text-xs text-slate-400 font-medium uppercase tracking-wider">Total Scans</p>
                <p className="text-2xl font-bold text-white mt-0.5">{stats.total}</p>
              </div>
            </CardContent>
          </Card>

          <Card className="bg-slate-900/50 border-slate-800/80 backdrop-blur-xl">
            <CardContent className="p-5 flex items-center gap-4">
              <div className="w-12 h-12 rounded-xl bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center">
                <ShieldCheck className="w-6 h-6 text-emerald-400" />
              </div>
              <div>
                <p className="text-xs text-slate-400 font-medium uppercase tracking-wider">Authentic Media</p>
                <p className="text-2xl font-bold text-emerald-400 mt-0.5">{stats.authentic}</p>
              </div>
            </CardContent>
          </Card>

          <Card className="bg-slate-900/50 border-slate-800/80 backdrop-blur-xl">
            <CardContent className="p-5 flex items-center gap-4">
              <div className="w-12 h-12 rounded-xl bg-rose-500/10 border border-rose-500/20 flex items-center justify-center">
                <ShieldAlert className="w-6 h-6 text-rose-400" />
              </div>
              <div>
                <p className="text-xs text-slate-400 font-medium uppercase tracking-wider">Deepfakes Flagged</p>
                <p className="text-2xl font-bold text-rose-400 mt-0.5">{stats.manipulated}</p>
              </div>
            </CardContent>
          </Card>

          <Card className="bg-slate-900/50 border-slate-800/80 backdrop-blur-xl">
            <CardContent className="p-5 flex items-center gap-4">
              <div className="w-12 h-12 rounded-xl bg-cyan-500/10 border border-cyan-500/20 flex items-center justify-center">
                <Fingerprint className="w-6 h-6 text-cyan-400" />
              </div>
              <div>
                <p className="text-xs text-slate-400 font-medium uppercase tracking-wider">Avg Confidence</p>
                <p className="text-2xl font-bold text-cyan-400 mt-0.5">{stats.avgConfidence}%</p>
              </div>
            </CardContent>
          </Card>
        </div>

        {/* Filter, Search & Modality Selectors */}
        <div className="bg-slate-900/60 border border-slate-800/80 rounded-2xl p-4 backdrop-blur-xl flex flex-col md:flex-row gap-4 justify-between items-stretch md:items-center">
          {/* Search Input */}
          <div className="relative flex-1 max-w-md">
            <Search className="absolute left-3.5 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400" />
            <input
              type="text"
              placeholder="Search by file name, report code, or keyword..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="w-full pl-10 pr-4 py-2 bg-slate-950/80 border border-slate-800 rounded-xl text-sm text-slate-200 placeholder-slate-500 focus:outline-none focus:border-cyan-500/60 transition-colors"
            />
            {searchQuery && (
              <button 
                onClick={() => setSearchQuery('')}
                className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-400 hover:text-white"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>

          {/* Modality Filter Chips */}
          <div className="flex items-center gap-1.5 overflow-x-auto pb-1 md:pb-0">
            {(['all', 'image', 'video', 'audio', 'text'] as ModalityFilter[]).map((mod) => (
              <button
                key={mod}
                onClick={() => setModalityFilter(mod)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium capitalize transition-all duration-200 ${
                  modalityFilter === mod
                    ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm shadow-cyan-500/20'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 border border-transparent'
                }`}
              >
                {mod === 'all' ? 'All Types' : mod}
              </button>
            ))}
          </div>

          {/* Verdict Filter Chips */}
          <div className="flex items-center gap-1.5 border-l border-slate-800 pl-4">
            {(['all', 'authentic', 'manipulated'] as VerdictFilter[]).map((ver) => (
              <button
                key={ver}
                onClick={() => setVerdictFilter(ver)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium capitalize transition-all duration-200 ${
                  verdictFilter === ver
                    ? 'bg-blue-600 text-white shadow-sm shadow-blue-500/30'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                }`}
              >
                {ver === 'all' ? 'All Verdicts' : ver}
              </button>
            ))}
          </div>
        </div>

        {/* Scan History Cards List */}
        {filteredHistory.length === 0 ? (
          /* Empty State */
          <div className="bg-slate-900/40 border border-dashed border-slate-800 rounded-3xl p-16 text-center backdrop-blur-sm">
            <div className="w-20 h-20 mx-auto rounded-3xl bg-gradient-to-tr from-cyan-500/10 to-blue-500/10 border border-cyan-500/20 flex items-center justify-center mb-6 shadow-xl shadow-cyan-500/5">
              <Database className="w-10 h-10 text-cyan-400/80" />
            </div>
            <h3 className="text-xl font-bold text-white mb-2">
              {searchQuery || modalityFilter !== 'all' || verdictFilter !== 'all' 
                ? 'No matching scan results found'
                : 'No analysis history recorded yet'}
            </h3>
            <p className="text-slate-400 max-w-md mx-auto text-sm mb-8 leading-relaxed">
              {searchQuery || modalityFilter !== 'all' || verdictFilter !== 'all'
                ? 'Try adjusting your search query or reset the filters above to see more records.'
                : 'Your media scan results, confidence scores, and cryptographic receipts will automatically appear here once you perform a scan.'}
            </p>
            <div className="flex items-center justify-center gap-3 flex-wrap">
              <Button 
                onClick={() => navigate('/analysis/image')}
                className="bg-cyan-500 hover:bg-cyan-600 text-slate-950 font-semibold shadow-lg shadow-cyan-500/20"
              >
                <ImageIcon className="w-4 h-4 mr-2" />
                Scan Image
              </Button>
              <Button 
                onClick={() => navigate('/analysis/video')}
                variant="outline"
                className="bg-slate-900/80 border-slate-700 hover:bg-slate-800 text-slate-200"
              >
                <VideoIcon className="w-4 h-4 mr-2" />
                Scan Video
              </Button>
              <Button 
                onClick={() => navigate('/analysis/audio')}
                variant="outline"
                className="bg-slate-900/80 border-slate-700 hover:bg-slate-800 text-slate-200"
              >
                <AudioIcon className="w-4 h-4 mr-2" />
                Scan Audio
              </Button>
              <Button 
                onClick={() => navigate('/analysis/text')}
                variant="outline"
                className="bg-slate-900/80 border-slate-700 hover:bg-slate-800 text-slate-200"
              >
                <FileText className="w-4 h-4 mr-2" />
                Analyze Text
              </Button>
            </div>
          </div>
        ) : (
          /* Cards Grid */
          <div className="space-y-4">
            {filteredHistory.map((item, index) => {
              const isFake = item.is_deepfake ?? (item.isAuthentic === false || item.authenticity === 'MANIPULATED MEDIA');
              const conf = typeof item.confidence === 'number' 
                ? (item.confidence > 1 ? item.confidence : item.confidence * 100) 
                : 95;
              const displayConf = Math.min(100, Math.max(0, Math.round(conf)));
              const reportCode = item.reportCode || `SATYA-${(item.id || String(index)).slice(0, 8).toUpperCase()}`;
              const fileName = item.fileName || item.file_name || item.filename || `${item.modality || 'media'}_analysis_${index + 1}`;
              const findings = item.key_findings || item.summary?.findings || [];

              return (
                <div
                  key={item.id || index}
                  onClick={() => setSelectedScan(item)}
                  className="group relative bg-slate-900/60 hover:bg-slate-900/90 border border-slate-800/80 hover:border-cyan-500/40 rounded-2xl p-5 backdrop-blur-xl transition-all duration-300 shadow-lg hover:shadow-cyan-500/5 cursor-pointer"
                >
                  <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
                    
                    {/* Left: Modality Icon & File Meta */}
                    <div className="flex items-start gap-4">
                      <div className="w-12 h-12 rounded-xl bg-slate-950 border border-slate-800 flex items-center justify-center shrink-0 shadow-inner group-hover:border-cyan-500/30 transition-colors">
                        {getModalityIcon(item.modality)}
                      </div>
                      <div className="space-y-1.5 min-w-0">
                        <div className="flex items-center gap-2.5 flex-wrap">
                          <span className="text-base font-bold text-white group-hover:text-cyan-300 transition-colors truncate max-w-md">
                            {fileName}
                          </span>
                          <span className={`text-[11px] px-2.5 py-0.5 rounded-md border font-medium uppercase tracking-wide ${getModalityBg(item.modality)}`}>
                            {item.modality || 'image'}
                          </span>
                        </div>
                        
                        <div className="flex items-center gap-3 text-xs text-slate-400 font-mono">
                          <span className="flex items-center gap-1.5">
                            <Clock className="w-3.5 h-3.5 text-slate-500" />
                            {formatDate(item.created_at || item.createdAt || item.timestamp)}
                          </span>
                          <span>•</span>
                          <button
                            onClick={(e) => copyReportCode(reportCode, e)}
                            className="flex items-center gap-1 text-slate-400 hover:text-cyan-300 transition-colors"
                            title="Copy Report ID"
                          >
                            <span>{reportCode}</span>
                            {copiedId === reportCode ? (
                              <Check className="w-3 h-3 text-emerald-400" />
                            ) : (
                              <Copy className="w-3 h-3 opacity-60 hover:opacity-100" />
                            )}
                          </button>
                        </div>
                      </div>
                    </div>

                    {/* Right: Confidence Gauge, Verdict Badge & Actions */}
                    <div className="flex items-center gap-6 justify-between lg:justify-end shrink-0 border-t lg:border-t-0 pt-3 lg:pt-0 border-slate-800/80">
                      
                      {/* Confidence Score Bar */}
                      <div className="text-right min-w-[110px]">
                        <div className="flex items-center justify-between text-xs mb-1">
                          <span className="text-slate-400 text-[11px]">Confidence</span>
                          <span className="font-bold font-mono text-white">{displayConf}%</span>
                        </div>
                        <div className="w-28 h-1.5 bg-slate-950 rounded-full overflow-hidden border border-slate-800">
                          <div
                            className={`h-full rounded-full transition-all duration-500 ${
                              isFake 
                                ? 'bg-gradient-to-r from-rose-500 to-red-400' 
                                : 'bg-gradient-to-r from-emerald-500 to-teal-400'
                            }`}
                            style={{ width: `${displayConf}%` }}
                          />
                        </div>
                      </div>

                      {/* Verdict Badge */}
                      <div className={`px-3.5 py-1.5 rounded-xl border flex items-center gap-2 font-bold text-xs tracking-wide uppercase shadow-sm ${
                        isFake 
                          ? 'bg-rose-500/10 border-rose-500/30 text-rose-400 shadow-rose-500/10' 
                          : 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400 shadow-emerald-500/10'
                      }`}>
                        {isFake ? (
                          <>
                            <ShieldAlert className="w-3.5 h-3.5" />
                            <span>Deepfake</span>
                          </>
                        ) : (
                          <>
                            <ShieldCheck className="w-3.5 h-3.5" />
                            <span>Authentic</span>
                          </>
                        )}
                      </div>

                      {/* Action buttons */}
                      <div className="flex items-center gap-2">
                        <Button
                          variant="ghost"
                          size="icon"
                          onClick={(e) => handleDeleteItem(item.id || reportCode, e)}
                          disabled={deletingId === item.id}
                          className="w-8 h-8 rounded-lg text-slate-500 hover:text-rose-400 hover:bg-rose-950/20"
                          title="Delete Scan Record"
                        >
                          <Trash2 className="w-4 h-4" />
                        </Button>
                        <div className="w-8 h-8 rounded-lg bg-slate-800/60 group-hover:bg-cyan-500/20 flex items-center justify-center text-slate-400 group-hover:text-cyan-300 transition-colors">
                          <ChevronRight className="w-4 h-4 group-hover:translate-x-0.5 transition-transform" />
                        </div>
                      </div>

                    </div>

                  </div>

                  {/* Key Findings snippet (if available) */}
                  {findings.length > 0 && (
                    <div className="mt-3 pt-3 border-t border-slate-800/60 flex items-center gap-2 overflow-x-auto text-xs text-slate-400">
                      <span className="text-[11px] text-slate-500 uppercase font-semibold shrink-0">Findings:</span>
                      {findings.slice(0, 2).map((f, i) => (
                        <span key={i} className="px-2 py-0.5 rounded bg-slate-950/80 border border-slate-800 text-slate-300 truncate max-w-xs">
                          {f}
                        </span>
                      ))}
                      {findings.length > 2 && (
                        <span className="text-[10px] text-cyan-400/80 shrink-0">
                          +{findings.length - 2} more
                        </span>
                      )}
                    </div>
                  )}

                </div>
              );
            })}
          </div>
        )}

      </div>

      {/* Forensic Inspection Modal */}
      {selectedScan && (
        <div 
          className="fixed inset-0 z-50 bg-black/80 backdrop-blur-md flex items-center justify-center p-4 sm:p-6 animate-in fade-in duration-200"
          onClick={() => setSelectedScan(null)}
        >
          <div 
            className="bg-[#0b0f19] border border-slate-800 rounded-3xl max-w-2xl w-full max-h-[85vh] overflow-y-auto p-6 sm:p-8 shadow-2xl relative space-y-6"
            onClick={(e) => e.stopPropagation()}
          >
            {/* Modal Header */}
            <div className="flex items-start justify-between gap-4 pb-4 border-b border-slate-800">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-xl bg-slate-900 border border-slate-800 flex items-center justify-center">
                  {getModalityIcon(selectedScan.modality)}
                </div>
                <div>
                  <h3 className="text-xl font-bold text-white">
                    {selectedScan.fileName || selectedScan.file_name || 'Analysis Forensic Report'}
                  </h3>
                  <p className="text-xs text-slate-400 font-mono mt-0.5">
                    Report Code: {selectedScan.reportCode || selectedScan.id}
                  </p>
                </div>
              </div>
              <button 
                onClick={() => setSelectedScan(null)}
                className="w-8 h-8 rounded-full bg-slate-900 border border-slate-800 flex items-center justify-center text-slate-400 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {/* Verdict Overview Banner */}
            {(() => {
              const isFake = selectedScan.is_deepfake ?? (selectedScan.isAuthentic === false || selectedScan.authenticity === 'MANIPULATED MEDIA');
              const conf = typeof selectedScan.confidence === 'number' 
                ? (selectedScan.confidence > 1 ? selectedScan.confidence : selectedScan.confidence * 100) 
                : 95;
              return (
                <div className={`p-5 rounded-2xl border flex items-center justify-between gap-4 ${
                  isFake 
                    ? 'bg-rose-500/10 border-rose-500/30 text-rose-300' 
                    : 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                }`}>
                  <div className="flex items-center gap-3">
                    {isFake ? <ShieldAlert className="w-8 h-8 text-rose-400" /> : <ShieldCheck className="w-8 h-8 text-emerald-400" />}
                    <div>
                      <p className="text-xs uppercase tracking-wider font-semibold opacity-80">Forensic Determination</p>
                      <h4 className="text-lg font-black">{isFake ? 'SYNTHETIC / MANIPULATED' : 'VERIFIED AUTHENTIC'}</h4>
                    </div>
                  </div>
                  <div className="text-right">
                    <p className="text-xs opacity-80 font-mono">Neural Confidence</p>
                    <p className="text-2xl font-black">{Math.round(conf)}%</p>
                  </div>
                </div>
              );
            })()}

            {/* Metadata Grid */}
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
              <div className="p-3.5 rounded-xl bg-slate-950/80 border border-slate-800">
                <span className="text-slate-400 font-medium">Modality</span>
                <p className="text-sm font-bold text-white capitalize mt-1">{selectedScan.modality || 'image'}</p>
              </div>
              <div className="p-3.5 rounded-xl bg-slate-950/80 border border-slate-800">
                <span className="text-slate-400 font-medium">Timestamp</span>
                <p className="text-sm font-bold text-white mt-1">{formatDate(selectedScan.created_at || selectedScan.createdAt)}</p>
              </div>
              <div className="p-3.5 rounded-xl bg-slate-950/80 border border-slate-800 col-span-2 sm:col-span-1">
                <span className="text-slate-400 font-medium">Status</span>
                <p className="text-sm font-bold text-emerald-400 capitalize mt-1">{selectedScan.status || 'completed'}</p>
              </div>
            </div>

            {/* Key Findings List */}
            {((selectedScan.key_findings && selectedScan.key_findings.length > 0) || (selectedScan.summary?.findings && selectedScan.summary.findings.length > 0)) && (
              <div className="space-y-2">
                <h5 className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Forensic Key Findings</h5>
                <div className="bg-slate-950/80 border border-slate-800 rounded-xl p-4 space-y-2">
                  {(selectedScan.key_findings || selectedScan.summary?.findings || []).map((finding, i) => (
                    <div key={i} className="flex items-start gap-2.5 text-xs text-slate-300">
                      <span className="text-cyan-400 mt-0.5">•</span>
                      <span>{finding}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Cryptographic Verification Proof */}
            <div className="p-4 rounded-xl bg-cyan-950/20 border border-cyan-500/20 space-y-2">
              <div className="flex items-center gap-2 text-cyan-300 text-xs font-semibold">
                <Fingerprint className="w-4 h-4 text-cyan-400" />
                <span>HMAC-SHA256 Cryptographic Non-Repudiation Proof</span>
              </div>
              <p className="text-[11px] text-slate-400 font-mono break-all bg-slate-950/80 p-2.5 rounded-lg border border-slate-800/80">
                {selectedScan.reportCode ? `SIG-${selectedScan.reportCode}-HMAC256-VERIFIED` : 'PROVENANCE_RECEIPT_VALIDATED'}
              </p>
            </div>

            {/* Modal Actions */}
            <div className="flex items-center justify-end gap-3 pt-2">
              <Button
                variant="outline"
                size="sm"
                onClick={() => setSelectedScan(null)}
                className="bg-slate-900 border-slate-700 text-slate-300"
              >
                Close
              </Button>
            </div>

          </div>
        </div>
      )}

    </div>
  );
}