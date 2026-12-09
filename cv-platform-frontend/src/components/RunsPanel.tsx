import { useEffect, useState } from 'react';
import { RefreshCw, ExternalLink, BarChart3, Download } from 'lucide-react';
import { ResultRunItem } from '../types';

function statusBadgeClass(status: string): string {
  const s = status.toLowerCase();
  if (s === 'completed' || s === 'finished') {
    return 'bg-emerald-500/15 text-emerald-700 border-emerald-500/30';
  }
  if (s === 'running' || s === 'queued') {
    return 'bg-[#0194e2]/10 text-[#0194e2] border-[#0194e2]/30';
  }
  if (s === 'failed') {
    return 'bg-red-500/15 text-red-600 border-red-500/30';
  }
  return 'bg-amber-500/15 text-amber-700 border-amber-500/30';
}

export default function RunsPanel() {
  const [runs, setRuns] = useState<ResultRunItem[]>([]);
  const [mlflowUrl, setMlflowUrl] = useState<string>('http://localhost:5000');
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [exportingKey, setExportingKey] = useState<string | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);

  const handleExport = async (run: ResultRunItem, mode: 'pt' | 'torchscript' | 'onnx') => {
    const key = `${run.run_id}:${mode}`;
    setExportingKey(key);
    setExportError(null);
    const url =
      mode === 'pt'
        ? `/api/results/runs/${encodeURIComponent(run.run_id)}/download`
        : `/api/results/runs/${encodeURIComponent(run.run_id)}/export?format=${mode}`;
    try {
      const res = await fetch(url);
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Export failed (HTTP ${res.status})`);
      }
      const blob = await res.blob();
      const ext = mode === 'pt' ? 'pt' : mode === 'torchscript' ? 'torchscript.pt' : 'onnx';
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `${run.model_name || 'model'}_${run.run_id}.${ext}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(a.href);
    } catch (err: any) {
      setExportError(err.message || 'Failed to export model.');
    } finally {
      setExportingKey(null);
    }
  };

  const fetchRuns = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch('/api/results/runs');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setRuns(data.runs || []);
      if (data.mlflow_ui_url) setMlflowUrl(data.mlflow_ui_url);
    } catch (err: any) {
      setError(err.message || 'Failed to load training runs.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchRuns();
  }, []);

  return (
    <div className="flex-1 overflow-y-auto p-6 bg-[#f5f7f9]">
      <div className="max-w-6xl mx-auto bg-white border border-[#e2e8f0] rounded-xl p-5 shadow-lg shadow-black/25">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-[#0194e2]/10 border border-[#0194e2]/30 flex items-center justify-center">
              <BarChart3 size={16} className="text-[#0194e2]" />
            </div>
            <div>
              <h2 className="text-[15px] font-semibold text-[#111827]">Training Runs & MLflow Results</h2>
              <div className="text-xs text-[#6b7280]">
                Tracked experiments, checkpoints, and validation metrics
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <a
              href={mlflowUrl}
              target="_blank"
              rel="noreferrer"
              className="px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 bg-[#f1f5f9] border border-[#cbd5e1] text-[#0194e2] hover:border-[#0194e2] transition"
            >
              Open MLflow UI <ExternalLink size={13} />
            </a>
            <button
              type="button"
              onClick={fetchRuns}
              className="px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 bg-slate-100 text-[#1f2937] border border-[#cbd5e1] hover:bg-slate-200 transition"
            >
              <RefreshCw size={13} /> Refresh
            </button>
          </div>
        </div>

        {exportError && (
          <div className="mb-3 p-3 rounded-lg bg-red-500/15 border border-red-500/30 text-red-600 text-xs">
            {exportError}
          </div>
        )}

        {loading ? (
          <div className="text-[#6b7280] p-4 text-xs">Loading runs...</div>
        ) : error ? (
          <div className="p-3 rounded-lg bg-red-500/15 border border-red-500/30 text-red-600 text-xs">
            {error}
          </div>
        ) : runs.length === 0 ? (
          <div className="p-8 text-center text-[#6b7280] bg-[#f1f5f9] rounded-lg border border-dashed border-[#e2e8f0] text-xs">
            No training runs recorded yet. Configure and start a run in the Train tab.
          </div>
        ) : (
          <div className="overflow-x-auto bg-[#f1f5f9] border border-[#e2e8f0] rounded-lg">
            <table className="w-full border-collapse text-xs">
              <thead>
                <tr className="text-left border-b border-[#e2e8f0] text-[#6b7280]">
                  <th className="px-3 py-2.5">Run ID</th>
                  <th className="px-3 py-2.5">Model</th>
                  <th className="px-3 py-2.5">Folder</th>
                  <th className="px-3 py-2.5">Status</th>
                  <th className="px-3 py-2.5">Epochs</th>
                  <th className="px-3 py-2.5">Train Loss</th>
                  <th className="px-3 py-2.5">Best Metric</th>
                  <th className="px-3 py-2.5">MLflow ID</th>
                  <th className="px-3 py-2.5">Export</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#e2e8f0]">
                {runs.map((run) => (
                  <tr key={run.run_id} className="hover:bg-slate-100/70 transition">
                    <td className="px-3 py-2 font-mono text-[#1f2937]">{run.run_id}</td>
                    <td className="px-3 py-2 font-semibold text-[#111827]">{run.model_name}</td>
                    <td className="px-3 py-2 text-[#6b7280]">{run.folder}</td>
                    <td className="px-3 py-2">
                      <span
                        className={`text-[10px] font-semibold px-2 py-0.5 rounded-full border uppercase ${statusBadgeClass(run.status)}`}
                      >
                        {run.status}
                      </span>
                    </td>
                    <td className="px-3 py-2 font-mono text-[#374151]">
                      {run.current_epoch}/{run.epochs}
                    </td>
                    <td className="px-3 py-2 font-mono text-[#374151]">
                      {run.train_loss !== null && run.train_loss !== undefined
                        ? Number(run.train_loss).toFixed(4)
                        : '-'}
                    </td>
                    <td className="px-3 py-2 font-mono text-emerald-700">
                      {run.best_metric !== null && run.best_metric !== undefined
                        ? `${run.primary_metric_name || 'score'}: ${Number(run.best_metric).toFixed(4)}`
                        : '-'}
                    </td>
                    <td className="px-3 py-2 font-mono text-[#6b7280]">
                      {run.mlflow_run_id ? run.mlflow_run_id.slice(0, 10) : '-'}
                    </td>
                    <td className="px-3 py-2">
                      {run.checkpoint_path ? (
                        <div className="flex items-center gap-1.5">
                          {(
                            [
                              { mode: 'pt', label: '.pt' },
                              { mode: 'torchscript', label: 'TorchScript' },
                              { mode: 'onnx', label: 'ONNX' },
                            ] as const
                          ).map(({ mode, label }) => {
                            const busy = exportingKey === `${run.run_id}:${mode}`;
                            return (
                              <button
                                key={mode}
                                type="button"
                                disabled={exportingKey !== null}
                                onClick={() => handleExport(run, mode)}
                                className="px-2 py-1 rounded text-[11px] font-medium bg-white text-[#1f2937] border border-[#cbd5e1] hover:bg-slate-100 disabled:opacity-50 inline-flex items-center gap-1 transition"
                              >
                                <Download size={11} />
                                {busy ? '...' : label}
                              </button>
                            );
                          })}
                        </div>
                      ) : (
                        <span className="text-[11px] text-[#9ca3af]">-</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
