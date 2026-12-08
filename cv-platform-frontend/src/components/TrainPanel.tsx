import { useEffect, useRef, useState } from 'react';
import {
  Play,
  Square,
  Eye,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Layers,
  Sliders,
  Terminal,
} from 'lucide-react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from 'recharts';
import {
  DatasetInspectResult,
  ModelSpec,
  PreprocessPreviewResult,
  TrainRunStatus,
} from '../types';

interface TrainPanelProps {
  folders: string[];
  selectedFolder: string;
  onSelectFolder: (folder: string) => void;
  onRunStarted?: (runId: string) => void;
}

const inputCls =
  'w-full bg-[#f1f5f9] border border-[#cbd5e1] text-[#111827] px-2.5 py-1.5 rounded-lg text-xs focus:outline-none focus:border-[#0194e2] focus:ring-2 focus:ring-[#0194e2]/20 transition';

const cardCls =
  'bg-white border border-[#e2e8f0] rounded-xl p-5 shadow-lg shadow-black/25';

const stepBadgeCls =
  'w-5 h-5 rounded-full bg-[#0194e2]/10 border border-[#0194e2]/35 text-[#0194e2] text-[11px] font-bold inline-flex items-center justify-center';

export default function TrainPanel({
  folders,
  selectedFolder,
  onSelectFolder,
  onRunStarted,
}: TrainPanelProps) {
  const [models, setModels] = useState<ModelSpec[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>('deeplabv3');
  const [inspect, setInspect] = useState<DatasetInspectResult | null>(null);
  const [inspectLoading, setInspectLoading] = useState<boolean>(false);
  const [inspectError, setInspectError] = useState<string | null>(null);

  // Preprocessing config (stored as strings so inputs can be cleared cleanly while typing)
  const [imageHeight, setImageHeight] = useState<string>('512');
  const [imageWidth, setImageWidth] = useState<string>('512');
  const [tensorDtype, setTensorDtype] = useState<string>('float32');
  const [selectedClasses, setSelectedClasses] = useState<string[]>([]);

  // Training config
  const [epochs, setEpochs] = useState<string>('10');
  const [batchSize, setBatchSize] = useState<string>('4');
  const [learningRate, setLearningRate] = useState<string>('0.0001');
  const [valSplit, setValSplit] = useState<string>('0.2');
  const [pretrained, setPretrained] = useState<boolean>(true);

  // Preview & active run state
  const [preview, setPreview] = useState<PreprocessPreviewResult | null>(null);
  const [previewLoading, setPreviewLoading] = useState<boolean>(false);
  const [previewError, setPreviewError] = useState<string | null>(null);

  const [runStatus, setRunStatus] = useState<TrainRunStatus | null>(null);
  const [startError, setStartError] = useState<string | null>(null);
  const [starting, setStarting] = useState<boolean>(false);
  const logsContainerRef = useRef<HTMLPreElement | null>(null);
  const shouldAutoScrollRef = useRef<boolean>(true);

  useEffect(() => {
    let active = true;
    fetch('/api/train/active')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (active && data?.active?.run_id) {
          setRunStatus(data.active as TrainRunStatus);
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    shouldAutoScrollRef.current = true;
  }, [runStatus?.run_id]);

  const lastLogLine = runStatus?.logs?.[runStatus.logs.length - 1];
  useEffect(() => {
    const el = logsContainerRef.current;
    if (el && shouldAutoScrollRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [runStatus?.logs?.length, lastLogLine]);

  const handleLogsScroll = () => {
    const el = logsContainerRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    shouldAutoScrollRef.current = distanceFromBottom <= 24;
  };

  useEffect(() => {
    let active = true;
    fetch('/api/models')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data) => {
        if (!active) return;
        const list: ModelSpec[] = data.models || [];
        setModels(list);
        if (list.length > 0) {
          const initial = list.find((m) => m.name === 'deeplabv3') || list[0];
          setSelectedModel(initial.name);
          setImageHeight(String(initial.default_image_size[0]));
          setImageWidth(String(initial.default_image_size[1]));
        }
      })
      .catch(() => {
        if (active) setModels([]);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    setInspectLoading(true);
    setInspectError(null);
    setPreview(null);

    fetch(`/api/dataset/inspect?folder=${encodeURIComponent(selectedFolder)}`)
      .then(async (res) => {
        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          throw new Error(errData.detail || `HTTP ${res.status}`);
        }
        return res.json();
      })
      .then((data: DatasetInspectResult) => {
        if (!active) return;
        setInspect(data);
        setSelectedClasses(data.classes || []);
      })
      .catch((err: any) => {
        if (!active) return;
        setInspect(null);
        setInspectError(err.message || 'Failed to inspect dataset folder.');
      })
      .finally(() => {
        if (active) setInspectLoading(false);
      });

    return () => {
      active = false;
    };
  }, [selectedFolder]);

  useEffect(() => {
    if (!runStatus || (runStatus.status !== 'queued' && runStatus.status !== 'running')) {
      return;
    }
    const id = setInterval(async () => {
      try {
        const res = await fetch(`/api/train/${encodeURIComponent(runStatus.run_id)}/status`);
        if (res.ok) {
          const updated: TrainRunStatus = await res.json();
          setRunStatus(updated);
        }
      } catch {
        // Ignore transient poll errors
      }
    }, 2000);
    return () => clearInterval(id);
  }, [runStatus?.run_id, runStatus?.status]);

  const handleSelectModel = (model: ModelSpec) => {
    setSelectedModel(model.name);
    if (model.default_image_size?.length === 2) {
      setImageHeight(String(model.default_image_size[0]));
      setImageWidth(String(model.default_image_size[1]));
    }
  };

  const toggleClass = (cls: string) => {
    setSelectedClasses((prev) =>
      prev.includes(cls) ? prev.filter((c) => c !== cls) : [...prev, cls]
    );
  };

  const parsedHeight = Math.max(16, Number(imageHeight) || 512);
  const parsedWidth = Math.max(16, Number(imageWidth) || 512);
  const parsedEpochs = Math.max(1, Number(epochs) || 1);
  const parsedBatchSize = Math.max(1, Number(batchSize) || 1);
  const parsedLr = Number(learningRate) > 0 ? Number(learningRate) : 0.0001;
  const parsedValSplit = Math.min(0.8, Math.max(0, Number(valSplit) || 0));

  const handlePreviewSample = async () => {
    setPreviewLoading(true);
    setPreviewError(null);
    try {
      const res = await fetch('/api/preprocess/preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          folder: selectedFolder,
          model_name: selectedModel,
          image_size: [parsedHeight, parsedWidth],
          tensor_dtype: tensorDtype,
          classes_to_train: selectedClasses,
          sample_index: 0,
        }),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      const data: PreprocessPreviewResult = await res.json();
      setPreview(data);
    } catch (err: any) {
      setPreviewError(err.message || 'Failed to render preprocessing preview.');
    } finally {
      setPreviewLoading(false);
    }
  };

  const handleStartTraining = async () => {
    setStarting(true);
    setStartError(null);
    try {
      const res = await fetch('/api/train/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          folder: selectedFolder,
          model_name: selectedModel,
          preprocess: {
            image_size: [parsedHeight, parsedWidth],
            tensor_dtype: tensorDtype,
            classes_to_train: selectedClasses,
          },
          training: {
            epochs: parsedEpochs,
            batch_size: parsedBatchSize,
            learning_rate: parsedLr,
            val_split: parsedValSplit,
            pretrained,
          },
        }),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      const started: TrainRunStatus = await res.json();
      setRunStatus(started);
      onRunStarted?.(started.run_id);
    } catch (err: any) {
      setStartError(err.message || 'Failed to start training.');
    } finally {
      setStarting(false);
    }
  };

  const handleStopTraining = async () => {
    if (!runStatus) return;
    try {
      const res = await fetch(`/api/train/${encodeURIComponent(runStatus.run_id)}/stop`, {
        method: 'POST',
      });
      if (res.ok) {
        const updated: TrainRunStatus = await res.json();
        setRunStatus(updated);
      }
    } catch {
      // Ignore stop errors
    }
  };

  const isRunActive =
    runStatus !== null && (runStatus.status === 'queued' || runStatus.status === 'running');
  const folderOptions = Array.from(new Set(['', ...folders, selectedFolder])).sort();
  const progressPct =
    runStatus && runStatus.epochs > 0
      ? Math.round((runStatus.current_epoch / runStatus.epochs) * 100)
      : 0;
  const canRenderCharts = typeof ResizeObserver !== 'undefined';

  return (
    <div className="flex-1 overflow-y-auto p-6 bg-[#f5f7f9]">
      <div className="max-w-6xl mx-auto flex flex-col gap-5">
        {/* 1. Dataset Directory Selection */}
        <section className={cardCls}>
          <div className="flex items-center gap-2 mb-3.5">
            <span className={stepBadgeCls}>1</span>
            <h2 className="text-[15px] font-semibold text-[#111827]">Dataset Directory</h2>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 items-center">
            <div>
              <label
                htmlFor="train-folder-select"
                className="block text-[11px] font-medium text-[#6b7280] mb-1.5"
              >
                Selected Dataset Folder
              </label>
              <select
                id="train-folder-select"
                aria-label="Dataset Folder"
                value={selectedFolder}
                onChange={(e) => onSelectFolder(e.target.value)}
                className={inputCls}
              >
                {folderOptions.map((f) => (
                  <option key={f || '__root__'} value={f}>
                    {f || '(Root / All Files)'}
                  </option>
                ))}
              </select>
            </div>

            <div className="lg:col-span-2">
              {inspectLoading ? (
                <div className="text-[#6b7280] text-xs">Inspecting directory...</div>
              ) : inspectError ? (
                <div className="text-red-600 text-xs">{inspectError}</div>
              ) : inspect ? (
                <div
                  className={`flex flex-col gap-2 px-3.5 py-2.5 rounded-lg bg-[#f1f5f9] border ${
                    inspect.trainable ? 'border-emerald-500/30' : 'border-amber-500/35'
                  }`}
                >
                  <div className="flex flex-wrap items-center gap-3 text-xs">
                    <span className="inline-flex items-center gap-1.5 text-[#1f2937]">
                      {inspect.trainable ? (
                        <CheckCircle2 size={15} className="text-emerald-700" />
                      ) : (
                        <AlertTriangle size={15} className="text-amber-700" />
                      )}
                      <strong className="text-[#111827]">{inspect.paired_images}</strong> paired /{' '}
                      {inspect.total_images} images
                    </span>
                    <span className="text-[11px] px-2.5 py-0.5 rounded-full bg-slate-100 text-[#6b7280]">
                      Annotations: <strong className="text-[#1f2937]">{inspect.annotation_type}</strong>
                    </span>
                    <span className="text-[11px] px-2.5 py-0.5 rounded-full bg-[#0194e2]/10 text-[#0194e2]">
                      Task: <strong>{inspect.suggested_task}</strong>
                    </span>
                  </div>
                  {inspect.warning && (
                    <div className="text-xs text-amber-700">{inspect.warning}</div>
                  )}
                </div>
              ) : null}
            </div>
          </div>
        </section>

        {/* 2. Model Selection */}
        <section className={cardCls}>
          <div className="flex items-center gap-2 mb-3.5">
            <span className={stepBadgeCls}>2</span>
            <h2 className="text-[15px] font-semibold text-[#111827]">Model Selection</h2>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            {models.map((m) => {
              const active = selectedModel === m.name;
              return (
                <button
                  key={m.name}
                  type="button"
                  onClick={() => handleSelectModel(m)}
                  className={`text-left p-3.5 rounded-lg border transition hover:-translate-y-0.5 ${
                    active
                      ? 'bg-[#0194e2]/10 border-[#0194e2] ring-1 ring-[#0194e2]/30'
                      : 'bg-[#f1f5f9] border-[#e2e8f0] hover:border-[#0194e2]/60'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 mb-1.5">
                    <span className="font-semibold text-[13px] text-[#111827]">{m.display_name}</span>
                    <span
                      className={`text-[10px] font-semibold px-2 py-0.5 rounded-full capitalize ${
                        active ? 'bg-[#0194e2]/20 text-[#0077b6]' : 'bg-slate-100 text-[#0194e2]'
                      }`}
                    >
                      {m.task}
                    </span>
                  </div>
                  <div className="text-[11px] text-[#6b7280] leading-relaxed">{m.description}</div>
                  <div className="mt-2 text-[10px] font-mono text-[#6b7280]">
                    Default: {m.default_image_size[0]}×{m.default_image_size[1]}
                  </div>
                </button>
              );
            })}
          </div>
        </section>

        {/* 3. Preprocessing & 4. Training Parameters */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <section className={cardCls}>
            <div className="flex items-center justify-between gap-2 mb-3.5">
              <div className="flex items-center gap-2">
                <span className={stepBadgeCls}>3</span>
                <Layers size={15} className="text-[#6b7280]" />
                <h2 className="text-[15px] font-semibold text-[#111827]">Preprocessing</h2>
              </div>
              <button
                type="button"
                onClick={handlePreviewSample}
                disabled={previewLoading || !inspect?.trainable}
                className="px-3 py-1 rounded-md text-xs font-medium inline-flex items-center gap-1.5 bg-slate-100 text-[#1f2937] border border-[#cbd5e1] hover:bg-slate-200 disabled:opacity-45 disabled:cursor-not-allowed transition"
              >
                <Eye size={13} /> {previewLoading ? 'Rendering...' : 'Preview Sample'}
              </button>
            </div>

            <div className="grid grid-cols-3 gap-2.5 mb-3.5">
              <div>
                <label className="block text-[11px] text-[#6b7280] mb-1">Height</label>
                <input
                  type="number"
                  min={16}
                  max={2048}
                  value={imageHeight}
                  onChange={(e) => setImageHeight(e.target.value)}
                  className={inputCls}
                />
              </div>
              <div>
                <label className="block text-[11px] text-[#6b7280] mb-1">Width</label>
                <input
                  type="number"
                  min={16}
                  max={2048}
                  value={imageWidth}
                  onChange={(e) => setImageWidth(e.target.value)}
                  className={inputCls}
                />
              </div>
              <div>
                <label className="block text-[11px] text-[#6b7280] mb-1">Tensor Dtype</label>
                <select
                  aria-label="Tensor Dtype"
                  value={tensorDtype}
                  onChange={(e) => setTensorDtype(e.target.value)}
                  className={inputCls}
                >
                  <option value="float32">float32</option>
                  <option value="float16">float16</option>
                  <option value="bfloat16">bfloat16</option>
                </select>
              </div>
            </div>

            <div>
              <div className="text-[11px] font-medium text-[#6b7280] mb-1.5">Classes to Train</div>
              {inspect?.classes?.length ? (
                <div className="flex flex-wrap gap-2">
                  {inspect.classes.map((cls) => {
                    const checked = selectedClasses.includes(cls);
                    return (
                      <label
                        key={cls}
                        className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-xs cursor-pointer transition ${
                          checked
                            ? 'bg-[#0194e2]/10 border-[#0194e2]/50 text-[#0194e2] font-medium'
                            : 'bg-[#f1f5f9] border-[#cbd5e1] text-[#6b7280] hover:border-[#94a3b8]'
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleClass(cls)}
                          className="accent-blue-500"
                        />
                        <span>{cls}</span>
                      </label>
                    );
                  })}
                </div>
              ) : (
                <div className="text-xs text-[#6b7280]">No classes discovered in this folder.</div>
              )}
            </div>

            {previewError && <div className="mt-2.5 text-xs text-red-600">{previewError}</div>}

            {preview && (
              <div className="mt-3.5 p-3 rounded-lg bg-[#f1f5f9] border border-[#e2e8f0] flex items-center gap-3.5">
                <img
                  src={preview.image_base64}
                  alt={preview.sample_name}
                  className="w-28 h-28 object-contain rounded-md border border-[#e2e8f0] shrink-0"
                />
                <div className="text-[11px] text-[#6b7280] space-y-1">
                  <div className="text-xs font-semibold text-[#111827]">{preview.sample_name}</div>
                  <div className="font-mono">
                    Tensor: [{preview.tensor_shape.join(', ')}] ({preview.tensor_dtype})
                  </div>
                  <div>Target: {preview.target_summary.type}</div>
                  {preview.target_summary.classes_present && (
                    <div>Classes: {preview.target_summary.classes_present.join(', ') || 'none'}</div>
                  )}
                </div>
              </div>
            )}
          </section>

          <section className={cardCls}>
            <div className="flex items-center gap-2 mb-3.5">
              <span className={stepBadgeCls}>4</span>
              <Sliders size={15} className="text-[#6b7280]" />
              <h2 className="text-[15px] font-semibold text-[#111827]">Training Configuration</h2>
            </div>

            <div className="grid grid-cols-2 gap-2.5 mb-3.5">
              <div>
                <label className="block text-[11px] text-[#6b7280] mb-1">Epochs</label>
                <input
                  type="number"
                  min={1}
                  max={500}
                  value={epochs}
                  onChange={(e) => setEpochs(e.target.value)}
                  className={inputCls}
                />
              </div>
              <div>
                <label className="block text-[11px] text-[#6b7280] mb-1">Batch Size</label>
                <input
                  type="number"
                  min={1}
                  max={64}
                  value={batchSize}
                  onChange={(e) => setBatchSize(e.target.value)}
                  className={inputCls}
                />
              </div>
              <div>
                <label className="block text-[11px] text-[#6b7280] mb-1">Learning Rate</label>
                <input
                  type="number"
                  step="0.0001"
                  min={0.000001}
                  value={learningRate}
                  onChange={(e) => setLearningRate(e.target.value)}
                  className={inputCls}
                />
              </div>
              <div>
                <label className="block text-[11px] text-[#6b7280] mb-1">Validation Split</label>
                <input
                  type="number"
                  step="0.05"
                  min={0}
                  max={0.8}
                  value={valSplit}
                  onChange={(e) => setValSplit(e.target.value)}
                  className={inputCls}
                />
              </div>
            </div>

            <label className="inline-flex items-center gap-2 text-xs text-[#1f2937] mb-4 cursor-pointer">
              <input
                type="checkbox"
                checked={pretrained}
                onChange={(e) => setPretrained(e.target.checked)}
                className="accent-blue-500"
              />
              <span>Use pretrained backbone weights</span>
            </label>

            {startError && (
              <div className="mb-3 px-3 py-2 rounded-lg bg-red-500/15 border border-red-500/30 text-red-600 text-xs">
                {startError}
              </div>
            )}

            <div className="flex gap-2.5">
              <button
                type="button"
                onClick={handleStartTraining}
                disabled={starting || isRunActive || !inspect?.trainable}
                className="px-4 py-2 rounded-lg text-[13px] font-semibold inline-flex items-center gap-1.5 bg-gradient-to-b from-emerald-500 to-emerald-600 text-white border border-emerald-400/40 shadow-md shadow-emerald-600/30 hover:from-emerald-400 hover:to-emerald-500 disabled:opacity-45 disabled:cursor-not-allowed transition"
              >
                <Play size={14} /> {starting ? 'Starting...' : 'Start Training'}
              </button>

              {isRunActive && (
                <button
                  type="button"
                  onClick={handleStopTraining}
                  className="px-4 py-2 rounded-lg text-[13px] font-semibold inline-flex items-center gap-1.5 bg-gradient-to-b from-red-500 to-red-600 text-white border border-red-400/40 hover:from-red-400 hover:to-red-500 transition"
                >
                  <Square size={14} /> Stop
                </button>
              )}
            </div>
          </section>
        </div>

        {/* 5. Live Training Progress */}
        {runStatus && (
          <section className={cardCls}>
            <div className="flex items-center justify-between gap-2 mb-3">
              <div className="flex items-center gap-2">
                <Cpu size={16} className="text-[#0194e2]" />
                <h2 className="text-[15px] font-semibold text-[#111827]">
                  Training Progress ({runStatus.run_id})
                </h2>
              </div>
              <span
                className={`text-[11px] font-semibold px-2.5 py-0.5 rounded-full inline-flex items-center gap-1.5 ${
                  runStatus.status === 'completed'
                    ? 'bg-emerald-500/15 text-emerald-700'
                    : runStatus.status === 'failed'
                      ? 'bg-red-500/15 text-red-600'
                      : 'bg-[#0194e2]/10 text-[#0194e2]'
                }`}
              >
                {isRunActive && <span className="pulse-dot w-2 h-2 rounded-full bg-[#0194e2]" />}
                {runStatus.status.toUpperCase()}
              </span>
            </div>

            <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-[#6b7280] mb-2.5">
              <span>
                Model: <strong className="text-[#111827]">{runStatus.model_name}</strong>
              </span>
              <span>
                · Folder: <strong className="text-[#111827]">{runStatus.folder || '(root)'}</strong>
              </span>
              <span>
                · Epoch{' '}
                <strong className="text-[#111827]">
                  {runStatus.current_epoch} / {runStatus.epochs}
                </strong>{' '}
                ({progressPct}%)
              </span>
              {runStatus.stage && (
                <span>
                  · Stage: <strong className="text-[#0194e2]">{runStatus.stage}</strong>
                </span>
              )}
              {runStatus.total_steps && runStatus.total_steps > 0 && isRunActive ? (
                <span className="font-mono">
                  · Batch {runStatus.current_step ?? 0}/{runStatus.total_steps}
                </span>
              ) : null}
            </div>

            <div className="h-2.5 bg-[#f1f5f9] border border-[#e2e8f0] rounded-full overflow-hidden mb-4">
              <div
                style={{ width: `${progressPct}%` }}
                className={`h-full transition-all duration-300 ${
                  runStatus.status === 'completed'
                    ? 'bg-gradient-to-r from-emerald-600 to-emerald-400'
                    : 'bg-gradient-to-r from-[#0194e2] to-[#43c0e6]'
                }`}
              />
            </div>

            {runStatus.error && (
              <div className="mb-3.5 px-3 py-2 rounded-lg bg-red-500/15 border border-red-500/30 text-red-600 text-xs">
                Error: {runStatus.error}
              </div>
            )}

            {/* Live Loss & Metric Chart */}
            {canRenderCharts && runStatus.history.length > 0 && (
              <div className="mb-4 p-3.5 rounded-lg bg-[#f1f5f9] border border-[#e2e8f0]">
                <div className="text-[11px] font-semibold text-[#6b7280] mb-2">
                  Loss & {runStatus.primary_metric_name} Curve
                </div>
                <div className="h-48 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={runStatus.history}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="epoch" stroke="#64748b" fontSize={11} />
                      <YAxis stroke="#64748b" fontSize={11} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#131922',
                          borderColor: '#334155',
                          fontSize: 12,
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Line
                        type="monotone"
                        dataKey="train_loss"
                        name="Train Loss"
                        stroke="#58a6ff"
                        strokeWidth={2}
                        dot={{ r: 3 }}
                      />
                      <Line
                        type="monotone"
                        dataKey="val_loss"
                        name="Val Loss"
                        stroke="#f59e0b"
                        strokeWidth={2}
                        dot={{ r: 3 }}
                      />
                      <Line
                        type="monotone"
                        dataKey={runStatus.primary_metric_name}
                        name={runStatus.primary_metric_name}
                        stroke="#3fb950"
                        strokeWidth={2}
                        dot={{ r: 3 }}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {/* Live Training Output Console */}
            {runStatus.logs && runStatus.logs.length > 0 && (
              <div className="mb-4 rounded-lg border border-[#e2e8f0] bg-[#eef2f6] overflow-hidden">
                <div className="px-3 py-1.5 border-b border-[#e2e8f0] bg-white/95 flex items-center gap-1.5 text-[11px] font-semibold text-[#6b7280]">
                  <Terminal size={12} className="text-[#0194e2]" />
                  <span>Live Training Output ({runStatus.logs.length} lines)</span>
                </div>
                <pre
                  ref={logsContainerRef}
                  onScroll={handleLogsScroll}
                  className="m-0 px-3 py-2.5 max-h-56 overflow-y-auto font-mono text-[11px] leading-relaxed text-[#374151] whitespace-pre-wrap break-words"
                >
                  {runStatus.logs.join('\n')}
                </pre>
              </div>
            )}

            {runStatus.history.length > 0 && (
              <div className="overflow-x-auto bg-[#f1f5f9] border border-[#e2e8f0] rounded-lg">
                <table className="w-full border-collapse text-xs">
                  <thead>
                    <tr className="text-left border-b border-[#e2e8f0] text-[#6b7280]">
                      <th className="px-3 py-2">Epoch</th>
                      <th className="px-3 py-2">Train Loss</th>
                      <th className="px-3 py-2">Val Loss</th>
                      <th className="px-3 py-2">{runStatus.primary_metric_name}</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#e2e8f0]">
                    {runStatus.history.map((h) => (
                      <tr key={h.epoch} className="hover:bg-slate-100/70">
                        <td className="px-3 py-1.5 font-mono">{h.epoch}</td>
                        <td className="px-3 py-1.5 font-mono">{h.train_loss.toFixed(4)}</td>
                        <td className="px-3 py-1.5 font-mono">
                          {h.val_loss !== undefined ? h.val_loss.toFixed(4) : '-'}
                        </td>
                        <td className="px-3 py-1.5 font-mono text-emerald-700">
                          {(h.val_miou ?? h.val_map50 ?? 0).toFixed(4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        )}
      </div>
    </div>
  );
}
