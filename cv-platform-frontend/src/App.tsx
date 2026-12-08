import { useEffect, useMemo, useState } from 'react';
import { InventoryFile, InventoryStats } from './types';
import {
  Folder,
  Database,
  Image as ImageIcon,
  Eye,
  FileText,
  Cpu,
  ChevronRight,
  CornerLeftUp,
  List,
  FolderTree,
  BarChart3,
  Search,
} from 'lucide-react';
import TrainPanel from './components/TrainPanel';
import RunsPanel from './components/RunsPanel';

type ActiveTab = 'datasets' | 'train' | 'runs';
type FilePreviewData =
  | { type: 'table'; columns: string[]; rows: string[][] }
  | { type: 'text'; text: string }
  | { type: 'binary'; size: number; message: string };

interface ChildFolderItem {
  folder: string;
  name: string;
  count: number;
  hasGt: boolean;
}

const PAGE_SIZE = 60;

function formatSourceLabel(source: string): string {
  const isNas = source.startsWith('nas:');
  const clean = source.replace(/^nas:/, '').replace(/\\/g, '/').replace(/\/+$/, '');
  const leaf = clean.split('/').filter(Boolean).pop() || clean || 'Dataset';
  return `${isNas ? 'TrueNAS' : 'Local'} · ${leaf}`;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('datasets');
  const [stats, setStats] = useState<InventoryStats | null>(null);
  const [files, setFiles] = useState<InventoryFile[]>([]);
  const [search, setSearch] = useState<string>('');
  const [currentFolder, setCurrentFolder] = useState<string>('');
  const [viewMode, setViewMode] = useState<'folders' | 'flat'>('folders');
  const [page, setPage] = useState<number>(1);
  const [trainFolder, setTrainFolder] = useState<string>('');
  const [selectedFile, setSelectedFile] = useState<InventoryFile | null>(null);
  const [filePreview, setFilePreview] = useState<FilePreviewData | null>(null);
  const [previewLoading, setPreviewLoading] = useState<boolean>(false);
  const [inspectMode, setInspectMode] = useState<'side' | 'overlay'>('side');
  const [overlayOpacity, setOverlayOpacity] = useState<number>(50);
  const [loading, setLoading] = useState<boolean>(true);
  const [rescanning, setRescanning] = useState<boolean>(false);
  const [showSourceInput, setShowSourceInput] = useState<boolean>(false);
  const [sourceInput, setSourceInput] = useState<string>('');
  const [fsOpen, setFsOpen] = useState<boolean>(false);
  const [fsCurrent, setFsCurrent] = useState<string>('');
  const [fsParent, setFsParent] = useState<string | null>(null);
  const [fsSelectable, setFsSelectable] = useState<boolean>(true);
  const [fsDirs, setFsDirs] = useState<{ name: string; path: string }[]>([]);
  const [fsLoading, setFsLoading] = useState<boolean>(false);
  const [fsError, setFsError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const fetchInventory = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch('/api/inventory');
      if (!res.ok) throw new Error(`HTTP error ${res.status}`);
      const data = await res.json();
      setStats({
        source: data.source,
        root: data.root,
        scanned_at: data.scanned_at,
        num_dirs: data.num_dirs,
        num_files: data.num_files,
        dirs: data.dirs || [],
      });
      const loadedFiles: InventoryFile[] = data.files || [];
      setFiles(loadedFiles);
      const firstRootFile = loadedFiles.find((f) => !(f.rel || '').includes('/')) || null;
      setSelectedFile(firstRootFile);
    } catch (err: any) {
      setError(err.message || 'Failed to connect to dataloader server.');
    } finally {
      setLoading(false);
    }
  };

  const handleRescan = async (customSource?: string) => {
    setRescanning(true);
    setError(null);
    try {
      const trimmed = typeof customSource === 'string' ? customSource.trim() : '';
      const init: RequestInit = trimmed
        ? {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ source: trimmed }),
          }
        : { method: 'POST' };
      const res = await fetch('/api/inventory/rescan', init);
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Rescan failed (HTTP ${res.status})`);
      }
      if (trimmed) {
        setCurrentFolder('');
        setTrainFolder('');
        setShowSourceInput(false);
      }
      await fetchInventory();
    } catch (err: any) {
      setError(err.message || 'Failed to rescan dataset source.');
    } finally {
      setRescanning(false);
    }
  };

  const loadFsFolder = async (path = '') => {
    setFsOpen(true);
    setFsLoading(true);
    setFsError(null);
    try {
      const qs = path ? `?path=${encodeURIComponent(path)}` : '';
      const res = await fetch(`/api/fs/list${qs}`);
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Failed to list directory (HTTP ${res.status})`);
      }
      const data = await res.json();
      setFsCurrent(data.current || '');
      setFsParent(data.parent ?? null);
      setFsSelectable(data.selectable !== false);
      setFsDirs(data.dirs || []);
    } catch (err: any) {
      setFsError(err.message || 'Failed to list directories.');
    } finally {
      setFsLoading(false);
    }
  };

  useEffect(() => {
    fetchInventory();
  }, []);

  useEffect(() => {
    setPage(1);
  }, [currentFolder, search, viewMode]);

  useEffect(() => {
    if (!selectedFile || selectedFile.kind === 'image') {
      setFilePreview(null);
      return;
    }
    const ext = (selectedFile.ext || '').toLowerCase().replace(/^\./, '');
    if (!['csv', 'tsv', 'json', 'txt', 'yaml', 'yml'].includes(ext)) {
      setFilePreview(null);
      return;
    }
    let active = true;
    setPreviewLoading(true);
    fetch(`/api/preview?path=${encodeURIComponent(selectedFile.path)}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!active) return;
        if (data && typeof data.type === 'string') {
          setFilePreview(data as FilePreviewData);
        } else {
          setFilePreview(null);
        }
      })
      .catch(() => {
        if (active) setFilePreview(null);
      })
      .finally(() => {
        if (active) setPreviewLoading(false);
      });
    return () => {
      active = false;
    };
  }, [selectedFile?.path, selectedFile?.kind, selectedFile?.ext]);

  const availableFolders = useMemo(() => {
    const set = new Set<string>();
    const rootClean = (stats?.root || '').replace(/\\/g, '/').replace(/\/+$/, '');
    for (const d of stats?.dirs || []) {
      let clean = d.replace(/\\/g, '/');
      if (rootClean && (clean === rootClean || clean.startsWith(`${rootClean}/`))) {
        clean = clean.slice(rootClean.length);
      }
      clean = clean.replace(/^\/+|\/+$/g, '');
      if (clean) set.add(clean);
    }
    for (const f of files) {
      if (f.folder) set.add(f.folder);
      const parts = (f.rel || '').split('/').filter(Boolean);
      for (let i = 1; i < parts.length; i++) {
        set.add(parts.slice(0, i).join('/'));
      }
    }
    return Array.from(set).sort();
  }, [stats, files]);

  const { childFolders, visibleFiles, totalSubtreeCount } = useMemo(() => {
    const prefix = currentFolder ? `${currentFolder}/` : '';
    const subtree: InventoryFile[] = [];
    const direct: InventoryFile[] = [];
    const subMap = new Map<string, ChildFolderItem>();

    for (const f of files) {
      const rel = f.rel || '';
      if (prefix && !rel.startsWith(prefix)) continue;
      subtree.push(f);

      const remainder = prefix ? rel.slice(prefix.length) : rel;
      const slashIdx = remainder.indexOf('/');
      if (slashIdx !== -1) {
        const childName = remainder.slice(0, slashIdx);
        const childPath = prefix ? `${prefix}${childName}` : childName;
        const existing = subMap.get(childPath);
        const fileHasGt = Boolean(f.has_groundtruth || f.is_gt || f.is_mask);
        if (existing) {
          existing.count += 1;
          if (fileHasGt) existing.hasGt = true;
        } else {
          subMap.set(childPath, {
            folder: childPath,
            name: childName,
            count: 1,
            hasGt: fileHasGt,
          });
        }
      } else {
        direct.push(f);
      }
    }

    const sortedFolders = Array.from(subMap.values()).sort((a, b) => {
      if (a.hasGt !== b.hasGt) return a.hasGt ? -1 : 1;
      if (b.count !== a.count) return b.count - a.count;
      return a.name.localeCompare(b.name);
    });

    const q = search.trim().toLowerCase();
    if (q) {
      const matched = subtree.filter(
        (f) => f.name.toLowerCase().includes(q) || (f.rel || '').toLowerCase().includes(q)
      );
      return { childFolders: [], visibleFiles: matched, totalSubtreeCount: subtree.length };
    }

    if (viewMode === 'flat') {
      return { childFolders: [], visibleFiles: subtree, totalSubtreeCount: subtree.length };
    }

    return { childFolders: sortedFolders, visibleFiles: direct, totalSubtreeCount: subtree.length };
  }, [files, currentFolder, search, viewMode]);

  const totalPages = Math.max(1, Math.ceil(visibleFiles.length / PAGE_SIZE));
  const pagedFiles = useMemo(() => {
    const start = (page - 1) * PAGE_SIZE;
    return visibleFiles.slice(start, start + PAGE_SIZE);
  }, [visibleFiles, page]);

  const breadcrumbs = useMemo(() => {
    if (!currentFolder) return [];
    const parts = currentFolder.split('/').filter(Boolean);
    return parts.map((name, i) => ({
      name,
      path: parts.slice(0, i + 1).join('/'),
    }));
  }, [currentFolder]);

  const goUpFolder = () => {
    if (!currentFolder) return;
    const parts = currentFolder.split('/').filter(Boolean);
    parts.pop();
    setCurrentFolder(parts.join('/'));
  };

  const handleTrainSelectedFolder = () => {
    const targetFolder =
      currentFolder ||
      selectedFile?.folder ||
      availableFolders[0] ||
      '';
    setTrainFolder(targetFolder);
    setActiveTab('train');
  };

  return (
    <div className="flex flex-col h-full bg-[#f5f7f9] text-[#111827]">
      {/* Top Navbar */}
      <header className="h-14 shrink-0 bg-gradient-to-b from-white to-[#f8fafc] border-b border-[#e2e8f0] px-4 flex items-center justify-between gap-3 shadow-md z-10">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-7 h-7 rounded-lg bg-[#0194e2]/10 border border-[#0194e2]/30 flex items-center justify-center shrink-0">
            <Database size={15} className="text-[#0194e2]" />
          </div>
          <span className="font-semibold text-sm tracking-tight text-[#111827] truncate">
            CV Platform
          </span>
          {stats && (
            <span
              title={stats.source}
              className="hidden md:inline-flex items-center gap-1.5 text-[11px] font-medium bg-[#f1f5f9] border border-[#e2e8f0] px-2.5 py-0.5 rounded-full text-[#374151] truncate max-w-xs"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 shrink-0" />
              {formatSourceLabel(stats.source)}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2.5 shrink-0">
          <nav className="flex items-center gap-1 bg-[#f1f5f9] border border-[#e2e8f0] rounded-lg p-1">
            {(
              [
                { id: 'datasets', label: 'Datasets', icon: Database },
                { id: 'train', label: 'Train', icon: Cpu },
                { id: 'runs', label: 'Runs', icon: BarChart3 },
              ] as const
            ).map(({ id, label, icon: Icon }) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setActiveTab(id)}
                  className={`px-3 py-1 rounded-md text-xs font-medium inline-flex items-center gap-1.5 transition ${
                    active
                      ? 'bg-[#0194e2] text-white shadow-sm shadow-[#0194e2]/25 font-semibold'
                      : 'text-[#6b7280] hover:text-[#1f2937] hover:bg-slate-100'
                  }`}
                >
                  <Icon size={13} />
                  {label}
                </button>
              );
            })}
          </nav>

          <button
            type="button"
            onClick={() => {
              setSourceInput((prev) => prev || stats?.source || '');
              setShowSourceInput((v) => !v);
            }}
            title="Switch to a different local folder or NAS path"
            className="px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 bg-slate-100 text-[#1f2937] border border-[#cbd5e1] hover:bg-slate-200 transition"
          >
            <Folder size={13} /> Change Source
          </button>

          <button
            type="button"
            onClick={() => handleRescan()}
            disabled={rescanning}
            title="Re-scan current dataset directory for newly added files"
            className="px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 bg-[#0194e2]/10 text-[#0194e2] border border-[#0194e2]/30 hover:bg-[#0077b6]/25 disabled:opacity-50 disabled:cursor-not-allowed transition"
          >
            <Database size={13} /> {rescanning ? 'Rescanning...' : 'Rescan'}
          </button>
        </div>
      </header>

      {showSourceInput && (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (sourceInput.trim()) handleRescan(sourceInput);
          }}
          className="shrink-0 bg-[#f8fafc] border-b border-[#e2e8f0] px-4 py-2 flex items-center gap-2"
        >
          <span className="text-xs text-[#6b7280] shrink-0">Dataset Path:</span>
          <input
            type="text"
            value={sourceInput}
            onChange={(e) => setSourceInput(e.target.value)}
            placeholder="e.g. ../datasets, C:\path\to\folder, or nas:/mnt/pool/dataset"
            className="flex-1 bg-[#f1f5f9] border border-[#cbd5e1] rounded-md px-3 py-1 text-xs text-[#111827] placeholder:text-[#6b7280] focus:outline-none focus:border-[#0194e2]"
          />
          <button
            type="button"
            onClick={() => loadFsFolder(sourceInput.startsWith('nas:') ? '' : sourceInput)}
            className="px-3 py-1 rounded-md text-xs font-medium bg-slate-100 text-[#1f2937] border border-[#cbd5e1] hover:bg-slate-200 transition inline-flex items-center gap-1.5"
          >
            <Folder size={12} /> Browse...
          </button>
          <button
            type="submit"
            disabled={rescanning || !sourceInput.trim()}
            className="px-3 py-1 rounded-md text-xs font-medium bg-[#0194e2] text-white hover:bg-[#0077b6] disabled:opacity-50 disabled:cursor-not-allowed transition"
          >
            {rescanning ? 'Scanning...' : 'Scan & Load'}
          </button>
          <button
            type="button"
            onClick={() => setShowSourceInput(false)}
            className="px-2.5 py-1 rounded-md text-xs text-[#6b7280] hover:text-[#1f2937] hover:bg-slate-100 transition"
          >
            Cancel
          </button>
        </form>
      )}

      {activeTab === 'train' ? (
        <TrainPanel
          folders={availableFolders}
          selectedFolder={trainFolder}
          onSelectFolder={setTrainFolder}
        />
      ) : activeTab === 'runs' ? (
        <RunsPanel />
      ) : (
        <div className="flex flex-1 overflow-hidden">
          {/* Left Sidebar */}
          <aside className="w-[390px] shrink-0 border-r border-[#e2e8f0] bg-white flex flex-col">
            <div className="p-3.5 border-b border-[#e2e8f0] flex flex-col gap-2.5 bg-white/95">
              <div className="flex items-center justify-between gap-2">
                <div className="text-xs font-medium text-[#6b7280]">
                  {loading ? 'Loading...' : `${totalSubtreeCount} files discovered`}
                </div>
                <button
                  type="button"
                  onClick={handleTrainSelectedFolder}
                  className="px-2.5 py-1 rounded-md text-[11px] font-semibold inline-flex items-center gap-1.5 bg-gradient-to-b from-emerald-500 to-emerald-600 text-white border border-emerald-400/40 shadow-sm shadow-emerald-600/30 hover:from-emerald-400 hover:to-emerald-500 transition"
                >
                  <Cpu size={12} /> Train This Folder
                </button>
              </div>

              <div className="flex gap-1.5">
                <div className="relative flex-1">
                  <Search
                    size={13}
                    className="text-[#6b7280] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
                  />
                  <input
                    type="text"
                    placeholder="Search files in current folder..."
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    className="w-full bg-[#f1f5f9] border border-[#cbd5e1] text-[#111827] placeholder-slate-500 pl-8 pr-3 py-1.5 rounded-lg text-xs focus:outline-none focus:border-[#0194e2] focus:ring-2 focus:ring-[#0194e2]/20 transition"
                  />
                </div>
                <button
                  type="button"
                  title={viewMode === 'folders' ? 'Switch to flat file list' : 'Switch to folder view'}
                  onClick={() => setViewMode((m) => (m === 'folders' ? 'flat' : 'folders'))}
                  className="px-2.5 rounded-lg bg-slate-100 border border-[#cbd5e1] text-[#1f2937] hover:bg-slate-200 inline-flex items-center gap-1 text-[11px] font-medium transition"
                >
                  {viewMode === 'folders' ? <FolderTree size={13} /> : <List size={13} />}
                  <span>{viewMode === 'folders' ? 'Tree' : 'Flat'}</span>
                </button>
              </div>

              {/* Breadcrumbs */}
              <div className="flex items-center flex-wrap gap-1 text-[11px] text-[#6b7280] bg-[#f1f5f9] border border-[#e2e8f0] rounded-md px-2.5 py-1.5">
                <button
                  type="button"
                  onClick={() => setCurrentFolder('')}
                  className={`hover:underline ${
                    currentFolder ? 'text-[#0194e2] font-medium' : 'text-[#111827] font-semibold'
                  }`}
                >
                  Root
                </button>
                {breadcrumbs.map((crumb, idx) => {
                  const isLast = idx === breadcrumbs.length - 1;
                  return (
                    <span key={crumb.path} className="inline-flex items-center gap-1">
                      <ChevronRight size={11} className="text-[#9ca3af]" />
                      <button
                        type="button"
                        onClick={() => setCurrentFolder(crumb.path)}
                        className={`hover:underline ${
                          isLast ? 'text-[#111827] font-semibold' : 'text-[#0194e2] font-medium'
                        }`}
                      >
                        {crumb.name}
                      </button>
                    </span>
                  );
                })}
              </div>
            </div>

            <div className="flex-1 overflow-y-auto divide-y divide-[#e2e8f0]">
              {error && (
                <div className="m-3 p-3 rounded-lg bg-red-500/10 border border-red-500/30 text-red-600 text-xs">
                  <div className="font-semibold">Error: {error}</div>
                  <div className="mt-1.5 text-[11px] text-[#6b7280]">
                    Make sure <code className="font-mono text-[#374151]">uvicorn api.app:app --port 8000</code> is running.
                  </div>
                </div>
              )}

              {currentFolder && !search && (
                <div
                  onClick={goUpFolder}
                  className="px-3.5 py-2.5 flex items-center gap-2 cursor-pointer text-[#0194e2] hover:bg-slate-100/80 text-xs font-medium transition"
                >
                  <CornerLeftUp size={14} />
                  <span>.. (Parent folder)</span>
                </div>
              )}

              {childFolders.map((sub) => (
                <div
                  key={sub.folder}
                  onClick={() => setCurrentFolder(sub.folder)}
                  className="px-3.5 py-2.5 flex items-center gap-2.5 cursor-pointer hover:bg-slate-100/80 transition"
                >
                  <Folder size={15} className="text-[#0194e2] shrink-0" />
                  <div className="flex-1 truncate text-[#1f2937] font-medium">{sub.name}</div>
                  {sub.hasGt && (
                    <span className="text-[10px] font-semibold bg-emerald-500/15 text-emerald-700 border border-emerald-500/30 px-1.5 py-0.5 rounded-full">
                      Has Masks
                    </span>
                  )}
                  <span className="text-[11px] font-mono text-[#6b7280] bg-[#f1f5f9] px-1.5 py-0.5 rounded-full">
                    {sub.count}
                  </span>
                  <ChevronRight size={13} className="text-[#9ca3af] shrink-0" />
                </div>
              ))}

              {pagedFiles.map((file) => {
                const isSelected = selectedFile?.path === file.path;
                return (
                  <div
                    key={file.path}
                    onClick={() => setSelectedFile(file)}
                    className={`px-3.5 py-2.5 flex items-center gap-2.5 cursor-pointer border-l-2 transition ${
                      isSelected
                        ? 'bg-[#0194e2]/10 border-[#0194e2]'
                        : 'border-transparent hover:bg-slate-100/70'
                    }`}
                  >
                    {file.kind === 'image' ? (
                      <ImageIcon size={15} className="text-[#0194e2] shrink-0" />
                    ) : file.kind === 'table' ? (
                      <FileText size={15} className="text-emerald-700 shrink-0" />
                    ) : (
                      <FileText size={15} className="text-[#6b7280] shrink-0" />
                    )}
                    <div className="flex-1 min-w-0">
                      <div className={`truncate ${isSelected ? 'text-[#0194e2] font-semibold' : 'text-[#1f2937]'}`}>
                        {file.name}
                      </div>
                      {(search || viewMode === 'flat') && (
                        <div className="text-[11px] text-[#6b7280] truncate">{file.rel}</div>
                      )}
                    </div>
                    {file.has_groundtruth ? (
                      <span
                        title="Paired with ground-truth mask"
                        className="text-[10px] font-semibold bg-emerald-500/15 text-emerald-700 border border-emerald-500/30 px-1.5 py-0.5 rounded-full shrink-0"
                      >
                        Has Mask
                      </span>
                    ) : file.is_mask || file.is_gt ? (
                      <span
                        title="Ground-truth mask file"
                        className="text-[10px] font-semibold bg-[#0194e2]/10 text-[#0194e2] border border-[#0194e2]/30 px-1.5 py-0.5 rounded-full shrink-0"
                      >
                        Mask
                      </span>
                    ) : null}
                  </div>
                );
              })}

              {!loading && !error && childFolders.length === 0 && pagedFiles.length === 0 && (
                <div className="p-8 text-center text-[#6b7280] text-xs">
                  No matching files in this folder.
                </div>
              )}
            </div>

            {totalPages > 1 && (
              <div className="px-3.5 py-2.5 border-t border-[#e2e8f0] bg-white flex items-center justify-between text-[11px] text-[#6b7280]">
                <button
                  type="button"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="px-2.5 py-1 rounded bg-slate-100 border border-[#cbd5e1] text-[#1f2937] hover:bg-slate-200 disabled:opacity-40 disabled:cursor-not-allowed transition"
                >
                  Prev
                </button>
                <span className="font-mono">
                  Page {page} / {totalPages} ({visibleFiles.length})
                </span>
                <button
                  type="button"
                  disabled={page >= totalPages}
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  className="px-2.5 py-1 rounded bg-slate-100 border border-[#cbd5e1] text-[#1f2937] hover:bg-slate-200 disabled:opacity-40 disabled:cursor-not-allowed transition"
                >
                  Next
                </button>
              </div>
            )}
          </aside>

          {/* Right Preview Panel */}
          <main className="flex-1 bg-[#f5f7f9] flex flex-col overflow-hidden">
            {selectedFile ? (
              <div className="flex flex-col h-full">
                <div className="px-5 py-3 bg-white border-b border-[#e2e8f0] flex items-center justify-between gap-3">
                  <div className="min-w-0">
                    <h3 className="text-sm font-semibold text-[#111827] truncate">{selectedFile.name}</h3>
                    <p className="text-[11px] font-mono text-[#6b7280] truncate">{selectedFile.path}</p>
                  </div>

                  <div className="flex items-center gap-3 shrink-0">
                    {selectedFile.has_groundtruth && (
                      <div className="flex gap-0.5 p-0.5 bg-[#f1f5f9] border border-[#cbd5e1] rounded-lg">
                        <button
                          onClick={() => setInspectMode('side')}
                          className={`px-2.5 py-1 rounded-md text-xs transition ${
                            inspectMode === 'side'
                              ? 'bg-[#0194e2] text-white font-semibold'
                              : 'text-[#6b7280] hover:text-[#1f2937]'
                          }`}
                        >
                          Side-by-Side
                        </button>
                        <button
                          onClick={() => setInspectMode('overlay')}
                          className={`px-2.5 py-1 rounded-md text-xs transition ${
                            inspectMode === 'overlay'
                              ? 'bg-[#0194e2] text-white font-semibold'
                              : 'text-[#6b7280] hover:text-[#1f2937]'
                          }`}
                        >
                          Overlay Blend
                        </button>
                      </div>
                    )}

                    <span className="text-[11px] font-mono text-[#6b7280] bg-[#f1f5f9] border border-[#e2e8f0] px-2.5 py-1 rounded-full">
                      Size: {(selectedFile.size / 1024).toFixed(1)} KB
                    </span>
                  </div>
                </div>

                <div
                  className={`flex-1 flex flex-col items-center p-6 overflow-auto ${
                    selectedFile.kind === 'image' ? 'justify-center' : 'justify-start'
                  }`}
                >
                  {selectedFile.kind === 'image' ? (
                    inspectMode === 'overlay' && (selectedFile.masks?.length || selectedFile.mask_path) ? (
                      <div className="flex flex-col items-center gap-4">
                        <div className="relative max-w-[560px] max-h-[560px] rounded-xl overflow-hidden border border-[#cbd5e1] shadow-2xl">
                          <img
                            src={`/api/raw?path=${encodeURIComponent(selectedFile.path)}`}
                            alt="Base"
                            className="block max-w-full max-h-[560px]"
                          />
                          <img
                            src={`/api/raw?path=${encodeURIComponent(
                              selectedFile.masks?.[0]?.path || selectedFile.mask_path || ''
                            )}&colorize=1`}
                            alt="Overlay"
                            style={{ opacity: overlayOpacity / 100 }}
                            className="absolute inset-0 w-full h-full mix-blend-screen pointer-events-none"
                          />
                        </div>

                        <div className="flex items-center gap-3 text-xs text-[#6b7280] bg-white border border-[#e2e8f0] px-4 py-2 rounded-full shadow">
                          <span>Raw Frame</span>
                          <input
                            type="range"
                            min="0"
                            max="100"
                            value={overlayOpacity}
                            onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                            className="w-48 accent-blue-500"
                          />
                          <span>Mask Blend ({overlayOpacity}%)</span>
                        </div>
                      </div>
                    ) : (
                      <div className="flex gap-5 items-start flex-wrap justify-center">
                        <div className="bg-white border border-[#e2e8f0] rounded-xl p-3 shadow-xl text-center">
                          <div className="mb-2 text-xs font-medium text-[#6b7280]">Raw Image</div>
                          <img
                            src={`/api/raw?path=${encodeURIComponent(selectedFile.path)}${selectedFile.is_mask ? '&colorize=1' : ''}`}
                            alt={selectedFile.name}
                            className="block max-w-[480px] max-h-[480px] rounded-lg border border-[#e2e8f0]"
                          />
                        </div>

                        {selectedFile.masks && selectedFile.masks.length > 0 ? (
                          selectedFile.masks.map((mask, idx) => (
                            <div
                              key={mask.path}
                              className="bg-white border border-emerald-500/35 rounded-xl p-3 shadow-xl text-center"
                            >
                              <div className="mb-2 text-xs font-semibold text-emerald-700">
                                Ground Truth ({mask.label || `Mask ${idx + 1}`})
                              </div>
                              <img
                                src={`/api/raw?path=${encodeURIComponent(mask.path)}&colorize=1`}
                                alt={mask.name}
                                className="block max-w-[440px] max-h-[440px] rounded-lg border border-[#e2e8f0]"
                              />
                            </div>
                          ))
                        ) : selectedFile.mask_path ? (
                          <div className="bg-white border border-emerald-500/35 rounded-xl p-3 shadow-xl text-center">
                            <div className="mb-2 text-xs font-semibold text-emerald-700">Ground Truth Mask</div>
                            <img
                              src={`/api/raw?path=${encodeURIComponent(selectedFile.mask_path)}&colorize=1`}
                              alt="Mask Preview"
                              className="block max-w-[480px] max-h-[480px] rounded-lg border border-[#e2e8f0]"
                            />
                          </div>
                        ) : null}
                      </div>
                    )
                  ) : previewLoading ? (
                    <div className="text-[#6b7280] p-5">Loading file preview...</div>
                  ) : filePreview?.type === 'table' ? (
                    <div className="w-full overflow-x-auto bg-white border border-[#e2e8f0] rounded-xl shadow-xl">
                      <table className="w-full border-collapse text-xs">
                        <thead>
                          <tr className="text-left border-b border-[#e2e8f0] text-[#6b7280]">
                            {filePreview.columns.map((col, idx) => (
                              <th key={idx} className="px-3 py-2 font-semibold">
                                {col}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#e2e8f0]">
                          {filePreview.rows.map((row, rIdx) => (
                            <tr key={rIdx} className="hover:bg-slate-100/70">
                              {row.map((cell, cIdx) => (
                                <td key={cIdx} className="px-3 py-1.5 font-mono text-[#1f2937]">
                                  {cell}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : filePreview?.type === 'text' ? (
                    <pre className="w-full p-4 rounded-xl bg-white border border-[#e2e8f0] shadow-xl font-mono text-xs text-[#1f2937] whitespace-pre-wrap break-words">
                      {filePreview.text}
                    </pre>
                  ) : (
                    <div className="text-center text-[#6b7280] mt-12">
                      <Eye size={38} className="mx-auto mb-2.5 opacity-40" />
                      <p>Select an image to preview its content and paired ground truth.</p>
                    </div>
                  )}
                </div>
              </div>
            ) : (
              <div className="flex flex-1 flex-col items-center justify-center gap-2.5 text-[#6b7280]">
                <Folder size={38} className="opacity-35" />
                <div className="text-sm text-[#6b7280]">
                  Select a folder or file from the sidebar to preview
                </div>
              </div>
            )}
          </main>
        </div>
      )}

      {fsOpen && (
        <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="w-full max-w-xl bg-white border border-[#cbd5e1] rounded-xl shadow-2xl flex flex-col max-h-[80vh]">
            <div className="px-4 py-3 border-b border-[#e2e8f0] flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <Folder size={15} className="text-[#0194e2] shrink-0" />
                <span className="text-sm font-semibold text-[#111827]">Browse Server Folders</span>
              </div>
              <button
                type="button"
                onClick={() => setFsOpen(false)}
                className="text-xs text-[#6b7280] hover:text-[#1f2937] px-2 py-1 rounded hover:bg-slate-100"
              >
                Close
              </button>
            </div>

            <div className="px-4 py-2 bg-[#f8fafc] border-b border-[#e2e8f0] flex items-center gap-2">
              <button
                type="button"
                disabled={!fsParent || fsLoading}
                onClick={() => fsParent && loadFsFolder(fsParent)}
                className="px-2.5 py-1 rounded text-xs bg-slate-100 text-[#1f2937] border border-[#cbd5e1] hover:bg-slate-200 disabled:opacity-40 disabled:cursor-not-allowed inline-flex items-center gap-1 shrink-0"
              >
                <CornerLeftUp size={12} /> Up
              </button>
              <span className="text-xs font-mono text-[#374151] truncate" title={fsCurrent}>
                {fsCurrent || '...'}
              </span>
            </div>

            <div className="flex-1 overflow-y-auto p-2 min-h-[220px]">
              {fsLoading ? (
                <div className="text-xs text-[#6b7280] p-4 text-center">Loading folders...</div>
              ) : fsError ? (
                <div className="text-xs text-red-600 p-4 text-center">{fsError}</div>
              ) : fsDirs.length === 0 ? (
                <div className="text-xs text-[#6b7280] p-4 text-center">No subfolders in this directory.</div>
              ) : (
                <div className="flex flex-col gap-0.5">
                  {fsDirs.map((d) => (
                    <button
                      key={d.path}
                      type="button"
                      onClick={() => loadFsFolder(d.path)}
                      className="w-full text-left px-3 py-1.5 rounded-md text-xs text-[#1f2937] hover:bg-slate-100 flex items-center gap-2 transition"
                    >
                      <Folder size={13} className="text-[#0194e2] shrink-0" />
                      <span className="truncate">{d.name}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <div className="px-4 py-3 border-t border-[#e2e8f0] flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => setFsOpen(false)}
                className="px-3 py-1.5 rounded-md text-xs text-[#374151] hover:bg-slate-100 transition"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={!fsSelectable || !fsCurrent || fsLoading}
                onClick={() => {
                  setSourceInput(fsCurrent);
                  setFsOpen(false);
                  handleRescan(fsCurrent);
                }}
                className="px-3 py-1.5 rounded-md text-xs font-medium bg-[#0194e2] text-white hover:bg-[#0077b6] disabled:opacity-50 disabled:cursor-not-allowed transition"
              >
                Select This Folder
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
