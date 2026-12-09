import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import App from '../App';

const mockInventoryResponse = {
  source: 'nas:/mnt/pool/datasets',
  root: '/mnt/pool/datasets',
  scanned_at: '2026-10-30T12:00:00Z',
  num_dirs: 2,
  num_files: 2,
  dirs: ['folder_a'],
  files: [
    {
      path: '/mnt/pool/datasets/img_001.png',
      rel: 'img_001.png',
      folder: '',
      name: 'img_001.png',
      ext: '.png',
      kind: 'image',
      size: 2048,
      has_groundtruth: true,
      mask_path: '/mnt/pool/datasets/img_001_mask.png',
    },
    {
      path: '/mnt/pool/datasets/telemetry.csv',
      rel: 'telemetry.csv',
      folder: '',
      name: 'telemetry.csv',
      ext: '.csv',
      kind: 'table',
      size: 1024,
      has_groundtruth: false,
    },
  ],
};

describe('React App (Viewer)', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('renders loading state initially', () => {
    // Mock fetch that doesn't resolve immediately
    globalThis.fetch = vi.fn().mockImplementation(() => new Promise(() => {}));

    render(<App />);
    expect(screen.getByText('Loading...')).toBeInTheDocument();
  });

  it('renders navbar and file items after successful fetch', async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => mockInventoryResponse,
    } as Response);

    render(<App />);

    // Wait for the files to appear in the DOM
    await waitFor(() => {
      expect(screen.getByText('2 files discovered')).toBeInTheDocument();
    });

    expect(screen.getByText('CV Platform')).toBeInTheDocument();
    expect(screen.getByText('TrueNAS · datasets')).toBeInTheDocument();
    // Use getAllByText for items that appear in both name and rel fields or preview title
    expect(screen.getAllByText(/img_001\.png/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText(/telemetry\.csv/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('Has Mask')).toBeInTheDocument();

    // Verify Side-by-Side and Overlay Blend buttons exist
    expect(screen.getByText('Side-by-Side')).toBeInTheDocument();
    expect(screen.getByText('Overlay Blend')).toBeInTheDocument();
  });

  it('switches between Side-by-Side and Overlay Blend modes', async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => mockInventoryResponse,
    } as Response);

    render(<App />);

    const overlayBtn = await screen.findByText('Overlay Blend');
    fireEvent.click(overlayBtn);

    // Verify slider and blend text appear in overlay mode
    await waitFor(() => {
      expect(screen.getByRole('slider')).toBeInTheDocument();
      expect(screen.getByText(/Mask Blend/i)).toBeInTheDocument();
    });
  });

  it('renders error message when backend connection fails', async () => {
    globalThis.fetch = vi.fn().mockRejectedValue(new Error('Failed to connect'));

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/Failed to connect/i)).toBeInTheDocument();
    });
  });
});

describe('CV Platform Train & Runs Flow', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  const mockModelsResponse = {
    models: [
      {
        name: 'deeplabv3',
        display_name: 'DeepLabV3 (ResNet-50)',
        task: 'segmentation',
        default_image_size: [512, 512],
        description: 'Semantic segmentation using torchvision DeepLabV3-ResNet50.',
      },
      {
        name: 'segformer',
        display_name: 'SegFormer (MiT-B0)',
        task: 'segmentation',
        default_image_size: [512, 512],
        description: 'Transformer-based semantic segmentation.',
      },
      {
        name: 'faster_rcnn',
        display_name: 'Faster R-CNN (ResNet-50 FPN)',
        task: 'detection',
        default_image_size: [640, 640],
        description: 'Two-stage object detection.',
      },
    ],
  };

  const mockInspectResponse = {
    folder: 'folder_a',
    total_files: 10,
    total_images: 5,
    paired_images: 5,
    pairing_rate: 1.0,
    annotation_type: 'masks',
    suggested_task: 'segmentation',
    classes: ['Floor', 'Rock'],
    trainable: true,
    sample_preview_paths: ['/mnt/data/img_001.png'],
    warning: null,
  };

  const mockRunStatusResponse = {
    run_id: 'run_abc123',
    status: 'completed',
    folder: 'folder_a',
    model_name: 'deeplabv3',
    task: 'segmentation',
    classes: ['Floor', 'Rock'],
    epochs: 10,
    current_epoch: 10,
    train_loss: 0.1234,
    val_loss: 0.2345,
    primary_metric_name: 'val_miou',
    primary_metric_value: 0.8765,
    best_metric: 0.8765,
    history: [{ epoch: 1, train_loss: 0.1234, val_loss: 0.2345, val_miou: 0.8765 }],
    mlflow_run_id: 'mlflow_999',
    checkpoint_path: 'checkpoints/run_abc123/best.pt',
    error: null,
    started_at: '2026-11-20T10:00:00Z',
    finished_at: '2026-11-20T10:01:00Z',
  };

  it('navigates to Train tab, loads models & folder classes, and starts training', async () => {
    const fetchMock = vi.fn().mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url.startsWith('/api/inventory')) {
        return { ok: true, json: async () => mockInventoryResponse } as Response;
      }
      if (url.startsWith('/api/models')) {
        return { ok: true, json: async () => mockModelsResponse } as Response;
      }
      if (url.startsWith('/api/dataset/inspect')) {
        return { ok: true, json: async () => mockInspectResponse } as Response;
      }
      if (url === '/api/train/start' && init?.method === 'POST') {
        return { ok: true, json: async () => mockRunStatusResponse } as Response;
      }
      if (url.startsWith('/api/train/run_abc123/status')) {
        return { ok: true, json: async () => mockRunStatusResponse } as Response;
      }
      return { ok: true, json: async () => ({}) } as Response;
    });
    globalThis.fetch = fetchMock;

    render(<App />);
    const trainThisFolderBtn = await screen.findByText('Train This Folder');
    fireEvent.click(trainThisFolderBtn);

    await waitFor(() => {
      expect(screen.getByText('DeepLabV3 (ResNet-50)')).toBeInTheDocument();
      expect(screen.getByText('SegFormer (MiT-B0)')).toBeInTheDocument();
      expect(screen.getByText('Faster R-CNN (ResNet-50 FPN)')).toBeInTheDocument();
      expect(screen.getByText('Floor')).toBeInTheDocument();
      expect(screen.getByText('Rock')).toBeInTheDocument();
    });

    const startBtn = screen.getByRole('button', { name: /Start Training/i });
    fireEvent.click(startBtn);

    await waitFor(() => {
      expect(screen.getByText(/Training Progress \(run_abc123\)/)).toBeInTheDocument();
      expect(screen.getByText('COMPLETED')).toBeInTheDocument();
    });

    const postCall = fetchMock.mock.calls.find(([u]) => u === '/api/train/start');
    expect(postCall).toBeDefined();
    const sentBody = JSON.parse((postCall![1] as RequestInit).body as string);
    expect(sentBody.folder).toBe('folder_a');
    expect(sentBody.model_name).toBe('deeplabv3');
    expect(sentBody.preprocess.classes_to_train).toEqual(['Floor', 'Rock']);
  });

  it('switches to Runs tab and displays MLflow/training runs', async () => {
    globalThis.fetch = vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url.startsWith('/api/inventory')) {
        return { ok: true, json: async () => mockInventoryResponse } as Response;
      }
      if (url.startsWith('/api/results/runs')) {
        return {
          ok: true,
          json: async () => ({
            mlflow_ui_url: 'http://localhost:5000',
            runs: [
              {
                run_id: 'run_abc123',
                mlflow_run_id: 'mlflow_999000',
                model_name: 'deeplabv3',
                folder: 'folder_a',
                task: 'segmentation',
                status: 'completed',
                epochs: 10,
                current_epoch: 10,
                train_loss: 0.1234,
                val_loss: 0.2345,
                primary_metric_name: 'val_miou',
                primary_metric_value: 0.8765,
                best_metric: 0.8765,
                classes: ['Floor', 'Rock'],
                started_at: '2026-11-20T10:00:00Z',
                checkpoint_path: 'checkpoints/run_abc123/best.pt',
              },
            ],
          }),
        } as Response;
      }
      return { ok: true, json: async () => ({}) } as Response;
    });

    render(<App />);
    const runsTabBtn = await screen.findByRole('button', { name: 'Runs' });
    fireEvent.click(runsTabBtn);

    await waitFor(() => {
      expect(screen.getByText('run_abc123')).toBeInTheDocument();
      expect(screen.getByText('deeplabv3')).toBeInTheDocument();
      expect(screen.getByText(/val_miou: 0\.8765/)).toBeInTheDocument();
      expect(screen.getByRole('button', { name: '.pt' })).toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'TorchScript' })).toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'ONNX' })).toBeInTheDocument();
    });
  });

  it('allows changing and scanning a new dataset source from the navbar', async () => {
    const fetchMock = vi.fn().mockImplementation(async (url: string, init?: RequestInit) => {
      if (url === '/api/inventory') {
        return { ok: true, json: async () => mockInventoryResponse } as Response;
      }
      if (url === '/api/inventory/rescan' && init?.method === 'POST') {
        return { ok: true, json: async () => ({ status: 'ok' }) } as Response;
      }
      return { ok: true, json: async () => ({}) } as Response;
    });
    globalThis.fetch = fetchMock;

    render(<App />);
    const changeBtn = await screen.findByRole('button', { name: /Change Source/i });
    fireEvent.click(changeBtn);

    const input = screen.getByPlaceholderText(/C:\\path\\to\\folder/i);
    fireEvent.change(input, { target: { value: '../datasets' } });

    const scanBtn = screen.getByRole('button', { name: /Scan & Load/i });
    fireEvent.click(scanBtn);

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/inventory/rescan',
        expect.objectContaining({
          method: 'POST',
          body: JSON.stringify({ source: '../datasets' }),
        }),
      );
    });
  });

  it('browses server folders and selects one to scan', async () => {
    const fetchMock = vi.fn().mockImplementation(async (url: string, init?: RequestInit) => {
      if (url === '/api/inventory') {
        return { ok: true, json: async () => mockInventoryResponse } as Response;
      }
      if (url.startsWith('/api/fs/list')) {
        return {
          ok: true,
          json: async () => ({
            current: 'C:/datasets/PennFudanPed',
            parent: 'C:/datasets',
            selectable: true,
            dirs: [{ name: 'images', path: 'C:/datasets/PennFudanPed/images' }],
          }),
        } as Response;
      }
      if (url === '/api/inventory/rescan' && init?.method === 'POST') {
        return { ok: true, json: async () => ({ status: 'ok' }) } as Response;
      }
      return { ok: true, json: async () => ({}) } as Response;
    });
    globalThis.fetch = fetchMock;

    render(<App />);
    fireEvent.click(await screen.findByRole('button', { name: /Change Source/i }));
    fireEvent.click(screen.getByRole('button', { name: /Browse\.\.\./i }));

    await waitFor(() => {
      expect(screen.getByText('Browse Server Folders')).toBeInTheDocument();
      expect(screen.getByText('C:/datasets/PennFudanPed')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: /Select This Folder/i }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/inventory/rescan',
        expect.objectContaining({
          method: 'POST',
          body: JSON.stringify({ source: 'C:/datasets/PennFudanPed' }),
        }),
      );
    });
  });
});

