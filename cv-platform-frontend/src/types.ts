export interface MaskItem {
  path: string;
  name: string;
  label: string;
  folder: string;
}

export interface InventoryFile {
  path: string;
  rel: string;
  folder: string;
  name: string;
  ext: string;
  kind: string;
  size: number;
  is_mask?: boolean;
  is_exr?: boolean;
  is_gt?: boolean;
  has_groundtruth?: boolean;
  mask_path?: string;
  masks?: MaskItem[];
}

export interface InventoryStats {
  source: string;
  root: string;
  scanned_at: string;
  num_dirs: number;
  num_files: number;
  dirs: string[];
}

export interface FolderSummary {
  folder: string;
  name: string;
  count: number;
  direct_gt: number;
  has_gt: boolean;
}

export interface DatasetInspectResult {
  folder: string;
  total_files: number;
  total_images: number;
  paired_images: number;
  pairing_rate: number;
  annotation_type: 'masks' | 'json_boxes' | 'none';
  suggested_task: 'segmentation' | 'detection' | 'unlabeled';
  classes: string[];
  trainable: boolean;
  sample_preview_paths: string[];
  warning: string | null;
}

export interface ModelSpec {
  name: 'deeplabv3' | 'segformer' | 'faster_rcnn' | string;
  display_name: string;
  task: 'segmentation' | 'detection' | string;
  default_image_size: [number, number];
  description: string;
}

export interface PreprocessPreviewResult {
  sample_name: string;
  sample_index: number;
  total_samples: number;
  image_base64: string;
  tensor_shape: number[];
  tensor_dtype: string;
  target_summary: {
    type: string;
    shape?: number[];
    num_boxes?: number;
    classes_present?: string[];
  };
}

export interface TrainStartPayload {
  folder: string;
  model_name: string;
  preprocess: {
    image_size: [number, number];
    tensor_dtype: string;
    classes_to_train: string[];
  };
  training: {
    epochs: number;
    batch_size: number;
    learning_rate: number;
    val_split: number;
    pretrained: boolean;
  };
}

export interface TrainEpochMetric {
  epoch: number;
  train_loss: number;
  val_loss?: number;
  val_miou?: number;
  val_pixel_acc?: number;
  val_map50?: number;
}

export interface TrainRunStatus {
  run_id: string;
  status: 'queued' | 'running' | 'completed' | 'stopped' | 'failed';
  stage?: string;
  folder: string;
  model_name: string;
  task: string;
  classes: string[];
  epochs: number;
  current_epoch: number;
  current_step?: number;
  total_steps?: number;
  train_loss: number | null;
  val_loss: number | null;
  primary_metric_name: string;
  primary_metric_value: number | null;
  best_metric: number | null;
  history: TrainEpochMetric[];
  logs?: string[];
  mlflow_run_id: string | null;
  mlflow_warning?: string | null;
  checkpoint_path: string | null;
  error: string | null;
  started_at: string;
  finished_at: string | null;
}

export interface ResultRunItem {
  run_id: string;
  mlflow_run_id: string | null;
  model_name: string;
  folder: string;
  task: string;
  status: string;
  epochs: number | string;
  current_epoch: number | string;
  train_loss: number | null;
  val_loss: number | null;
  primary_metric_name: string | null;
  primary_metric_value: number | null;
  best_metric: number | null;
  classes: string[];
  started_at: string;
  checkpoint_path: string | null;
}
