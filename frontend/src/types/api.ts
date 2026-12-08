export type ModuleId =
  | "dashboard"
  | "dataset"
  | "architecture"
  | "training"
  | "performance"
  | "prediction"
  | "explainability"
  | "reports";

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  python_version: string;
  tensorflow_version: string;
  keras_version: string;
  numpy_version: string;
  gpu_available: boolean;
  database_ok: boolean;
  active_dataset_id: string | null;
  latest_experiment_id: string | null;
  timestamp: string;
}

export interface DatasetSplitCounts {
  total: number;
  cat: number;
  dog: number;
}

export interface DatasetOverview {
  dataset_id: string;
  version_number: number;
  manifest_hash: string;
  source_type: string;
  source_name: string;
  attribution: string;
  created_at: string;
  is_active: boolean;
  total_accepted: number;
  total_rejected: number;
  total_duplicates: number;
  cat_count: number;
  dog_count: number;
  class_balance_ratio: number;
  train_count: number;
  val_count: number;
  test_count: number;
  splits: Record<"train" | "val" | "test", DatasetSplitCounts>;
}

export interface DatasetImageItem {
  image_id: string;
  dataset_id: string;
  filename: string;
  label: string | null;
  label_index: number | null;
  split: string | null;
  sha256: string | null;
  width: number | null;
  height: number | null;
  file_size: number | null;
  status: string;
  reason: string;
}

export interface DatasetImagesResponse {
  dataset_id: string;
  total: number;
  page: number;
  page_size: number;
  items: DatasetImageItem[];
}

export interface DatasetSplitsResponse {
  dataset_id: string;
  manifest_hash: string;
  random_state: number;
  ratios: Record<string, number>;
  splits: Record<string, DatasetSplitCounts>;
  cross_split_hash_overlaps: number;
  leakage_free: boolean;
}

export interface DatasetValidationResponse {
  dataset_id: string;
  manifest_hash: string;
  valid: boolean;
  verified_files: number;
  missing_files: number;
  corrupted_or_modified_files: number;
  cross_split_hash_overlaps: number;
  issues: string[];
}

export interface LayerSpec {
  index: number;
  name: string;
  layer_type: string;
  input_shape: Array<number | null>;
  output_shape: Array<number | null>;
  params: number;
  trainable_params: number;
  activation: string | null;
  filters: number | null;
  kernel_size: number[] | null;
  strides: number[] | null;
  padding: string | null;
  pool_size: number[] | null;
  units: number | null;
  dropout_rate: number | null;
  description: string;
  math_formula: string;
}

export interface ModelArchitecture {
  model_name: string;
  framework: string;
  input_shape: number[];
  output_shape: number[];
  conv2d_layer_count: number;
  total_params: number;
  trainable_params: number;
  non_trainable_params: number;
  loss_function: string;
  optimizer: string;
  classification_threshold: number;
  class_mapping: Record<string, number>;
  output_interpretation: string;
  verified: boolean;
  layers: LayerSpec[];
  extra_notes: Record<string, unknown>;
}

export interface ConvolutionStep {
  out_row: number;
  out_col: number;
  patch: number[][];
  products: number[][];
  raw_sum: number;
  relu_value: number;
}

export interface ConvolutionSimulationResponse {
  padding: string;
  raw_feature_map: number[][];
  relu_feature_map: number[][];
  pooled_feature_map: number[][];
  steps: ConvolutionStep[];
}

export interface EpochMetrics {
  epoch: number;
  total_epochs: number;
  loss: number;
  accuracy: number;
  val_loss: number;
  val_accuracy: number;
  elapsed_seconds: number;
  eta_seconds: number | null;
}

export interface TrainingStatus {
  experiment_id: string | null;
  dataset_id: string | null;
  dataset_manifest_hash: string | null;
  status: string;
  current_epoch: number;
  total_epochs: number;
  best_epoch: number | null;
  latest_metrics: EpochMetrics | null;
  elapsed_seconds: number;
  eta_seconds: number | null;
  checkpoint_path: string | null;
  error_message: string;
  created_at: string | null;
  completed_at: string | null;
}

export interface TrainingTelemetryEvent {
  type?: string;
  experiment_id: string;
  current_epoch: number;
  total_epochs: number;
  training_loss: number | null;
  validation_loss: number | null;
  training_accuracy: number | null;
  validation_accuracy: number | null;
  elapsed_time: number;
  estimated_remaining_time: number | null;
  status: string;
  best_epoch?: number | null;
  history?: TrainingTelemetryEvent[];
  error?: string;
}

export interface ExperimentSummary {
  experiment_id: string;
  dataset_id: string;
  dataset_manifest_hash: string;
  status: string;
  hyperparameters: Record<string, unknown>;
  random_seed: number;
  current_epoch: number;
  total_epochs: number;
  best_epoch: number | null;
  val_metrics: Record<string, number>;
  test_metrics: Record<string, unknown>;
  checkpoint_path: string;
  duration_seconds: number;
  error_message: string;
  created_at: string;
  completed_at: string | null;
}

export interface DashboardOverview {
  dataset: {
    available: boolean;
    dataset_id: string | null;
    version_number: number | null;
    manifest_hash: string | null;
    total_images: number;
    cat_count: number;
    dog_count: number;
    train_count: number;
    val_count: number;
    test_count: number;
    rejected_count: number;
    duplicate_count: number;
  };
  model: {
    available: boolean;
    status: string;
    latest_experiment_id: string | null;
    parameter_count: number;
    conv_layers: number;
  };
  training: TrainingStatus;
  latest_test_metrics: {
    accuracy: number;
    precision: number;
    recall: number;
    f1_score: number;
    specificity: number;
    roc_auc: number;
    test_sample_count: number;
    confusion_matrix: number[][];
    evaluated_at: string;
  } | null;
  recent_experiments: ExperimentSummary[];
  system_health: {
    database_ok: boolean;
    backend_status: string;
  };
}

export interface CurvePoint {
  x: number;
  y: number;
  threshold: number;
}

export interface MisclassifiedSample {
  image_id: string;
  dataset_id: string;
  filename: string;
  actual_label: string;
  predicted_label: string;
  dog_probability: number;
  cat_probability: number;
  classification_error: string;
  image_url: string;
}

export interface EvaluationResponse {
  experiment_id: string;
  dataset_id: string;
  dataset_manifest_hash: string;
  evaluated_split: string;
  test_sample_count: number;
  threshold: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  specificity: number;
  roc_auc: number;
  confusion_matrix: number[][];
  roc_points: CurvePoint[];
  pr_points: CurvePoint[];
  classification_report: Record<string, Record<string, number> | number>;
  validation_summary: Record<string, number>;
  training_history: EpochMetrics[];
  misclassified: MisclassifiedSample[];
  evaluated_at: string;
}

export interface PredictionResponse {
  prediction_id: string;
  experiment_id: string;
  filename: string;
  predicted_class: "Cat" | "Dog";
  dog_probability: number;
  cat_probability: number;
  threshold: number;
  inference_ms: number;
  image_width: number;
  image_height: number;
  created_at: string;
}

export interface GradCamResponse {
  experiment_id: string;
  filename: string;
  target_class: "Cat" | "Dog";
  predicted_class: "Cat" | "Dog";
  dog_probability: number;
  cat_probability: number;
  threshold: number;
  target_layer: string;
  original_width: number;
  original_height: number;
  heatmap_min: number;
  heatmap_max: number;
  heatmap_mean: number;
  original_image_data_url: string;
  heatmap_data_url: string;
  overlay_data_url: string;
  disclaimer: string;
}

export interface FeatureMapItem {
  filter_index: number;
  min_activation: number;
  max_activation: number;
  mean_activation: number;
  data_url: string;
}

export interface FeatureMapsResponse {
  experiment_id: string;
  filename: string;
  layer_name: string;
  total_filters: number;
  spatial_height: number;
  spatial_width: number;
  layer_explanation: string;
  filters: FeatureMapItem[];
  selected_filter: FeatureMapItem | null;
}
