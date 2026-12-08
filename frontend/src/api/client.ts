import type {
  ConvolutionSimulationResponse,
  DashboardOverview,
  DatasetImagesResponse,
  DatasetOverview,
  DatasetSplitsResponse,
  DatasetValidationResponse,
  EvaluationResponse,
  ExperimentSummary,
  FeatureMapsResponse,
  GradCamResponse,
  HealthResponse,
  ModelArchitecture,
  PredictionResponse,
  TrainingStatus,
} from "@/types/api";

const API_BASE = import.meta.env.VITE_API_BASE ?? "";

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      detail = errBody.detail || errBody.error || detail;
    } catch {
      // ignore non-json error bodies
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export const api = {
  getHealth: () => requestJson<HealthResponse>("/api/health"),
  getDashboardOverview: () => requestJson<DashboardOverview>("/api/dashboard/overview"),

  // Dataset
  uploadDatasetZip: (file: File, attribution = "") => {
    const form = new FormData();
    form.append("file", file);
    form.append("attribution", attribution);
    return requestJson<DatasetOverview>("/api/dataset/upload", { method: "POST", body: form });
  },
  importDatasetDirectory: (directoryPath: string, datasetName?: string, attribution = "") =>
    requestJson<DatasetOverview>("/api/dataset/import-directory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ directory_path: directoryPath, dataset_name: datasetName || null, attribution }),
    }),
  listDatasetVersions: () => requestJson<{ datasets: DatasetOverview[] }>("/api/dataset/versions"),
  getDatasetOverview: (datasetId?: string) =>
    requestJson<DatasetOverview>(`/api/dataset/overview${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ""}`),
  getDatasetImages: (params: {
    datasetId?: string;
    split?: string;
    label?: string;
    status?: string;
    page?: number;
    pageSize?: number;
  }) => {
    const q = new URLSearchParams();
    if (params.datasetId) q.set("dataset_id", params.datasetId);
    if (params.split) q.set("split", params.split);
    if (params.label) q.set("label", params.label);
    if (params.status) q.set("status", params.status);
    q.set("page", String(params.page ?? 1));
    q.set("page_size", String(params.pageSize ?? 24));
    return requestJson<DatasetImagesResponse>(`/api/dataset/images?${q.toString()}`);
  },
  datasetImageFileUrl: (datasetId: string, imageId: string) =>
    `${API_BASE}/api/dataset/images/${encodeURIComponent(datasetId)}/${encodeURIComponent(imageId)}/file`,
  getDatasetSplits: (datasetId?: string) =>
    requestJson<DatasetSplitsResponse>(`/api/dataset/splits${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ""}`),
  validateDataset: (datasetId?: string) =>
    requestJson<DatasetValidationResponse>(`/api/dataset/validate${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ""}`, {
      method: "POST",
    }),
  manifestDownloadUrl: (datasetId?: string) =>
    `${API_BASE}/api/dataset/manifest?download=true${datasetId ? `&dataset_id=${encodeURIComponent(datasetId)}` : ""}`,

  // Model & Simulator
  getArchitecture: () => requestJson<ModelArchitecture>("/api/model/architecture"),
  simulateConvolution: (payload: {
    input_matrix: number[][];
    kernel: number[][];
    padding: "valid" | "same";
    apply_relu: boolean;
    apply_max_pool: boolean;
  }) =>
    requestJson<ConvolutionSimulationResponse>("/api/model/simulate-convolution", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  // Training & Experiments
  startTraining: (payload: {
    dataset_id?: string | null;
    epochs: number;
    batch_size: number;
    learning_rate: number;
    early_stopping_patience: number;
    random_seed: number;
    data_augmentation: boolean;
  }) =>
    requestJson<TrainingStatus>("/api/train/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  stopTraining: () => requestJson<TrainingStatus>("/api/train/stop", { method: "POST" }),
  getTrainingStatus: (experimentId?: string) =>
    requestJson<TrainingStatus>(`/api/train/status${experimentId ? `?experiment_id=${encodeURIComponent(experimentId)}` : ""}`),
  listExperiments: () => requestJson<{ experiments: ExperimentSummary[] }>("/api/experiments"),

  // Evaluation
  evaluateModel: (experimentId?: string, force = false) => {
    const q = new URLSearchParams();
    if (experimentId) q.set("experiment_id", experimentId);
    if (force) q.set("force", "true");
    const qs = q.toString();
    return requestJson<EvaluationResponse>(`/api/evaluate${qs ? `?${qs}` : ""}`);
  },

  // Live Classification
  predictImage: (file: File, experimentId?: string) => {
    const form = new FormData();
    form.append("file", file);
    if (experimentId) form.append("experiment_id", experimentId);
    return requestJson<PredictionResponse>("/api/predict", { method: "POST", body: form });
  },
  getPredictionHistory: () => requestJson<{ items: PredictionResponse[] }>("/api/predict/history"),

  // Explainability
  generateGradCam: (file: File, targetClass?: "Cat" | "Dog", experimentId?: string) => {
    const form = new FormData();
    form.append("file", file);
    if (targetClass) form.append("target_class", targetClass);
    if (experimentId) form.append("experiment_id", experimentId);
    return requestJson<GradCamResponse>("/api/explain/gradcam", { method: "POST", body: form });
  },
  extractFeatureMaps: (params: {
    file: File;
    layerName: string;
    startFilter?: number;
    limit?: number;
    selectedFilterIndex?: number;
    experimentId?: string;
  }) => {
    const form = new FormData();
    form.append("file", params.file);
    form.append("layer_name", params.layerName);
    form.append("start_filter", String(params.startFilter ?? 0));
    form.append("limit", String(params.limit ?? 16));
    if (params.selectedFilterIndex !== undefined) {
      form.append("selected_filter_index", String(params.selectedFilterIndex));
    }
    if (params.experimentId) form.append("experiment_id", params.experimentId);
    return requestJson<FeatureMapsResponse>("/api/explain/feature-maps", { method: "POST", body: form });
  },

  // Reports
  reportPdfUrl: (experimentId?: string) =>
    `${API_BASE}/api/reports/pdf${experimentId ? `?experiment_id=${encodeURIComponent(experimentId)}` : ""}`,
  reportCsvUrl: (experimentId?: string) =>
    `${API_BASE}/api/reports/csv${experimentId ? `?experiment_id=${encodeURIComponent(experimentId)}` : ""}`,
  reportJsonUrl: (experimentId?: string) =>
    `${API_BASE}/api/reports/json${experimentId ? `?experiment_id=${encodeURIComponent(experimentId)}` : ""}`,
};

export function trainingWebSocketUrl(experimentId: string): string {
  const explicitWs = import.meta.env.VITE_WS_BASE as string | undefined;
  if (explicitWs) {
    return `${explicitWs}/ws/training/${encodeURIComponent(experimentId)}`;
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/training/${encodeURIComponent(experimentId)}`;
}
