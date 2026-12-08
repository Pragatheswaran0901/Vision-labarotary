import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "@/App";

const mockHealth = {
  status: "healthy",
  service: "Vision AI Laboratory",
  version: "1.0.0",
  python_version: "3.11.9",
  tensorflow_version: "2.18.0",
  keras_version: "3.16.0",
  numpy_version: "2.0.2",
  gpu_available: false,
  database_ok: true,
  active_dataset_id: null,
  latest_experiment_id: null,
  timestamp: "2026-12-08T00:00:00Z",
};

const mockOverview = {
  dataset: {
    available: false,
    dataset_id: null,
    version_number: null,
    manifest_hash: null,
    total_images: 0,
    cat_count: 0,
    dog_count: 0,
    train_count: 0,
    val_count: 0,
    test_count: 0,
    rejected_count: 0,
    duplicate_count: 0,
  },
  model: {
    available: false,
    status: "untrained",
    latest_experiment_id: null,
    parameter_count: 4287809,
    conv_layers: 3,
  },
  training: {
    experiment_id: null,
    dataset_id: null,
    dataset_manifest_hash: null,
    status: "idle",
    current_epoch: 0,
    total_epochs: 0,
    best_epoch: null,
    latest_metrics: null,
    elapsed_seconds: 0,
    eta_seconds: null,
    checkpoint_path: null,
    error_message: "",
    created_at: null,
    completed_at: null,
  },
  latest_test_metrics: null,
  recent_experiments: [],
  system_health: {
    database_ok: true,
    backend_status: "healthy",
  },
};

describe("Vision AI Laboratory Frontend", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/health")) {
          return new Response(JSON.stringify(mockHealth), { status: 200 });
        }
        if (url.includes("/api/dashboard/overview")) {
          return new Response(JSON.stringify(mockOverview), { status: 200 });
        }
        if (url.includes("/api/dataset/versions")) {
          return new Response(JSON.stringify({ datasets: [] }), { status: 200 });
        }
        if (url.includes("/api/experiments")) {
          return new Response(JSON.stringify({ experiments: [] }), { status: 200 });
        }
        return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
      })
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders all 8 navigation modules, empty dashboard state, and Math Handbook modal", async () => {
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText("4,287,809")).toBeInTheDocument();
    });

    for (const label of [
      "Executive Dashboard",
      "Dataset Management",
      "CNN Architecture",
      "Training Center",
      "Model Performance",
      "Live Classification",
      "Explainability",
      "Report Center",
    ]) {
      expect(screen.getByRole("button", { name: label })).toBeInTheDocument();
    }

    fireEvent.click(screen.getByRole("button", { name: "CNN Math Handbook" }));
    expect(screen.getByText("CNN Mathematical Learning Handbook")).toBeInTheDocument();
    expect(screen.getByText(/19 foundational topics/i)).toBeInTheDocument();
  });
});
