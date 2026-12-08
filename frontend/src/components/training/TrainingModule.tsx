import React, { useEffect, useRef, useState } from "react";
import { Activity, Play, Square, Wifi, WifiOff } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, trainingWebSocketUrl } from "@/api/client";
import {
  Badge,
  Button,
  EmptyState,
  ErrorBanner,
  Panel,
  PanelHeader,
  StatCard,
} from "@/components/ui/Primitives";
import { formatDuration, formatFixed, formatPct } from "@/lib/utils";
import type {
  DatasetOverview,
  EpochMetrics,
  ExperimentSummary,
  TrainingStatus,
  TrainingTelemetryEvent,
} from "@/types/api";

export function TrainingModule({
  onTrainingStateChange,
  onWsStatusChange,
  notify,
}: {
  onTrainingStateChange: () => void;
  onWsStatusChange: (connected: boolean) => void;
  notify: (tone: "success" | "error" | "info", message: string) => void;
}) {
  const [datasets, setDatasets] = useState<DatasetOverview[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>("");
  const [epochs, setEpochs] = useState(10);
  const [batchSize, setBatchSize] = useState(16);
  const [learningRate, setLearningRate] = useState(0.001);
  const [patience, setPatience] = useState(4);
  const [seed, setSeed] = useState(42);
  const [augmentation, setAugmentation] = useState(true);

  const [status, setStatus] = useState<TrainingStatus | null>(null);
  const [chartData, setChartData] = useState<EpochMetrics[]>([]);
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [wsConnected, setWsConnected] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimer = useRef<number | null>(null);
  const activeWsExpRef = useRef<string | null>(null);
  const terminalStateRef = useRef<boolean>(false);

  const loadInitial = async () => {
    try {
      const [dsRes, stRes, expRes] = await Promise.all([
        api.listDatasetVersions(),
        api.getTrainingStatus(),
        api.listExperiments(),
      ]);
      setDatasets(dsRes.datasets);
      if (!selectedDatasetId && dsRes.datasets[0]) {
        setSelectedDatasetId(dsRes.datasets[0].dataset_id);
      }
      setStatus(stRes);
      setExperiments(expRes.experiments);
      if (stRes.experiment_id) {
        connectWebSocket(stRes.experiment_id);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load training state.");
    }
  };

  const connectWebSocket = (experimentId: string) => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (reconnectTimer.current) {
      window.clearTimeout(reconnectTimer.current);
      reconnectTimer.current = null;
    }

    activeWsExpRef.current = experimentId;
    terminalStateRef.current = false;
    const ws = new WebSocket(trainingWebSocketUrl(experimentId));
    wsRef.current = ws;

    ws.onopen = () => {
      setWsConnected(true);
      onWsStatusChange(true);
    };

    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data) as TrainingTelemetryEvent;
      if (msg.type === "snapshot") {
        if (msg.history && msg.history.length > 0) {
          setChartData(
            msg.history.map((h) => ({
              epoch: h.current_epoch,
              total_epochs: h.total_epochs,
              loss: h.training_loss ?? 0,
              val_loss: h.validation_loss ?? 0,
              accuracy: h.training_accuracy ?? 0,
              val_accuracy: h.validation_accuracy ?? 0,
              elapsed_seconds: h.elapsed_time,
              eta_seconds: h.estimated_remaining_time,
            }))
          );
        }
        setStatus((prev) =>
          prev
            ? {
                ...prev,
                experiment_id: msg.experiment_id,
                status: msg.status,
                current_epoch: msg.current_epoch,
                total_epochs: msg.total_epochs,
                elapsed_seconds: msg.elapsed_time,
                eta_seconds: msg.estimated_remaining_time,
              }
            : prev
        );
        return;
      }

      if (msg.type === "epoch_end") {
        const pt: EpochMetrics = {
          epoch: msg.current_epoch,
          total_epochs: msg.total_epochs,
          loss: msg.training_loss ?? 0,
          val_loss: msg.validation_loss ?? 0,
          accuracy: msg.training_accuracy ?? 0,
          val_accuracy: msg.validation_accuracy ?? 0,
          elapsed_seconds: msg.elapsed_time,
          eta_seconds: msg.estimated_remaining_time,
        };
        setChartData((prev) => {
          const filtered = prev.filter((p) => p.epoch !== pt.epoch);
          return [...filtered, pt].sort((a, b) => a.epoch - b.epoch);
        });
        setStatus((prev) =>
          prev
            ? {
                ...prev,
                status: msg.status,
                current_epoch: msg.current_epoch,
                total_epochs: msg.total_epochs,
                latest_metrics: pt,
                elapsed_seconds: msg.elapsed_time,
                eta_seconds: msg.estimated_remaining_time,
              }
            : prev
        );
      }

      if (msg.type === "training_finished" || msg.type === "training_failed") {
        terminalStateRef.current = true;
        setStatus((prev) =>
          prev
            ? {
                ...prev,
                status: msg.status,
                current_epoch: msg.current_epoch,
                elapsed_seconds: msg.elapsed_time,
                eta_seconds: 0,
                error_message: msg.error ?? "",
              }
            : prev
        );
        void api.listExperiments().then((r) => setExperiments(r.experiments));
        onTrainingStateChange();
        notify(
          msg.status === "failed" ? "error" : "success",
          `Experiment ${msg.experiment_id} ${msg.status}.`
        );
      }
    };

    ws.onclose = () => {
      setWsConnected(false);
      onWsStatusChange(false);
      if (!terminalStateRef.current && activeWsExpRef.current === experimentId) {
        reconnectTimer.current = window.setTimeout(() => {
          if (!terminalStateRef.current && activeWsExpRef.current === experimentId) {
            connectWebSocket(experimentId);
          }
        }, 2500);
      }
    };
  };

  useEffect(() => {
    void loadInitial();
    return () => {
      wsRef.current?.close();
      if (reconnectTimer.current) window.clearTimeout(reconnectTimer.current);
      onWsStatusChange(false);
    };
  }, []);

  const handleStart = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setSubmitting(true);
    setChartData([]);
    try {
      const started = await api.startTraining({
        dataset_id: selectedDatasetId || null,
        epochs,
        batch_size: batchSize,
        learning_rate: learningRate,
        early_stopping_patience: patience,
        random_seed: seed,
        data_augmentation: augmentation,
      });
      setStatus(started);
      if (started.experiment_id) {
        connectWebSocket(started.experiment_id);
      }
      onTrainingStateChange();
      notify("info", `Started training experiment ${started.experiment_id}`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to start training.";
      setErrorMsg(msg);
      notify("error", msg);
    } finally {
      setSubmitting(false);
    }
  };

  const handleStop = async () => {
    try {
      const res = await api.stopTraining();
      setStatus(res);
      notify("info", "Stop signal sent; finishing current batch/epoch safely.");
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Stop failed.");
    }
  };

  const isRunning = status?.status === "running" || status?.status === "stopping";
  const latest = chartData[chartData.length - 1] ?? status?.latest_metrics ?? null;

  return (
    <div className="space-y-6">
      {errorMsg && <ErrorBanner message={errorMsg} />}

      {/* Hyperparameter Configuration */}
      <Panel>
        <PanelHeader
          title="CNN Training Configuration"
          subtitle="Training-only augmentation; validation and test sets remain unaugmented."
          action={
            <Badge tone={wsConnected ? "emerald" : "slate"}>
              {wsConnected ? <Wifi className="h-3.5 w-3.5" /> : <WifiOff className="h-3.5 w-3.5" />}
              WebSocket: {wsConnected ? "Streaming" : "Disconnected"}
            </Badge>
          }
        />

        {datasets.length === 0 ? (
          <EmptyState
            icon={<Activity className="h-5 w-5" />}
            title="Dataset Required Before Training"
            description="Upload or import a Cat/Dog dataset in Dataset Management first."
          />
        ) : (
          <form onSubmit={handleStart} className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <label className="text-xs text-slate-300">
              Dataset Version
              <select
                value={selectedDatasetId}
                onChange={(e) => setSelectedDatasetId(e.target.value)}
                disabled={isRunning}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-100"
              >
                {datasets.map((d) => (
                  <option key={d.dataset_id} value={d.dataset_id}>
                    v{d.version_number} · {d.source_name} ({d.train_count} train)
                  </option>
                ))}
              </select>
            </label>

            <label className="text-xs text-slate-300">
              Epochs
              <input
                type="number"
                min={1}
                max={200}
                value={epochs}
                disabled={isRunning}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-sm text-slate-100"
              />
            </label>

            <label className="text-xs text-slate-300">
              Batch Size
              <input
                type="number"
                min={1}
                max={128}
                value={batchSize}
                disabled={isRunning}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-sm text-slate-100"
              />
            </label>

            <label className="text-xs text-slate-300">
              Learning Rate (Adam)
              <input
                type="number"
                step="0.0001"
                min={0.00001}
                max={0.1}
                value={learningRate}
                disabled={isRunning}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-sm text-slate-100"
              />
            </label>

            <label className="text-xs text-slate-300">
              Early Stopping Patience
              <input
                type="number"
                min={1}
                max={50}
                value={patience}
                disabled={isRunning}
                onChange={(e) => setPatience(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-sm text-slate-100"
              />
            </label>

            <label className="text-xs text-slate-300">
              Training Seed
              <input
                type="number"
                min={0}
                value={seed}
                disabled={isRunning}
                onChange={(e) => setSeed(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-sm text-slate-100"
              />
            </label>

            <label className="flex items-center gap-2.5 pt-5 text-sm text-slate-200">
              <input
                type="checkbox"
                checked={augmentation}
                disabled={isRunning}
                onChange={(e) => setAugmentation(e.target.checked)}
                className="h-4 w-4 rounded border-slate-700 bg-slate-900"
              />
              Train-Only Data Augmentation
            </label>

            <div className="flex items-end gap-2">
              <Button type="submit" disabled={isRunning || submitting} className="flex-1">
                <Play className="h-4 w-4" />
                Start Training
              </Button>
              <Button type="button" variant="danger" disabled={!isRunning} onClick={handleStop}>
                <Square className="h-4 w-4" />
                Stop
              </Button>
            </div>
          </form>
        )}
      </Panel>

      {/* Live Telemetry KPIs */}
      {status && status.status !== "idle" && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <StatCard
            label="Epoch Progress"
            value={`${status.current_epoch} / ${status.total_epochs}`}
            hint={`Status: ${status.status}`}
            accent="cyan"
          />
          <StatCard
            label="Train / Val Loss"
            value={latest ? `${formatFixed(latest.loss, 3)} / ${formatFixed(latest.val_loss, 3)}` : "—"}
            hint="Binary Cross-Entropy"
            accent="rose"
          />
          <StatCard
            label="Train / Val Accuracy"
            value={latest ? `${formatPct(latest.accuracy, 1)} / ${formatPct(latest.val_accuracy, 1)}` : "—"}
            hint={`Best Epoch: ${status.best_epoch ?? "—"}`}
            accent="emerald"
          />
          <StatCard
            label="Duration / ETA"
            value={formatDuration(status.elapsed_seconds)}
            hint={`ETA: ${formatDuration(status.eta_seconds)}`}
            accent="violet"
          />
        </div>
      )}

      {/* Real-time Loss & Accuracy Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Panel>
          <PanelHeader title="Training vs Validation Loss" subtitle="Real Keras callback telemetry" />
          <div className="h-64">
            {chartData.length === 0 ? (
              <div className="flex h-full items-center justify-center text-sm text-slate-500">
                Start training or select an experiment to view epoch loss curves.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={12} />
                  <YAxis stroke="#94a3b8" fontSize={12} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155" }}
                  />
                  <Legend />
                  <Line type="monotone" dataKey="loss" name="Train Loss" stroke="#22d3ee" strokeWidth={2} />
                  <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#f43f5e" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </Panel>

        <Panel>
          <PanelHeader title="Training vs Validation Accuracy" subtitle="Real Keras callback telemetry" />
          <div className="h-64">
            {chartData.length === 0 ? (
              <div className="flex h-full items-center justify-center text-sm text-slate-500">
                Start training or select an experiment to view epoch accuracy curves.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={12} />
                  <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={12} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155" }}
                  />
                  <Legend />
                  <Line type="monotone" dataKey="accuracy" name="Train Acc" stroke="#10b981" strokeWidth={2} />
                  <Line type="monotone" dataKey="val_accuracy" name="Val Acc" stroke="#8b5cf6" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </Panel>
      </div>

      {/* Experiment Checkpoints Table */}
      <Panel>
        <PanelHeader
          title="Persisted Experiment Checkpoints"
          subtitle="Click any experiment to reconnect telemetry or inspect its saved training history."
        />
        {experiments.length === 0 ? (
          <div className="py-6 text-center text-sm text-slate-400">No training runs yet.</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-3">Experiment</th>
                  <th className="py-2 pr-3">Dataset</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2 pr-3">Best Epoch</th>
                  <th className="py-2 pr-3">Val Acc</th>
                  <th className="py-2">Checkpoint</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {experiments.map((exp) => (
                  <tr
                    key={exp.experiment_id}
                    onClick={() => connectWebSocket(exp.experiment_id)}
                    className="cursor-pointer text-slate-300 hover:bg-slate-800/40"
                  >
                    <td className="py-2.5 pr-3 font-mono text-cyan-300">{exp.experiment_id}</td>
                    <td className="py-2.5 pr-3 font-mono">{exp.dataset_id}</td>
                    <td className="py-2.5 pr-3">
                      <Badge tone={exp.status === "completed" ? "emerald" : "amber"}>
                        {exp.status}
                      </Badge>
                    </td>
                    <td className="py-2.5 pr-3 font-mono">{exp.best_epoch ?? "—"}</td>
                    <td className="py-2.5 pr-3 font-mono">
                      {typeof exp.val_metrics?.val_accuracy === "number"
                        ? formatPct(exp.val_metrics.val_accuracy)
                        : "—"}
                    </td>
                    <td className="py-2.5 font-mono text-[11px] text-slate-400">
                      {exp.checkpoint_path.split(/[\\/]/).pop()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  );
}
