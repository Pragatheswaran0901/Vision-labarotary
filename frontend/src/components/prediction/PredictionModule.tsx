import { useEffect, useState } from "react";
import { Clock, Image as ImageIcon, Sparkles, Upload } from "lucide-react";
import { api } from "@/api/client";
import {
  Badge,
  Button,
  EmptyState,
  ErrorBanner,
  Panel,
  PanelHeader,
} from "@/components/ui/Primitives";
import { formatPct } from "@/lib/utils";
import type { ExperimentSummary, PredictionResponse } from "@/types/api";

export function PredictionModule({
  notify,
}: {
  notify: (tone: "success" | "error" | "info", message: string) => void;
}) {
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [selectedExpId, setSelectedExpId] = useState<string>("");
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [history, setHistory] = useState<PredictionResponse[]>([]);
  const [running, setRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    void Promise.all([api.listExperiments(), api.getPredictionHistory()])
      .then(([expRes, histRes]) => {
        const usable = expRes.experiments.filter(
          (e) => e.status === "completed" || e.status === "stopped"
        );
        setExperiments(usable);
        if (usable[0]) setSelectedExpId(usable[0].experiment_id);
        setHistory(histRes.items);
      })
      .catch((err) => setErrorMsg(err instanceof Error ? err.message : "Failed to initialize."));
  }, []);

  const handleFileSelected = (selected: File) => {
    setErrorMsg(null);
    setResult(null);
    const ext = selected.name.split(".").pop()?.toLowerCase() ?? "";
    if (!["jpg", "jpeg", "png"].includes(ext)) {
      setErrorMsg("Unsupported image format. Please upload a PNG or JPEG image.");
      return;
    }
    setFile(selected);
    const url = URL.createObjectURL(selected);
    setPreviewUrl((old) => {
      if (old) URL.revokeObjectURL(old);
      return url;
    });
  };

  const handlePredict = async () => {
    if (!file) return;
    setRunning(true);
    setErrorMsg(null);
    try {
      const pred = await api.predictImage(file, selectedExpId || undefined);
      setResult(pred);
      setHistory((prev) => [pred, ...prev.slice(0, 29)]);
      notify(
        "success",
        `Predicted ${pred.predicted_class} (P(Dog)=${formatPct(pred.dog_probability, 1)}) in ${pred.inference_ms.toFixed(1)} ms`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Inference failed.";
      setErrorMsg(msg);
      notify("error", msg);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      {errorMsg && <ErrorBanner message={errorMsg} />}

      {experiments.length === 0 ? (
        <EmptyState
          icon={<ImageIcon className="h-6 w-6" />}
          title="No Trained Model Available"
          description="Train a 3-Conv2D CNN checkpoint in Training Center before running live image classification."
        />
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <Panel>
            <PanelHeader
              title="Live Image Input"
              subtitle="JPEG & PNG resized to 128×128 RGB and normalized by 1/255 identically to training."
              action={
                <select
                  aria-label="Select model checkpoint"
                  value={selectedExpId}
                  onChange={(e) => setSelectedExpId(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200"
                >
                  {experiments.map((e) => (
                    <option key={e.experiment_id} value={e.experiment_id}>
                      {e.experiment_id}
                    </option>
                  ))}
                </select>
              }
            />

            <label
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                const dropped = e.dataTransfer.files?.[0];
                if (dropped) handleFileSelected(dropped);
              }}
              className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-900/40 p-6 text-center transition hover:border-cyan-500/60"
            >
              {previewUrl ? (
                <img
                  src={previewUrl}
                  alt="Preview"
                  className="max-h-56 rounded-lg object-contain"
                />
              ) : (
                <>
                  <Upload className="mb-2 h-7 w-7 text-cyan-400" />
                  <span className="text-sm font-medium text-slate-200">
                    Drag & drop or click to upload Cat / Dog image
                  </span>
                  <span className="mt-1 text-xs text-slate-400">PNG or JPEG · Max 20 MB</span>
                </>
              )}
              <input
                type="file"
                accept=".png,.jpg,.jpeg,image/png,image/jpeg"
                onChange={(e) => {
                  const chosen = e.target.files?.[0];
                  if (chosen) handleFileSelected(chosen);
                }}
                className="hidden"
              />
            </label>

            <div className="mt-4 flex items-center justify-between gap-3">
              <div className="truncate text-xs text-slate-400">
                {file ? `${file.name} (${Math.round(file.size / 1024)} KB)` : "No image selected"}
              </div>
              <Button disabled={!file || running} onClick={() => void handlePredict()}>
                <Sparkles className="h-4 w-4" />
                {running ? "Running Inference..." : "Classify Image"}
              </Button>
            </div>
          </Panel>

          <Panel>
            <PanelHeader
              title="Inference Prediction"
              subtitle="Real TensorFlow forward-pass probabilities (threshold = 0.50)"
            />
            {!result ? (
              <EmptyState
                icon={<ImageIcon className="h-5 w-5" />}
                title="Awaiting Inference"
                description="Upload an image and click Classify Image to compute real sigmoid probabilities."
              />
            ) : (
              <div className="space-y-5">
                <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                  <div>
                    <div className="text-xs uppercase tracking-wider text-slate-400">
                      Predicted Class
                    </div>
                    <div className="mt-1 text-3xl font-bold text-cyan-300">
                      {result.predicted_class}
                    </div>
                  </div>
                  <div className="text-right">
                    <Badge tone="violet">
                      <Clock className="h-3 w-3" />
                      {result.inference_ms.toFixed(2)} ms
                    </Badge>
                    <div className="mt-2 font-mono text-[11px] text-slate-400">
                      {result.image_width}×{result.image_height} → 128×128×3
                    </div>
                  </div>
                </div>

                {/* Probability bars */}
                <div className="space-y-3">
                  <div>
                    <div className="mb-1 flex justify-between text-xs">
                      <span className="font-medium text-violet-300">P(Dog | image)</span>
                      <span className="font-mono text-slate-200">
                        {formatPct(result.dog_probability, 2)}
                      </span>
                    </div>
                    <div className="h-3 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full bg-violet-500 transition-all duration-300"
                        style={{ width: `${result.dog_probability * 100}%` }}
                      />
                    </div>
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between text-xs">
                      <span className="font-medium text-cyan-300">P(Cat | image)</span>
                      <span className="font-mono text-slate-200">
                        {formatPct(result.cat_probability, 2)}
                      </span>
                    </div>
                    <div className="h-3 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full bg-cyan-400 transition-all duration-300"
                        style={{ width: `${result.cat_probability * 100}%` }}
                      />
                    </div>
                  </div>
                </div>

                <div className="rounded-lg border border-slate-800 bg-slate-900/50 p-3 font-mono text-xs text-slate-400">
                  Decision Rule: P(Dog) ≥ {result.threshold.toFixed(2)} → Dog | &lt;{" "}
                  {result.threshold.toFixed(2)} → Cat
                </div>
              </div>
            )}
          </Panel>
        </div>
      )}

      {/* Classification History */}
      <Panel>
        <PanelHeader title="Classification History" subtitle="Persisted live inference log" />
        {history.length === 0 ? (
          <div className="py-4 text-center text-sm text-slate-400">No live classifications yet.</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-3">Filename</th>
                  <th className="py-2 pr-3">Predicted</th>
                  <th className="py-2 pr-3">P(Dog)</th>
                  <th className="py-2 pr-3">P(Cat)</th>
                  <th className="py-2 pr-3">Inference</th>
                  <th className="py-2">Experiment</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono">
                {history.map((item) => (
                  <tr key={item.prediction_id} className="text-slate-300">
                    <td className="py-2 pr-3 font-sans">{item.filename}</td>
                    <td className="py-2 pr-3">
                      <Badge tone={item.predicted_class === "Dog" ? "violet" : "cyan"}>
                        {item.predicted_class}
                      </Badge>
                    </td>
                    <td className="py-2 pr-3">{formatPct(item.dog_probability, 2)}</td>
                    <td className="py-2 pr-3">{formatPct(item.cat_probability, 2)}</td>
                    <td className="py-2 pr-3">{item.inference_ms.toFixed(2)} ms</td>
                    <td className="py-2 text-slate-400">{item.experiment_id}</td>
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
