import { useEffect, useState } from "react";
import { Eye, Info, Layers, Upload } from "lucide-react";
import { api } from "@/api/client";
import {
  Badge,
  Button,
  EmptyState,
  ErrorBanner,
  Panel,
  PanelHeader,
} from "@/components/ui/Primitives";
import { cn, formatPct } from "@/lib/utils";
import type {
  ExperimentSummary,
  FeatureMapItem,
  FeatureMapsResponse,
  GradCamResponse,
} from "@/types/api";

export function ExplainabilityModule({
  notify,
}: {
  notify: (tone: "success" | "error" | "info", message: string) => void;
}) {
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [selectedExpId, setSelectedExpId] = useState<string>("");
  const [file, setFile] = useState<File | null>(null);
  const [targetClass, setTargetClass] = useState<"Dog" | "Cat">("Dog");
  const [layerName, setLayerName] = useState<"conv2d_1" | "conv2d_2" | "conv2d_3">("conv2d_1");
  const [startFilter, setStartFilter] = useState(0);

  const [gradCam, setGradCam] = useState<GradCamResponse | null>(null);
  const [featureMaps, setFeatureMaps] = useState<FeatureMapsResponse | null>(null);
  const [selectedFilter, setSelectedFilter] = useState<FeatureMapItem | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    api
      .listExperiments()
      .then((res) => {
        const usable = res.experiments.filter(
          (e) => e.status === "completed" || e.status === "stopped"
        );
        setExperiments(usable);
        if (usable[0]) setSelectedExpId(usable[0].experiment_id);
      })
      .catch((err) => setErrorMsg(err instanceof Error ? err.message : "Failed to load models."));
  }, []);

  const runAnalysis = async (
    imgFile = file,
    cls = targetClass,
    layer = layerName,
    offset = startFilter,
    expId = selectedExpId
  ) => {
    if (!imgFile) return;
    setLoading(true);
    setErrorMsg(null);
    try {
      const [gcRes, fmRes] = await Promise.all([
        api.generateGradCam(imgFile, cls, expId || undefined),
        api.extractFeatureMaps({
          file: imgFile,
          layerName: layer,
          startFilter: offset,
          limit: 16,
          experimentId: expId || undefined,
        }),
      ]);
      setGradCam(gcRes);
      setFeatureMaps(fmRes);
      setSelectedFilter(fmRes.selected_filter ?? fmRes.filters[0] ?? null);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Explainability analysis failed.";
      setErrorMsg(msg);
      notify("error", msg);
    } finally {
      setLoading(false);
    }
  };

  const handleLayerOrPageChange = async (
    nextLayer: "conv2d_1" | "conv2d_2" | "conv2d_3",
    nextStart: number
  ) => {
    setLayerName(nextLayer);
    setStartFilter(nextStart);
    if (!file) return;
    setLoading(true);
    try {
      const fmRes = await api.extractFeatureMaps({
        file,
        layerName: nextLayer,
        startFilter: nextStart,
        limit: 16,
        experimentId: selectedExpId || undefined,
      });
      setFeatureMaps(fmRes);
      setSelectedFilter(fmRes.selected_filter ?? fmRes.filters[0] ?? null);
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Feature map extraction failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleClassSwitch = async (nextClass: "Dog" | "Cat") => {
    setTargetClass(nextClass);
    if (!file) return;
    setLoading(true);
    try {
      const gcRes = await api.generateGradCam(file, nextClass, selectedExpId || undefined);
      setGradCam(gcRes);
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Grad-CAM switch failed.");
    } finally {
      setLoading(false);
    }
  };

  if (experiments.length === 0) {
    return (
      <EmptyState
        icon={<Eye className="h-6 w-6" />}
        title="No Trained Model Available"
        description="Complete a training run first to compute real conv2d_3 Grad-CAM attributions and intermediate feature maps."
      />
    );
  }

  return (
    <div className="space-y-6">
      {errorMsg && <ErrorBanner message={errorMsg} />}

      {/* Controls */}
      <Panel>
        <PanelHeader
          title="Grad-CAM & Intermediate Feature Map Controls"
          subtitle="Computes gradients of the pre-sigmoid class logit (±z) with respect to conv2d_3 (32×32×128)."
          action={
            <select
              aria-label="Select model checkpoint"
              value={selectedExpId}
              onChange={(e) => setSelectedExpId(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200"
            >
              {experiments.map((e) => (
                <option key={e.experiment_id} value={e.experiment_id}>
                  {e.experiment_id}
                </option>
              ))}
            </select>
          }
        />

        <div className="flex flex-wrap items-center gap-4">
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-4 py-2 text-sm font-medium text-cyan-200 hover:bg-cyan-500/20">
            <Upload className="h-4 w-4" />
            <span>{file ? file.name : "Upload Image for Explainability"}</span>
            <input
              type="file"
              accept=".png,.jpg,.jpeg,.bmp,.webp"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) {
                  setFile(f);
                  void runAnalysis(f, targetClass, layerName, 0, selectedExpId);
                }
              }}
              className="hidden"
            />
          </label>

          <div className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 p-1">
            {(["Dog", "Cat"] as const).map((cls) => (
              <button
                key={cls}
                type="button"
                onClick={() => void handleClassSwitch(cls)}
                className={cn(
                  "rounded-md px-3 py-1 text-xs font-semibold transition",
                  targetClass === cls
                    ? cls === "Dog"
                      ? "bg-violet-500 text-white"
                      : "bg-cyan-500 text-slate-950"
                    : "text-slate-400 hover:text-slate-200"
                )}
              >
                Explain: {cls}
              </button>
            ))}
          </div>

          {file && (
            <Button
              disabled={loading}
              onClick={() => void runAnalysis(file, targetClass, layerName, startFilter, selectedExpId)}
            >
              {loading ? "Computing Gradients..." : "Recompute"}
            </Button>
          )}
        </div>
      </Panel>

      {/* Grad-CAM Visualization */}
      {gradCam && (
        <Panel>
          <PanelHeader
            title={`Grad-CAM Attribution (${gradCam.target_layer} → ${gradCam.target_class})`}
            subtitle={`Predicted: ${gradCam.predicted_class} · P(Dog)=${formatPct(gradCam.dog_probability, 2)} · P(Cat)=${formatPct(gradCam.cat_probability, 2)}`}
            action={<Badge tone="violet">Target Class: {gradCam.target_class}</Badge>}
          />

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {[
              { title: "Original Image", src: gradCam.original_image_data_url },
              { title: "Grad-CAM Heatmap", src: gradCam.heatmap_data_url },
              { title: "Spatial Overlay", src: gradCam.overlay_data_url },
            ].map((panel) => (
              <div
                key={panel.title}
                className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950/70 p-3"
              >
                <div className="mb-2 text-xs font-medium text-slate-300">{panel.title}</div>
                <img
                  src={panel.src}
                  alt={panel.title}
                  className="mx-auto max-h-64 rounded-lg object-contain"
                />
              </div>
            ))}
          </div>

          <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-amber-500/30 bg-amber-950/20 p-3 text-xs text-amber-200">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            <span>{gradCam.disclaimer}</span>
          </div>
        </Panel>
      )}

      {/* Intermediate Feature Maps */}
      {featureMaps && (
        <Panel>
          <PanelHeader
            title="Intermediate Convolutional Feature Maps"
            subtitle={featureMaps.layer_explanation}
            action={
              <div className="flex flex-wrap gap-1.5">
                {(["conv2d_1", "conv2d_2", "conv2d_3"] as const).map((ln) => (
                  <button
                    key={ln}
                    type="button"
                    onClick={() => void handleLayerOrPageChange(ln, 0)}
                    className={cn(
                      "rounded-lg border px-2.5 py-1 font-mono text-xs transition",
                      layerName === ln
                        ? "border-cyan-400 bg-cyan-500/15 text-cyan-300"
                        : "border-slate-700 bg-slate-900 text-slate-400 hover:text-slate-200"
                    )}
                  >
                    {ln}
                  </button>
                ))}
              </div>
            }
          />

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <div className="lg:col-span-2">
              <div className="mb-3 flex items-center justify-between text-xs text-slate-400">
                <span>
                  Spatial Resolution: {featureMaps.spatial_height}×{featureMaps.spatial_width} · Total Filters:{" "}
                  {featureMaps.total_filters}
                </span>
                <div className="flex gap-2">
                  <Button
                    variant="secondary"
                    disabled={startFilter <= 0 || loading}
                    onClick={() => void handleLayerOrPageChange(layerName, Math.max(0, startFilter - 16))}
                  >
                    Prev 16
                  </Button>
                  <Button
                    variant="secondary"
                    disabled={startFilter + 16 >= featureMaps.total_filters || loading}
                    onClick={() => void handleLayerOrPageChange(layerName, startFilter + 16)}
                  >
                    Next 16
                  </Button>
                </div>
              </div>

              <div className="grid grid-cols-4 gap-2.5 sm:grid-cols-8">
                {featureMaps.filters.map((item) => (
                  <button
                    key={item.filter_index}
                    type="button"
                    onClick={() => setSelectedFilter(item)}
                    className={cn(
                      "overflow-hidden rounded-lg border p-1 text-left transition",
                      selectedFilter?.filter_index === item.filter_index
                        ? "border-cyan-400 bg-cyan-500/10"
                        : "border-slate-800 bg-slate-900/70 hover:border-slate-600"
                    )}
                  >
                    <img
                      src={item.data_url}
                      alt={`Filter ${item.filter_index}`}
                      className="aspect-square w-full rounded object-cover"
                    />
                    <div className="mt-1 text-center font-mono text-[10px] text-slate-400">
                      #{item.filter_index}
                    </div>
                  </button>
                ))}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-slate-200">
                <Layers className="h-4 w-4 text-cyan-400" />
                Selected Filter Inspector
              </div>
              {selectedFilter ? (
                <div className="space-y-3">
                  <img
                    src={selectedFilter.data_url}
                    alt={`Selected filter ${selectedFilter.filter_index}`}
                    className="mx-auto aspect-square w-44 rounded-lg border border-slate-700 object-contain"
                  />
                  <div className="space-y-1.5 font-mono text-xs text-slate-300">
                    <div className="flex justify-between">
                      <span className="text-slate-400">Filter Index:</span>
                      <span className="text-cyan-300">#{selectedFilter.filter_index}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Min Activation:</span>
                      <span>{selectedFilter.min_activation.toFixed(4)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Max Activation:</span>
                      <span className="text-emerald-300">{selectedFilter.max_activation.toFixed(4)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Mean Activation:</span>
                      <span>{selectedFilter.mean_activation.toFixed(4)}</span>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="text-xs text-slate-400">Click any filter tile to inspect stats.</div>
              )}
            </div>
          </div>
        </Panel>
      )}
    </div>
  );
}
