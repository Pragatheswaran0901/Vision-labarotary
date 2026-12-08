import { useEffect, useRef, useState } from "react";
import { ArrowRight, CheckCircle2, Cpu, Play, SkipForward } from "lucide-react";
import { api } from "@/api/client";
import {
  Badge,
  Button,
  ErrorBanner,
  LoadingSkeleton,
  Panel,
  PanelHeader,
  StatCard,
} from "@/components/ui/Primitives";
import { cn, formatNumber } from "@/lib/utils";
import type {
  ConvolutionSimulationResponse,
  LayerSpec,
  ModelArchitecture,
} from "@/types/api";

const KERNEL_PRESETS: Record<string, { label: string; kernel: number[][] }> = {
  vertical_edge: {
    label: "Vertical Edge (Sobel)",
    kernel: [
      [1, 0, -1],
      [2, 0, -2],
      [1, 0, -1],
    ],
  },
  horizontal_edge: {
    label: "Horizontal Edge",
    kernel: [
      [1, 2, 1],
      [0, 0, 0],
      [-1, -2, -1],
    ],
  },
  sharpen: {
    label: "Sharpen",
    kernel: [
      [0, -1, 0],
      [-1, 5, -1],
      [0, -1, 0],
    ],
  },
  box_blur: {
    label: "Box Average (x1/9)",
    kernel: [
      [0.11, 0.11, 0.11],
      [0.11, 0.11, 0.11],
      [0.11, 0.11, 0.11],
    ],
  },
};

const MATRIX_PRESETS: Record<string, { label: string; matrix: number[][] }> = {
  vertical_bar: {
    label: "Vertical Edge Bar (6x6)",
    matrix: [
      [0, 0, 255, 255, 0, 0],
      [0, 0, 255, 255, 0, 0],
      [0, 0, 255, 255, 0, 0],
      [0, 0, 255, 255, 0, 0],
      [0, 0, 255, 255, 0, 0],
      [0, 0, 255, 255, 0, 0],
    ],
  },
  diagonal: {
    label: "Diagonal Gradient (6x6)",
    matrix: [
      [220, 180, 120, 60, 20, 0],
      [180, 220, 180, 120, 60, 20],
      [120, 180, 220, 180, 120, 60],
      [60, 120, 180, 220, 180, 120],
      [20, 60, 120, 180, 220, 180],
      [0, 20, 60, 120, 180, 220],
    ],
  },
};

export function ArchitectureModule() {
  const [arch, setArch] = useState<ModelArchitecture | null>(null);
  const [selectedLayer, setSelectedLayer] = useState<LayerSpec | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Convolution simulator state
  const [inputMatrix, setInputMatrix] = useState<number[][]>(MATRIX_PRESETS.vertical_bar.matrix);
  const [kernel, setKernel] = useState<number[][]>(KERNEL_PRESETS.vertical_edge.kernel);
  const [padding, setPadding] = useState<"valid" | "same">("valid");
  const [applyRelu, setApplyRelu] = useState(true);
  const [applyMaxPool, setApplyMaxPool] = useState(true);
  const [simResult, setSimResult] = useState<ConvolutionSimulationResponse | null>(null);
  const [stepIdx, setStepIdx] = useState(0);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    api
      .getArchitecture()
      .then((res) => {
        setArch(res);
        setSelectedLayer(res.layers[1] ?? res.layers[0] ?? null);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load architecture."));
  }, []);

  const runSimulation = async (
    mat = inputMatrix,
    ker = kernel,
    pad = padding,
    relu = applyRelu,
    pool = applyMaxPool
  ) => {
    try {
      const res = await api.simulateConvolution({
        input_matrix: mat,
        kernel: ker,
        padding: pad,
        apply_relu: relu,
        apply_max_pool: pool,
      });
      setSimResult(res);
      setStepIdx(0);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Convolution simulation failed.");
    }
  };

  useEffect(() => {
    void runSimulation();
  }, []);

  // Draw HTML Canvas sliding window & output feature map visualization
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !simResult) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const rows = inputMatrix.length;
    const cols = inputMatrix[0]?.length ?? 0;
    const cell = 38;
    const pad = 16;
    const outRows = simResult.relu_feature_map.length;
    const outCols = simResult.relu_feature_map[0]?.length ?? 0;

    const leftWidth = cols * cell;
    const gap = 56;
    canvas.width = pad * 2 + leftWidth + gap + outCols * cell;
    canvas.height = pad * 2 + Math.max(rows, outRows) * cell + 28;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#080c14";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const activeStep = simResult.steps[stepIdx];
    const startR = activeStep ? activeStep.out_row - (padding === "same" ? 1 : 0) : 0;
    const startC = activeStep ? activeStep.out_col - (padding === "same" ? 1 : 0) : 0;

    // Input grid
    ctx.font = "11px JetBrains Mono, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#94a3b8";
    ctx.fillText("Input Matrix", pad + leftWidth / 2, 12);

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const x = pad + c * cell;
        const y = pad + 14 + r * cell;
        const val = inputMatrix[r][c];
        const norm = Math.max(0, Math.min(1, val / 255));
        const shade = Math.round(norm * 140 + 18);
        ctx.fillStyle = `rgb(${shade}, ${shade + 12}, ${shade + 28})`;
        ctx.fillRect(x, y, cell - 2, cell - 2);

        const inWindow = r >= startR && r < startR + 3 && c >= startC && c < startC + 3;
        if (inWindow) {
          ctx.strokeStyle = "#22d3ee";
          ctx.lineWidth = 2;
          ctx.strokeRect(x + 1, y + 1, cell - 4, cell - 4);
        }

        ctx.fillStyle = norm > 0.55 ? "#080c14" : "#e2e8f0";
        ctx.fillText(String(Math.round(val)), x + (cell - 2) / 2, y + (cell - 2) / 2);
      }
    }

    // Arrow
    const arrowX = pad + leftWidth + gap / 2;
    const arrowY = pad + 14 + (rows * cell) / 2;
    ctx.fillStyle = "#8b5cf6";
    ctx.fillText("3x3 *", arrowX, arrowY - 12);
    ctx.fillText("→", arrowX, arrowY + 4);

    // Output feature map grid
    const outOriginX = pad + leftWidth + gap;
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(
      applyRelu ? "Feature Map (ReLU)" : "Feature Map (Raw)",
      outOriginX + (outCols * cell) / 2,
      12
    );

    const flatVals = simResult.relu_feature_map.flat().map((v) => Math.abs(v));
    const maxAbs = Math.max(1e-6, ...flatVals);

    for (let r = 0; r < outRows; r++) {
      for (let c = 0; c < outCols; c++) {
        const x = outOriginX + c * cell;
        const y = pad + 14 + r * cell;
        const val = simResult.relu_feature_map[r][c];
        const intensity = Math.min(1, Math.abs(val) / maxAbs);
        ctx.fillStyle =
          val >= 0
            ? `rgba(34, 211, 238, ${0.15 + intensity * 0.7})`
            : `rgba(244, 63, 94, ${0.15 + intensity * 0.7})`;
        ctx.fillRect(x, y, cell - 2, cell - 2);

        if (activeStep && activeStep.out_row === r && activeStep.out_col === c) {
          ctx.strokeStyle = "#f59e0b";
          ctx.lineWidth = 2.5;
          ctx.strokeRect(x + 1, y + 1, cell - 4, cell - 4);
        }

        ctx.fillStyle = "#f8fafc";
        ctx.fillText(val.toFixed(0), x + (cell - 2) / 2, y + (cell - 2) / 2);
      }
    }
  }, [inputMatrix, simResult, stepIdx, padding, applyRelu]);

  if (error && !arch) {
    return <ErrorBanner message={error} />;
  }
  if (!arch) {
    return <LoadingSkeleton rows={4} />;
  }

  const activeStep = simResult?.steps[stepIdx];

  return (
    <div className="space-y-6">
      {error && <ErrorBanner message={error} />}

      {/* Verification Header */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          label="Conv2D Layers"
          value={arch.conv2d_layer_count}
          hint="Strictly 3 convolutional blocks"
          icon={<Cpu className="h-4 w-4 text-cyan-400" />}
          accent="cyan"
        />
        <StatCard
          label="Trainable Parameters"
          value={formatNumber(arch.trainable_params)}
          hint={`Non-trainable: ${arch.non_trainable_params}`}
          icon={<CheckCircle2 className="h-4 w-4 text-emerald-400" />}
          accent="emerald"
        />
        <StatCard
          label="Loss & Optimizer"
          value="BCE + Adam"
          hint={arch.loss_function}
          accent="violet"
        />
        <StatCard
          label="Decision Rule"
          value={`P(Dog) >= ${arch.classification_threshold}`}
          hint="Cat (0) vs Dog (1)"
          accent="amber"
        />
      </div>

      {/* Visual Pipeline Explorer */}
      <Panel>
        <PanelHeader
          title="Interactive 3-Conv2D Architecture Explorer"
          subtitle={`${arch.framework} · Click any layer to inspect tensor dimensions, parameter math, and activation function`}
          action={
            <Badge tone={arch.verified ? "emerald" : "rose"}>
              {arch.verified ? "Verified 4,287,809 Params" : "Unverified"}
            </Badge>
          }
        />

        <div className="flex flex-wrap items-center gap-2 pb-3">
          {arch.layers.map((layer, idx) => {
            const isSelected = selectedLayer?.name === layer.name;
            const isConv = layer.layer_type === "Conv2D";
            const isDense = layer.layer_type === "Dense";
            return (
              <div key={layer.name} className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setSelectedLayer(layer)}
                  className={cn(
                    "rounded-xl border px-3 py-2 text-left transition",
                    isSelected
                      ? "border-cyan-400 bg-cyan-500/15 shadow-md shadow-cyan-500/10"
                      : isConv
                      ? "border-violet-500/35 bg-violet-500/10 hover:border-violet-400"
                      : isDense
                      ? "border-amber-500/35 bg-amber-500/10 hover:border-amber-400"
                      : "border-slate-700 bg-slate-900/70 hover:border-slate-500"
                  )}
                >
                  <div className="text-[11px] font-semibold text-slate-200">{layer.name}</div>
                  <div className="font-mono text-[10px] text-cyan-300">
                    {layer.output_shape.filter((v) => v !== null).join("×")}
                  </div>
                  <div className="font-mono text-[10px] text-slate-400">
                    {layer.params > 0 ? `${formatNumber(layer.params)} p` : layer.layer_type}
                  </div>
                </button>
                {idx < arch.layers.length - 1 && (
                  <ArrowRight className="h-3.5 w-3.5 shrink-0 text-slate-600" />
                )}
              </div>
            );
          })}
        </div>

        {selectedLayer && (
          <div className="mt-4 grid grid-cols-1 gap-4 rounded-xl border border-slate-800 bg-slate-900/60 p-4 lg:grid-cols-2">
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-bold text-slate-100">{selectedLayer.name}</span>
                <Badge tone="cyan">{selectedLayer.layer_type}</Badge>
                {selectedLayer.activation && (
                  <Badge tone="violet">Activation: {selectedLayer.activation}</Badge>
                )}
              </div>
              <p className="mt-2 text-sm text-slate-300">{selectedLayer.description}</p>
              <div className="mt-3 rounded-lg border border-cyan-500/20 bg-slate-950/80 p-3 font-mono text-xs text-cyan-300">
                {selectedLayer.math_formula}
              </div>
            </div>
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="rounded-lg bg-slate-950/60 p-3">
                <div className="text-slate-400">Input Tensor</div>
                <div className="mt-1 font-mono text-slate-100">
                  [{selectedLayer.input_shape.map((d) => d ?? "B").join(", ")}]
                </div>
              </div>
              <div className="rounded-lg bg-slate-950/60 p-3">
                <div className="text-slate-400">Output Tensor</div>
                <div className="mt-1 font-mono text-cyan-300">
                  [{selectedLayer.output_shape.map((d) => d ?? "B").join(", ")}]
                </div>
              </div>
              <div className="rounded-lg bg-slate-950/60 p-3">
                <div className="text-slate-400">Trainable Parameters</div>
                <div className="mt-1 font-mono text-emerald-300">
                  {formatNumber(selectedLayer.trainable_params)}
                </div>
              </div>
              <div className="rounded-lg bg-slate-950/60 p-3">
                <div className="text-slate-400">Layer Configuration</div>
                <div className="mt-1 font-mono text-slate-200">
                  {selectedLayer.filters
                    ? `${selectedLayer.filters} filters · ${selectedLayer.kernel_size?.join("×")} · ${selectedLayer.padding}`
                    : selectedLayer.pool_size
                    ? `Pool ${selectedLayer.pool_size.join("×")}, stride ${selectedLayer.strides?.join("×")}`
                    : selectedLayer.units
                    ? `${selectedLayer.units} units`
                    : selectedLayer.dropout_rate !== null
                    ? `Rate ${selectedLayer.dropout_rate}`
                    : "Pass-through"}
                </div>
              </div>
            </div>
          </div>
        )}
      </Panel>

      {/* Interactive 3x3 Convolution Simulator */}
      <Panel>
        <PanelHeader
          title="Interactive 3×3 Convolution, ReLU & MaxPooling Simulator"
          subtitle="Real mathematical dot products computed on the backend; step through sliding windows on HTML Canvas."
        />

        <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
          {/* Controls */}
          <div className="space-y-4">
            <div className="flex flex-wrap gap-2">
              <select
                aria-label="Input matrix preset"
                onChange={(e) => {
                  const preset = MATRIX_PRESETS[e.target.value];
                  if (preset) {
                    setInputMatrix(preset.matrix);
                    void runSimulation(preset.matrix, kernel, padding, applyRelu, applyMaxPool);
                  }
                }}
                className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200"
              >
                {Object.entries(MATRIX_PRESETS).map(([k, v]) => (
                  <option key={k} value={k}>
                    {v.label}
                  </option>
                ))}
              </select>
              <select
                aria-label="Kernel preset"
                onChange={(e) => {
                  const preset = KERNEL_PRESETS[e.target.value];
                  if (preset) {
                    setKernel(preset.kernel);
                    void runSimulation(inputMatrix, preset.kernel, padding, applyRelu, applyMaxPool);
                  }
                }}
                className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200"
              >
                {Object.entries(KERNEL_PRESETS).map(([k, v]) => (
                  <option key={k} value={k}>
                    {v.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <div className="mb-1.5 text-xs font-medium text-slate-400">Editable 3×3 Kernel</div>
              <div className="grid grid-cols-3 gap-1.5">
                {kernel.map((row, r) =>
                  row.map((val, c) => (
                    <input
                      key={`${r}-${c}`}
                      type="number"
                      step="0.1"
                      value={val}
                      onChange={(e) => {
                        const next = kernel.map((kr) => [...kr]);
                        next[r][c] = Number(e.target.value) || 0;
                        setKernel(next);
                      }}
                      className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1.5 text-center font-mono text-xs text-cyan-300"
                    />
                  ))
                )}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
              <label className="flex items-center gap-1.5">
                <span>Padding:</span>
                <select
                  value={padding}
                  onChange={(e) => setPadding(e.target.value as "valid" | "same")}
                  className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs"
                >
                  <option value="valid">valid</option>
                  <option value="same">same</option>
                </select>
              </label>
              <label className="flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={applyRelu}
                  onChange={(e) => setApplyRelu(e.target.checked)}
                />
                ReLU
              </label>
              <label className="flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={applyMaxPool}
                  onChange={(e) => setApplyMaxPool(e.target.checked)}
                />
                2×2 MaxPool
              </label>
            </div>

            <div className="flex flex-wrap gap-2">
              <Button onClick={() => void runSimulation()}>
                <Play className="h-3.5 w-3.5" />
                Compute Convolution
              </Button>
              {simResult && simResult.steps.length > 0 && (
                <Button
                  variant="secondary"
                  onClick={() => setStepIdx((i) => (i + 1) % simResult.steps.length)}
                >
                  <SkipForward className="h-3.5 w-3.5" />
                  Next Window ({stepIdx + 1}/{simResult.steps.length})
                </Button>
              )}
            </div>
          </div>

          {/* Canvas & Step Math */}
          <div className="space-y-4 xl:col-span-2">
            <div className="overflow-x-auto rounded-xl border border-slate-800 bg-[#080c14] p-3">
              <canvas ref={canvasRef} className="mx-auto block" />
            </div>

            {simResult && activeStep && (
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5 text-xs">
                  <div className="font-semibold text-slate-200">
                    Sliding Window @ Output ({activeStep.out_row}, {activeStep.out_col})
                  </div>
                  <div className="mt-2 font-mono text-slate-300">
                    Raw Dot Product Sum:{" "}
                    <span className="text-amber-300">{activeStep.raw_sum.toFixed(3)}</span>
                  </div>
                  <div className="mt-1 font-mono text-slate-300">
                    After ReLU max(0, z):{" "}
                    <span className="text-cyan-300">{activeStep.relu_value.toFixed(3)}</span>
                  </div>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5 text-xs">
                  <div className="font-semibold text-slate-200">
                    2×2 Max-Pooled Output ({simResult.pooled_feature_map.length}×
                    {simResult.pooled_feature_map[0]?.length ?? 0})
                  </div>
                  <div className="mt-2 space-y-1 font-mono text-emerald-300">
                    {simResult.pooled_feature_map.map((row, r) => (
                      <div key={r}>[{row.map((v) => v.toFixed(1)).join(", ")}]</div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </Panel>
    </div>
  );
}
