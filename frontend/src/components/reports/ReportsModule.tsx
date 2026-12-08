import { useEffect, useState } from "react";
import { Download, FileJson, FileSpreadsheet, FileText } from "lucide-react";
import { api } from "@/api/client";
import {
  Badge,
  EmptyState,
  ErrorBanner,
  Panel,
  PanelHeader,
} from "@/components/ui/Primitives";
import { formatDuration, formatPct } from "@/lib/utils";
import type { ExperimentSummary } from "@/types/api";

export function ReportsModule() {
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [selectedExpId, setSelectedExpId] = useState<string>("");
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
      .catch((err) => setErrorMsg(err instanceof Error ? err.message : "Failed to load experiments."));
  }, []);

  if (errorMsg) {
    return <ErrorBanner message={errorMsg} />;
  }

  if (experiments.length === 0) {
    return (
      <EmptyState
        icon={<FileText className="h-6 w-6" />}
        title="No Experiment Reports Available"
        description="Complete at least one CNN training run to generate downloadable PDF, CSV, and JSON research reports."
      />
    );
  }

  const activeExp = experiments.find((e) => e.experiment_id === selectedExpId) ?? experiments[0];

  return (
    <div className="space-y-6">
      <Panel>
        <PanelHeader
          title="Automated Research Report Center"
          subtitle="All reports are generated directly from verified experiment records, dataset manifests, and untouched test predictions."
          action={
            <select
              aria-label="Select experiment for report"
              value={activeExp.experiment_id}
              onChange={(e) => setSelectedExpId(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200"
            >
              {experiments.map((exp) => (
                <option key={exp.experiment_id} value={exp.experiment_id}>
                  {exp.experiment_id} ({exp.dataset_id})
                </option>
              ))}
            </select>
          }
        />

        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900/60 p-5">
            <div>
              <div className="flex items-center gap-2 text-cyan-300">
                <FileText className="h-5 w-5" />
                <h3 className="text-sm font-semibold">Research Report (PDF)</h3>
              </div>
              <p className="mt-2 text-xs text-slate-400">
                ReportLab multi-section document with dataset statistics, 3-Conv2D architecture
                parameters, epoch history, test metrics, confusion matrix, and Grad-CAM figure.
              </p>
            </div>
            <a
              href={api.reportPdfUrl(activeExp.experiment_id)}
              download
              className="mt-4 inline-flex items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400"
            >
              <Download className="h-4 w-4" />
              Download PDF Report
            </a>
          </div>

          <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900/60 p-5">
            <div>
              <div className="flex items-center gap-2 text-emerald-300">
                <FileSpreadsheet className="h-5 w-5" />
                <h3 className="text-sm font-semibold">Test Predictions (CSV)</h3>
              </div>
              <p className="mt-2 text-xs text-slate-400">
                Per-image untouched test-set predictions including actual label, predicted label,
                Dog/Cat probabilities, and Correct/Incorrect classification status.
              </p>
            </div>
            <a
              href={api.reportCsvUrl(activeExp.experiment_id)}
              download
              className="mt-4 inline-flex items-center justify-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-4 py-2 text-sm font-semibold text-emerald-200 transition hover:bg-emerald-500/25"
            >
              <Download className="h-4 w-4" />
              Download CSV Table
            </a>
          </div>

          <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900/60 p-5">
            <div>
              <div className="flex items-center gap-2 text-violet-300">
                <FileJson className="h-5 w-5" />
                <h3 className="text-sm font-semibold">Full Artifact (JSON)</h3>
              </div>
              <p className="mt-2 text-xs text-slate-400">
                Complete machine-readable experiment metadata, dataset manifest, architecture
                specification, training parameters, evaluation metrics, and checkpoint path.
              </p>
            </div>
            <a
              href={api.reportJsonUrl(activeExp.experiment_id)}
              download
              className="mt-4 inline-flex items-center justify-center gap-2 rounded-lg border border-violet-500/40 bg-violet-500/15 px-4 py-2 text-sm font-semibold text-violet-200 transition hover:bg-violet-500/25"
            >
              <Download className="h-4 w-4" />
              Download JSON Bundle
            </a>
          </div>
        </div>
      </Panel>

      {/* Selected Experiment Metadata Preview */}
      <Panel>
        <PanelHeader title="Selected Experiment Metadata" subtitle="Reproducibility audit summary" />
        <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-lg bg-slate-900/60 p-3">
            <div className="text-slate-400">Experiment ID</div>
            <div className="mt-1 font-mono text-cyan-300">{activeExp.experiment_id}</div>
          </div>
          <div className="rounded-lg bg-slate-900/60 p-3">
            <div className="text-slate-400">Dataset & Manifest Hash</div>
            <div className="mt-1 font-mono text-slate-200">
              {activeExp.dataset_id} · {activeExp.dataset_manifest_hash.slice(0, 10)}...
            </div>
          </div>
          <div className="rounded-lg bg-slate-900/60 p-3">
            <div className="text-slate-400">Duration & Seed</div>
            <div className="mt-1 font-mono text-slate-200">
              {formatDuration(activeExp.duration_seconds)} · seed={activeExp.random_seed}
            </div>
          </div>
          <div className="rounded-lg bg-slate-900/60 p-3">
            <div className="text-slate-400">Best Val Accuracy</div>
            <div className="mt-1">
              <Badge tone="emerald">
                {typeof activeExp.val_metrics?.val_accuracy === "number"
                  ? formatPct(activeExp.val_metrics.val_accuracy)
                  : "—"}
              </Badge>
            </div>
          </div>
        </div>
      </Panel>
    </div>
  );
}
