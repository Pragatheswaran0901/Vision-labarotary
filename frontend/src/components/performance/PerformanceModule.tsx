import { useEffect, useState } from "react";
import { BarChart3, RefreshCw, Target } from "lucide-react";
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
import { api } from "@/api/client";
import {
  Badge,
  Button,
  EmptyState,
  ErrorBanner,
  LoadingSkeleton,
  Panel,
  PanelHeader,
  StatCard,
} from "@/components/ui/Primitives";
import { formatFixed, formatPct } from "@/lib/utils";
import type { EvaluationResponse, ExperimentSummary } from "@/types/api";

export function PerformanceModule({
  notify,
}: {
  notify: (tone: "success" | "error" | "info", message: string) => void;
}) {
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [selectedExpId, setSelectedExpId] = useState<string>("");
  const [evaluation, setEvaluation] = useState<EvaluationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const runEvaluation = async (expId?: string, force = false) => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await api.evaluateModel(expId || undefined, force);
      setEvaluation(res);
      setSelectedExpId(res.experiment_id);
      if (force) {
        notify("success", `Re-evaluated ${res.experiment_id} on ${res.test_sample_count} untouched test images.`);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Evaluation unavailable.");
      setEvaluation(null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    api
      .listExperiments()
      .then((res) => {
        const usable = res.experiments.filter(
          (e) => e.status === "completed" || e.status === "stopped"
        );
        setExperiments(usable);
        if (usable[0]) {
          setSelectedExpId(usable[0].experiment_id);
          void runEvaluation(usable[0].experiment_id, false);
        } else {
          setLoading(false);
        }
      })
      .catch((err) => {
        setErrorMsg(err instanceof Error ? err.message : "Failed to load experiments.");
        setLoading(false);
      });
  }, []);

  if (loading && !evaluation) {
    return <LoadingSkeleton rows={4} />;
  }

  if (!evaluation) {
    return (
      <EmptyState
        icon={<BarChart3 className="h-6 w-6" />}
        title="No Trained Model Ready for Evaluation"
        description={
          errorMsg ||
          "Complete a training run in Training Center first to evaluate against the untouched 10% test set."
        }
      />
    );
  }

  const cm = evaluation.confusion_matrix;
  const tn = cm[0]?.[0] ?? 0;
  const fp = cm[0]?.[1] ?? 0;
  const fn = cm[1]?.[0] ?? 0;
  const tp = cm[1]?.[1] ?? 0;

  return (
    <div className="space-y-6">
      {errorMsg && <ErrorBanner message={errorMsg} />}

      {/* Header Controls */}
      <Panel>
        <PanelHeader
          title="Untouched Test-Set Evaluation"
          subtitle={`Strictly evaluated on the held-out '${evaluation.evaluated_split}' split (${evaluation.test_sample_count} images). Validation metrics shown separately for comparison.`}
          action={
            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Select experiment"
                value={selectedExpId}
                onChange={(e) => {
                  setSelectedExpId(e.target.value);
                  void runEvaluation(e.target.value, false);
                }}
                className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200"
              >
                {experiments.map((exp) => (
                  <option key={exp.experiment_id} value={exp.experiment_id}>
                    {exp.experiment_id} ({exp.dataset_id})
                  </option>
                ))}
              </select>
              <Button variant="secondary" onClick={() => void runEvaluation(selectedExpId, true)}>
                <RefreshCw className="h-3.5 w-3.5" />
                Recompute Test Metrics
              </Button>
            </div>
          }
        />

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          <StatCard label="Test Accuracy" value={formatPct(evaluation.accuracy)} accent="cyan" />
          <StatCard label="Precision" value={formatFixed(evaluation.precision)} accent="emerald" />
          <StatCard label="Recall" value={formatFixed(evaluation.recall)} accent="violet" />
          <StatCard label="F1-Score" value={formatFixed(evaluation.f1_score)} accent="amber" />
          <StatCard label="Specificity" value={formatFixed(evaluation.specificity)} accent="cyan" />
          <StatCard label="ROC-AUC" value={formatFixed(evaluation.roc_auc)} accent="emerald" />
        </div>

        <div className="mt-4 flex flex-wrap gap-3 text-xs">
          <Badge tone="amber">
            Validation Best Accuracy:{" "}
            {typeof evaluation.validation_summary?.val_accuracy === "number"
              ? formatPct(evaluation.validation_summary.val_accuracy)
              : "—"}
          </Badge>
          <Badge tone="amber">
            Validation Best Loss:{" "}
            {typeof evaluation.validation_summary?.val_loss === "number"
              ? formatFixed(evaluation.validation_summary.val_loss)
              : "—"}
          </Badge>
          <Badge tone="cyan">
            Final Testing Split: {evaluation.test_sample_count} untouched images
          </Badge>
        </div>
      </Panel>

      {/* Confusion Matrix + Classification Report */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Panel>
          <PanelHeader title="Confusion Matrix (Test Split)" subtitle="Cat (0) vs Dog (1)" />
          <div className="grid grid-cols-3 gap-2 text-center text-xs">
            <div />
            <div className="py-2 font-semibold text-slate-400">Pred: Cat</div>
            <div className="py-2 font-semibold text-slate-400">Pred: Dog</div>

            <div className="flex items-center justify-end pr-2 font-semibold text-slate-400">
              Actual: Cat
            </div>
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/15 p-4">
              <div className="font-mono text-2xl font-bold text-emerald-300">{tn}</div>
              <div className="mt-1 text-[11px] text-emerald-200/80">True Negative</div>
            </div>
            <div className="rounded-xl border border-rose-500/30 bg-rose-500/15 p-4">
              <div className="font-mono text-2xl font-bold text-rose-300">{fp}</div>
              <div className="mt-1 text-[11px] text-rose-200/80">False Positive</div>
            </div>

            <div className="flex items-center justify-end pr-2 font-semibold text-slate-400">
              Actual: Dog
            </div>
            <div className="rounded-xl border border-rose-500/30 bg-rose-500/15 p-4">
              <div className="font-mono text-2xl font-bold text-rose-300">{fn}</div>
              <div className="mt-1 text-[11px] text-rose-200/80">False Negative</div>
            </div>
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/15 p-4">
              <div className="font-mono text-2xl font-bold text-emerald-300">{tp}</div>
              <div className="mt-1 text-[11px] text-emerald-200/80">True Positive</div>
            </div>
          </div>
        </Panel>

        <Panel>
          <PanelHeader title="Classification Report" subtitle="Per-class precision, recall, F1, support" />
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2">Class</th>
                <th className="py-2">Precision</th>
                <th className="py-2">Recall</th>
                <th className="py-2">F1-Score</th>
                <th className="py-2">Support</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono">
              {(["Cat", "Dog", "macro avg", "weighted avg"] as const).map((key) => {
                const row = evaluation.classification_report[key];
                if (!row || typeof row === "number") return null;
                return (
                  <tr key={key} className="text-slate-200">
                    <td className="py-2.5 font-sans font-medium">{key}</td>
                    <td className="py-2.5">{formatFixed(row.precision)}</td>
                    <td className="py-2.5">{formatFixed(row.recall)}</td>
                    <td className="py-2.5">{formatFixed(row["f1-score"])}</td>
                    <td className="py-2.5">{row.support}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </Panel>
      </div>

      {/* ROC & PR Curves */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Panel>
          <PanelHeader title="ROC Curve" subtitle={`Area Under Curve (ROC-AUC): ${formatFixed(evaluation.roc_auc)}`} />
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={evaluation.roc_points}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="x" type="number" domain={[0, 1]} name="FPR" stroke="#94a3b8" fontSize={12} />
                <YAxis type="number" domain={[0, 1]} name="TPR" stroke="#94a3b8" fontSize={12} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155" }} />
                <Line type="monotone" dataKey="y" name="TPR" stroke="#22d3ee" strokeWidth={2.5} dot={{ r: 2 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        <Panel>
          <PanelHeader title="Precision-Recall Curve" subtitle="Trade-off across decision thresholds" />
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={evaluation.pr_points}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="x" type="number" domain={[0, 1]} name="Recall" stroke="#94a3b8" fontSize={12} />
                <YAxis type="number" domain={[0, 1]} name="Precision" stroke="#94a3b8" fontSize={12} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155" }} />
                <Line type="monotone" dataKey="y" name="Precision" stroke="#8b5cf6" strokeWidth={2.5} dot={{ r: 2 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Panel>
      </div>

      {/* Training vs Validation History */}
      {evaluation.training_history.length > 0 && (
        <Panel>
          <PanelHeader
            title="Training & Validation History (Reference)"
            subtitle="Distinct from final test-set performance above"
          />
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={evaluation.training_history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", border: "1px solid #334155" }} />
                <Legend />
                <Line type="monotone" dataKey="loss" name="Train Loss" stroke="#22d3ee" strokeWidth={2} />
                <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#f43f5e" strokeWidth={2} />
                <Line type="monotone" dataKey="val_accuracy" name="Val Accuracy" stroke="#10b981" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Panel>
      )}

      {/* Misclassified Gallery */}
      <Panel>
        <PanelHeader
          title="Misclassified Test Image Gallery"
          subtitle={`${evaluation.misclassified.length} misclassified sample(s) out of ${evaluation.test_sample_count} test images`}
        />
        {evaluation.misclassified.length === 0 ? (
          <div className="flex items-center gap-2 py-4 text-sm text-emerald-300">
            <Target className="h-4 w-4" />
            Zero misclassifications on this test split!
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {evaluation.misclassified.map((m) => (
              <div
                key={m.image_id}
                className="overflow-hidden rounded-xl border border-rose-500/30 bg-slate-900/70"
              >
                <img
                  src={api.datasetImageFileUrl(m.dataset_id, m.image_id)}
                  alt={m.filename}
                  className="h-36 w-full object-cover"
                />
                <div className="space-y-1 p-3 text-xs">
                  <div className="truncate font-semibold text-slate-100">{m.filename}</div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Actual:</span>
                    <span className="font-semibold text-emerald-300">{m.actual_label}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Predicted:</span>
                    <span className="font-semibold text-rose-300">{m.predicted_label}</span>
                  </div>
                  <div className="flex justify-between font-mono text-[11px] text-slate-300">
                    <span>P(Dog): {formatPct(m.dog_probability, 1)}</span>
                    <span>P(Cat): {formatPct(m.cat_probability, 1)}</span>
                  </div>
                  <div className="pt-1 text-[11px] text-rose-300/90">{m.classification_error}</div>
                </div>
              </div>
            ))}
          </div>
        )}
      </Panel>
    </div>
  );
}
