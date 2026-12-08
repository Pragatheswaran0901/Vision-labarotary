import {
  Activity,
  CheckCircle2,
  Cpu,
  Database,
  Layers,
  ShieldCheck,
  Target,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Badge,
  Button,
  EmptyState,
  LoadingSkeleton,
  Panel,
  PanelHeader,
  StatCard,
} from "@/components/ui/Primitives";
import { formatDuration, formatFixed, formatNumber, formatPct } from "@/lib/utils";
import type { DashboardOverview, HealthResponse, ModuleId } from "@/types/api";

export function DashboardModule({
  overview,
  health,
  loading,
  onNavigate,
}: {
  overview: DashboardOverview | null;
  health: HealthResponse | null;
  loading: boolean;
  onNavigate: (id: ModuleId) => void;
}) {
  if (loading && !overview) {
    return <LoadingSkeleton rows={4} />;
  }

  if (!overview) {
    return (
      <EmptyState
        icon={<Database className="h-6 w-6" />}
        title="Backend Telemetry Unavailable"
        description="Start the FastAPI backend server on port 8000 to inspect live dataset, training, and evaluation telemetry."
      />
    );
  }

  const { dataset, model, training, latest_test_metrics: testMetrics, recent_experiments: experiments, system_health: sys } =
    overview;

  const classDistribution = [
    { name: "Cat", count: dataset.cat_count, color: "#22d3ee" },
    { name: "Dog", count: dataset.dog_count, color: "#8b5cf6" },
  ];

  const splitDistribution = [
    { name: "Train (80%)", count: dataset.train_count, color: "#10b981" },
    { name: "Val (10%)", count: dataset.val_count, color: "#f59e0b" },
    { name: "Test (10%)", count: dataset.test_count, color: "#22d3ee" },
  ];

  return (
    <div className="space-y-6">
      {/* Top KPI Grid */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Total Dataset Images"
          value={formatNumber(dataset.total_images)}
          hint={
            dataset.available
              ? `Cat: ${dataset.cat_count} | Dog: ${dataset.dog_count}`
              : "No dataset imported yet"
          }
          icon={<Database className="h-4 w-4 text-cyan-400" />}
          accent="cyan"
        />
        <StatCard
          label="80 / 10 / 10 Partitions"
          value={
            dataset.available
              ? `${dataset.train_count} / ${dataset.val_count} / ${dataset.test_count}`
              : "0 / 0 / 0"
          }
          hint="Train / Validation / Untouched Test"
          icon={<Layers className="h-4 w-4 text-emerald-400" />}
          accent="emerald"
        />
        <StatCard
          label="CNN Parameters"
          value={formatNumber(model.parameter_count)}
          hint={`${model.conv_layers} Conv2D layers · Status: ${model.status}`}
          icon={<Cpu className="h-4 w-4 text-violet-400" />}
          accent="violet"
        />
        <StatCard
          label="Latest Test Accuracy"
          value={testMetrics ? formatPct(testMetrics.accuracy) : "Not Evaluated"}
          hint={
            testMetrics
              ? `ROC-AUC: ${formatFixed(testMetrics.roc_auc)} · F1: ${formatFixed(testMetrics.f1_score)}`
              : `Training status: ${training.status}`
          }
          icon={<Target className="h-4 w-4 text-amber-400" />}
          accent="amber"
        />
      </div>

      {/* Test Metrics Summary Strip */}
      <Panel>
        <PanelHeader
          title="Latest Untouched Test-Set Metrics"
          subtitle="Computed exclusively on the held-out 10% test partition; never hardcoded."
          action={
            <div className="flex gap-2">
              {!dataset.available && (
                <Button onClick={() => onNavigate("dataset")}>Upload Dataset</Button>
              )}
              {dataset.available && !model.available && (
                <Button onClick={() => onNavigate("training")}>Train CNN</Button>
              )}
              {model.available && (
                <Button variant="secondary" onClick={() => onNavigate("performance")}>
                  Open Performance Center
                </Button>
              )}
            </div>
          }
        />

        {testMetrics ? (
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            {[
              ["Accuracy", formatPct(testMetrics.accuracy)],
              ["Precision", formatFixed(testMetrics.precision)],
              ["Recall", formatFixed(testMetrics.recall)],
              ["F1-Score", formatFixed(testMetrics.f1_score)],
              ["Specificity", formatFixed(testMetrics.specificity)],
              ["ROC-AUC", formatFixed(testMetrics.roc_auc)],
            ].map(([lbl, val]) => (
              <div
                key={lbl}
                className="rounded-lg border border-slate-800 bg-slate-900/60 p-3"
              >
                <div className="text-[11px] uppercase tracking-wider text-slate-400">{lbl}</div>
                <div className="mt-1 font-mono text-lg font-semibold text-cyan-300">{val}</div>
              </div>
            ))}
          </div>
        ) : (
          <EmptyState
            icon={<Target className="h-5 w-5" />}
            title="No Test Evaluation Recorded Yet"
            description={
              model.available
                ? "A trained checkpoint exists. Open Model Performance to evaluate it against the untouched test split."
                : "Import a Cat/Dog dataset and complete a training run to compute test-set metrics."
            }
          />
        )}
      </Panel>

      {/* Visualizations Row */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Panel>
          <PanelHeader
            title="Dataset Distribution"
            subtitle={
              dataset.available
                ? `Active version v${dataset.version_number} (${dataset.dataset_id})`
                : "Upload a ZIP or directory dataset to inspect distribution"
            }
          />
          {dataset.available ? (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div className="h-52">
                <div className="mb-1 text-xs font-medium text-slate-400">Class Balance</div>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={classDistribution}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                    <YAxis stroke="#94a3b8" fontSize={12} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        border: "1px solid #334155",
                        borderRadius: "8px",
                      }}
                    />
                    <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                      {classDistribution.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="h-52">
                <div className="mb-1 text-xs font-medium text-slate-400">Split Allocation</div>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={splitDistribution}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#94a3b8" fontSize={12} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        border: "1px solid #334155",
                        borderRadius: "8px",
                      }}
                    />
                    <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                      {splitDistribution.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          ) : (
            <EmptyState
              icon={<Database className="h-5 w-5" />}
              title="Dataset Empty"
              description="Import an authentic Cat/Dog dataset in Dataset Management to view class and split distributions."
              action={<Button onClick={() => onNavigate("dataset")}>Go to Dataset Lab</Button>}
            />
          )}
        </Panel>

        <Panel>
          <PanelHeader
            title="System Health & Training Activity"
            subtitle="Live environment diagnostics and active training telemetry"
          />
          <div className="space-y-3 text-sm">
            <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/60 px-3.5 py-2.5">
              <span className="flex items-center gap-2 text-slate-300">
                <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                Backend & SQLite Persistence
              </span>
              <Badge tone={sys.database_ok ? "emerald" : "rose"}>
                {sys.database_ok ? "Connected" : "Degraded"}
              </Badge>
            </div>
            <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/60 px-3.5 py-2.5">
              <span className="flex items-center gap-2 text-slate-300">
                <Cpu className="h-4 w-4 text-cyan-400" />
                Deep Learning Runtime
              </span>
              <span className="font-mono text-xs text-slate-300">
                {health
                  ? `Python ${health.python_version} · TF ${health.tensorflow_version} · Keras ${health.keras_version}`
                  : "—"}
              </span>
            </div>
            <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/60 px-3.5 py-2.5">
              <span className="flex items-center gap-2 text-slate-300">
                <Activity className="h-4 w-4 text-violet-400" />
                Training Pipeline Status
              </span>
              <Badge tone={training.status === "running" ? "amber" : "cyan"}>
                {training.status} ({training.current_epoch}/{training.total_epochs})
              </Badge>
            </div>
            <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/60 px-3.5 py-2.5">
              <span className="flex items-center gap-2 text-slate-300">
                <ShieldCheck className="h-4 w-4 text-emerald-400" />
                Quarantine / Deduplication
              </span>
              <span className="font-mono text-xs text-slate-300">
                Rejected: {dataset.rejected_count} · Duplicates: {dataset.duplicate_count}
              </span>
            </div>
          </div>
        </Panel>
      </div>

      {/* Recent Experiments */}
      <Panel>
        <PanelHeader
          title="Recent Experiment History"
          subtitle="Independent runs bound to exact dataset manifest hashes and .keras checkpoints"
        />
        {experiments.length === 0 ? (
          <EmptyState
            icon={<Activity className="h-5 w-5" />}
            title="No Experiments Recorded"
            description="Launch a training session in Training Control Center to record your first experiment."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-3">Experiment ID</th>
                  <th className="py-2 pr-3">Dataset</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2 pr-3">Epochs</th>
                  <th className="py-2 pr-3">Best Val Acc</th>
                  <th className="py-2 pr-3">Test Acc</th>
                  <th className="py-2">Duration</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {experiments.map((exp) => {
                  const testAcc =
                    typeof exp.test_metrics?.accuracy === "number"
                      ? formatPct(exp.test_metrics.accuracy)
                      : "—";
                  const valAcc =
                    typeof exp.val_metrics?.val_accuracy === "number"
                      ? formatPct(exp.val_metrics.val_accuracy)
                      : "—";
                  return (
                    <tr key={exp.experiment_id} className="text-slate-300">
                      <td className="py-2.5 pr-3 font-mono text-cyan-300">{exp.experiment_id}</td>
                      <td className="py-2.5 pr-3 font-mono">{exp.dataset_id}</td>
                      <td className="py-2.5 pr-3">
                        <Badge
                          tone={
                            exp.status === "completed"
                              ? "emerald"
                              : exp.status === "running"
                              ? "amber"
                              : "slate"
                          }
                        >
                          {exp.status}
                        </Badge>
                      </td>
                      <td className="py-2.5 pr-3 font-mono">
                        {exp.current_epoch}/{exp.total_epochs}
                      </td>
                      <td className="py-2.5 pr-3 font-mono">{valAcc}</td>
                      <td className="py-2.5 pr-3 font-mono">{testAcc}</td>
                      <td className="py-2.5 font-mono">{formatDuration(exp.duration_seconds)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  );
}
