import React, { useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  Cpu,
  Database,
  Eye,
  FileText,
  Image as ImageIcon,
  LayoutDashboard,
  Menu,
  RefreshCw,
  Wifi,
  WifiOff,
  X,
} from "lucide-react";
import { Badge } from "@/components/ui/Primitives";
import { cn } from "@/lib/utils";
import type { DashboardOverview, HealthResponse, ModuleId } from "@/types/api";

interface NavItem {
  id: ModuleId;
  label: string;
  icon: React.ReactNode;
}

const NAV_ITEMS: NavItem[] = [
  { id: "dashboard", label: "Executive Dashboard", icon: <LayoutDashboard className="h-4 w-4" /> },
  { id: "dataset", label: "Dataset Management", icon: <Database className="h-4 w-4" /> },
  { id: "architecture", label: "CNN Architecture", icon: <Cpu className="h-4 w-4" /> },
  { id: "training", label: "Training Center", icon: <Activity className="h-4 w-4" /> },
  { id: "performance", label: "Model Performance", icon: <BarChart3 className="h-4 w-4" /> },
  { id: "prediction", label: "Live Classification", icon: <ImageIcon className="h-4 w-4" /> },
  { id: "explainability", label: "Explainability", icon: <Eye className="h-4 w-4" /> },
  { id: "reports", label: "Report Center", icon: <FileText className="h-4 w-4" /> },
];

export function AppShell({
  activeModule,
  onSelectModule,
  health,
  overview,
  wsConnected,
  onRefresh,
  onOpenHandbook,
  children,
}: {
  activeModule: ModuleId;
  onSelectModule: (id: ModuleId) => void;
  health: HealthResponse | null;
  overview: DashboardOverview | null;
  wsConnected: boolean;
  onRefresh: () => void;
  onOpenHandbook: () => void;
  children: React.ReactNode;
}) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const backendOk = health?.status === "healthy";
  const datasetAvailable = overview?.dataset.available ?? false;
  const modelAvailable = overview?.model.available ?? false;
  const activeExp = overview?.training.experiment_id;
  const trainStatus = overview?.training.status ?? "idle";

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between p-4">
      <div>
        <div className="mb-6 flex items-center gap-3 px-2">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-cyan-400 to-violet-500 text-slate-950 font-bold shadow-md shadow-cyan-500/20">
            VL
          </div>
          <div>
            <div className="text-sm font-bold tracking-wide text-slate-100">VISION AI LAB</div>
            <div className="text-[11px] text-cyan-300/80">3-Conv2D CNN Platform</div>
          </div>
        </div>

        <nav className="space-y-1" aria-label="Laboratory Modules">
          {NAV_ITEMS.map((item) => {
            const active = activeModule === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onSelectModule(item.id);
                  setMobileOpen(false);
                }}
                className={cn(
                  "flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left text-sm font-medium transition",
                  active
                    ? "bg-cyan-500/15 text-cyan-300 border border-cyan-500/30"
                    : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200 border border-transparent"
                )}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      <div className="space-y-3 border-t border-slate-800 pt-4">
        <button
          type="button"
          onClick={() => {
            onOpenHandbook();
            setMobileOpen(false);
          }}
          className="flex w-full items-center gap-2.5 rounded-lg border border-violet-500/30 bg-violet-500/10 px-3 py-2 text-xs font-medium text-violet-200 transition hover:bg-violet-500/20"
        >
          <BookOpen className="h-4 w-4 text-violet-400" />
          <span>CNN Math Handbook</span>
        </button>

        <div className="rounded-lg bg-slate-900/70 p-3 text-[11px] text-slate-400">
          <div className="flex justify-between">
            <span>Architecture</span>
            <span className="font-mono text-slate-200">3× Conv2D</span>
          </div>
          <div className="mt-1 flex justify-between">
            <span>Trainable Params</span>
            <span className="font-mono text-cyan-300">4,287,809</span>
          </div>
          <div className="mt-1 flex justify-between">
            <span>Runtime</span>
            <span className="font-mono text-slate-300">
              {health ? `TF ${health.tensorflow_version}` : "Connecting..."}
            </span>
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-[#080c14] text-slate-100">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 border-r border-slate-800/80 bg-[#0b111e] lg:block">
        {sidebarContent}
      </aside>

      {/* Mobile Sidebar Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/70" onClick={() => setMobileOpen(false)} />
          <aside className="relative z-10 w-64 border-r border-slate-800 bg-[#0b111e]">
            <button
              type="button"
              aria-label="Close navigation"
              onClick={() => setMobileOpen(false)}
              className="absolute right-3 top-3 rounded-lg p-1 text-slate-400 hover:bg-slate-800"
            >
              <X className="h-5 w-5" />
            </button>
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main Column */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 bg-[#0b111e]/90 px-4 py-3 backdrop-blur-md lg:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              aria-label="Open navigation"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-slate-800 p-2 text-slate-300 hover:bg-slate-800 lg:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div>
              <h1 className="text-sm font-semibold text-slate-100 sm:text-base">
                Vision AI Laboratory
              </h1>
              <p className="text-xs text-slate-400">
                Deep Learning Image Classification & CNN Analysis Platform
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={backendOk ? "emerald" : "rose"}>
              <span
                className={cn("h-1.5 w-1.5 rounded-full", backendOk ? "bg-emerald-400" : "bg-rose-400")}
              />
              Backend: {backendOk ? "Online" : "Offline"}
            </Badge>
            <Badge tone={datasetAvailable ? "cyan" : "slate"}>
              Dataset: {datasetAvailable ? `v${overview?.dataset.version_number}` : "None"}
            </Badge>
            <Badge tone={modelAvailable ? "violet" : "slate"}>
              Model: {modelAvailable ? "Trained" : "Untrained"}
            </Badge>
            {activeExp && (
              <Badge tone={trainStatus === "running" ? "amber" : "slate"}>
                Exp: {activeExp.slice(0, 14)} ({trainStatus})
              </Badge>
            )}
            <Badge tone={wsConnected ? "emerald" : "slate"}>
              {wsConnected ? <Wifi className="h-3 w-3" /> : <WifiOff className="h-3 w-3" />}
              WS
            </Badge>
            <button
              type="button"
              onClick={onRefresh}
              title="Refresh workspace state"
              className="rounded-lg border border-slate-700 bg-slate-800/70 p-1.5 text-slate-300 transition hover:bg-slate-700"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>
        </header>

        <main className="flex-1 p-4 lg:p-6">{children}</main>
      </div>
    </div>
  );
}
