import { useCallback, useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { api } from "@/api/client";
import { ArchitectureModule } from "@/components/architecture/ArchitectureModule";
import { DashboardModule } from "@/components/dashboard/DashboardModule";
import { DatasetModule } from "@/components/dataset/DatasetModule";
import { ExplainabilityModule } from "@/components/explainability/ExplainabilityModule";
import { MathHandbookModal } from "@/components/handbook/MathHandbookModal";
import { AppShell } from "@/components/layout/AppShell";
import { PerformanceModule } from "@/components/performance/PerformanceModule";
import { PredictionModule } from "@/components/prediction/PredictionModule";
import { ReportsModule } from "@/components/reports/ReportsModule";
import { TrainingModule } from "@/components/training/TrainingModule";
import { ToastStack, type ToastItem } from "@/components/ui/Primitives";
import type { DashboardOverview, HealthResponse, ModuleId } from "@/types/api";

export function App() {
  const [activeModule, setActiveModule] = useState<ModuleId>("dashboard");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [overview, setOverview] = useState<DashboardOverview | null>(null);
  const [loadingOverview, setLoadingOverview] = useState(true);
  const [wsConnected, setWsConnected] = useState(false);
  const [handbookOpen, setHandbookOpen] = useState(false);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const notify = useCallback((tone: ToastItem["tone"], message: string) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev, { id, tone, message }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 5000);
  }, []);

  const refreshAll = useCallback(async () => {
    setLoadingOverview(true);
    try {
      const [h, ov] = await Promise.all([api.getHealth(), api.getDashboardOverview()]);
      setHealth(h);
      setOverview(ov);
    } catch {
      // keep last known state or show offline badge
    } finally {
      setLoadingOverview(false);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  const renderModule = () => {
    switch (activeModule) {
      case "dashboard":
        return (
          <DashboardModule
            overview={overview}
            health={health}
            loading={loadingOverview}
            onNavigate={setActiveModule}
          />
        );
      case "dataset":
        return <DatasetModule onDatasetChanged={() => void refreshAll()} notify={notify} />;
      case "architecture":
        return <ArchitectureModule />;
      case "training":
        return (
          <TrainingModule
            onTrainingStateChange={() => void refreshAll()}
            onWsStatusChange={setWsConnected}
            notify={notify}
          />
        );
      case "performance":
        return <PerformanceModule notify={notify} />;
      case "prediction":
        return <PredictionModule notify={notify} />;
      case "explainability":
        return <ExplainabilityModule notify={notify} />;
      case "reports":
        return <ReportsModule />;
    }
  };

  return (
    <AppShell
      activeModule={activeModule}
      onSelectModule={setActiveModule}
      health={health}
      overview={overview}
      wsConnected={wsConnected}
      onRefresh={() => void refreshAll()}
      onOpenHandbook={() => setHandbookOpen(true)}
    >
      <AnimatePresence mode="wait">
        <motion.div
          key={activeModule}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -4 }}
          transition={{ duration: 0.16 }}
        >
          {renderModule()}
        </motion.div>
      </AnimatePresence>

      <MathHandbookModal open={handbookOpen} onClose={() => setHandbookOpen(false)} />
      <ToastStack
        toasts={toasts}
        onDismiss={(id) => setToasts((prev) => prev.filter((t) => t.id !== id))}
      />
    </AppShell>
  );
}

export default App;
