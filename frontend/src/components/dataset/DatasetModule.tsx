import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  Download,
  FolderOpen,
  ShieldCheck,
  Upload,
} from "lucide-react";
import { api } from "@/api/client";
import {
  Badge,
  Button,
  EmptyState,
  ErrorBanner,
  Panel,
  PanelHeader,
  StatCard,
} from "@/components/ui/Primitives";
import { formatNumber } from "@/lib/utils";
import type {
  DatasetImagesResponse,
  DatasetOverview,
  DatasetSplitsResponse,
  DatasetValidationResponse,
} from "@/types/api";

export function DatasetModule({
  onDatasetChanged,
  notify,
}: {
  onDatasetChanged: () => void;
  notify: (tone: "success" | "error" | "info", message: string) => void;
}) {
  const [versions, setVersions] = useState<DatasetOverview[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [overview, setOverview] = useState<DatasetOverview | null>(null);
  const [splits, setSplits] = useState<DatasetSplitsResponse | null>(null);
  const [validation, setValidation] = useState<DatasetValidationResponse | null>(null);
  const [gallery, setGallery] = useState<DatasetImagesResponse | null>(null);

  const [splitFilter, setSplitFilter] = useState<string>("");
  const [labelFilter, setLabelFilter] = useState<string>("");
  const [statusFilter, setStatusFilter] = useState<string>("accepted");
  const [page, setPage] = useState(1);

  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number>(0);
  const [attribution, setAttribution] = useState("");
  const [dirPath, setDirPath] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [previewItem, setPreviewItem] = useState<{ url: string; title: string } | null>(null);

  const loadVersionsAndOverview = async (targetId?: string) => {
    try {
      const { datasets } = await api.listDatasetVersions();
      setVersions(datasets);
      const chosenId = targetId || selectedId || datasets[0]?.dataset_id || "";
      if (!chosenId) {
        setOverview(null);
        setSplits(null);
        setGallery(null);
        return;
      }
      setSelectedId(chosenId);
      const [ov, sp] = await Promise.all([
        api.getDatasetOverview(chosenId),
        api.getDatasetSplits(chosenId),
      ]);
      setOverview(ov);
      setSplits(sp);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load dataset.");
    }
  };

  const loadGallery = async (dsId: string, pg: number) => {
    if (!dsId) return;
    try {
      const res = await api.getDatasetImages({
        datasetId: dsId,
        split: statusFilter === "accepted" ? splitFilter || undefined : undefined,
        label: labelFilter || undefined,
        status: statusFilter,
        page: pg,
        pageSize: 12,
      });
      setGallery(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load gallery.");
    }
  };

  useEffect(() => {
    void loadVersionsAndOverview();
  }, []);

  useEffect(() => {
    if (selectedId) {
      void loadGallery(selectedId, page);
    }
  }, [selectedId, splitFilter, labelFilter, statusFilter, page]);

  const handleZipUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg(null);
    setUploading(true);
    setUploadProgress(20);
    try {
      const progressTimer = window.setInterval(() => {
        setUploadProgress((p) => (p < 85 ? p + 12 : p));
      }, 250);
      const res = await api.uploadDatasetZip(file, attribution);
      window.clearInterval(progressTimer);
      setUploadProgress(100);
      notify(
        "success",
        `Dataset v${res.version_number} imported: ${res.total_accepted} accepted, ${res.total_duplicates} duplicates, ${res.total_rejected} rejected.`
      );
      await loadVersionsAndOverview(res.dataset_id);
      onDatasetChanged();
    } catch (err) {
      const msg = err instanceof Error ? err.message : "ZIP upload failed.";
      setErrorMsg(msg);
      notify("error", msg);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  const handleDirectoryImport = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!dirPath.trim()) return;
    setErrorMsg(null);
    setUploading(true);
    try {
      const res = await api.importDatasetDirectory(dirPath.trim(), undefined, attribution);
      notify("success", `Imported directory as dataset v${res.version_number}.`);
      setDirPath("");
      await loadVersionsAndOverview(res.dataset_id);
      onDatasetChanged();
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Directory import failed.";
      setErrorMsg(msg);
      notify("error", msg);
    } finally {
      setUploading(false);
    }
  };

  const handleValidate = async () => {
    if (!selectedId) return;
    try {
      const res = await api.validateDataset(selectedId);
      setValidation(res);
      notify(
        res.valid ? "success" : "error",
        res.valid
          ? `Verified ${res.verified_files} files with 0 cross-split overlaps.`
          : `Validation found ${res.issues.length} issue(s).`
      );
    } catch (err) {
      notify("error", err instanceof Error ? err.message : "Validation failed.");
    }
  };

  return (
    <div className="space-y-6">
      {errorMsg && <ErrorBanner message={errorMsg} />}

      {/* Ingestion Controls */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Panel>
          <PanelHeader
            title="Upload ZIP Dataset"
            subtitle="Expected structure: dataset/Cat/*.jpg|png and dataset/Dog/*.jpg|png (min 10 per class)."
          />
          <div className="space-y-3">
            <input
              type="text"
              value={attribution}
              onChange={(e) => setAttribution(e.target.value)}
              placeholder="Optional dataset attribution / license note"
              className="w-full rounded-lg border border-slate-700 bg-slate-900/80 px-3 py-2 text-sm text-slate-200 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
            />
            <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-900/40 px-4 py-6 text-center transition hover:border-cyan-500/60">
              <Upload className="mb-2 h-6 w-6 text-cyan-400" />
              <span className="text-sm font-medium text-slate-200">
                {uploading ? "Ingesting & Deduplicating..." : "Select Cat/Dog .zip Archive"}
              </span>
              <span className="mt-1 text-xs text-slate-400">
                Automatic integrity checks, SHA-256 deduplication, and 80/10/10 split
              </span>
              <input
                type="file"
                accept=".zip"
                disabled={uploading}
                onChange={handleZipUpload}
                className="hidden"
              />
            </label>
            {uploading && (
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full bg-cyan-400 transition-all duration-300"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
            )}
          </div>
        </Panel>

        <Panel>
          <PanelHeader
            title="Import Local Directory"
            subtitle="Server-accessible directory containing Cat/ and Dog/ subdirectories."
          />
          <form onSubmit={handleDirectoryImport} className="space-y-3">
            <input
              type="text"
              value={dirPath}
              onChange={(e) => setDirPath(e.target.value)}
              placeholder="e.g. D:\datasets\cats_vs_dogs"
              className="w-full rounded-lg border border-slate-700 bg-slate-900/80 px-3 py-2 text-sm font-mono text-slate-200 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
            />
            <div className="flex flex-wrap items-center gap-2">
              <Button type="submit" disabled={uploading || !dirPath.trim()}>
                <FolderOpen className="h-4 w-4" />
                Import Directory
              </Button>
              {versions.length > 0 && (
                <select
                  aria-label="Select dataset version"
                  value={selectedId}
                  onChange={(e) => {
                    setPage(1);
                    void loadVersionsAndOverview(e.target.value);
                  }}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-200"
                >
                  {versions.map((v) => (
                    <option key={v.dataset_id} value={v.dataset_id}>
                      v{v.version_number} · {v.source_name} ({v.total_accepted} imgs)
                    </option>
                  ))}
                </select>
              )}
            </div>
          </form>
        </Panel>
      </div>

      {/* Overview & Split Visualization */}
      {!overview ? (
        <EmptyState
          icon={<Database className="h-6 w-6" />}
          title="No Dataset Imported"
          description="Upload a ZIP archive or import a local folder with Cat/ and Dog/ images to inspect validation statistics and partitions."
        />
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <StatCard
              label="Accepted Unique"
              value={formatNumber(overview.total_accepted)}
              hint={`Cat: ${overview.cat_count} · Dog: ${overview.dog_count}`}
              accent="emerald"
            />
            <StatCard
              label="Quarantined Rejected"
              value={formatNumber(overview.total_rejected)}
              hint="Corrupted / unsupported files"
              accent="rose"
            />
            <StatCard
              label="Duplicates Removed"
              value={formatNumber(overview.total_duplicates)}
              hint="Caught prior to splitting"
              accent="amber"
            />
            <StatCard
              label="Class Balance Ratio"
              value={overview.class_balance_ratio.toFixed(3)}
              hint={`Manifest: ${overview.manifest_hash.slice(0, 12)}...`}
              accent="cyan"
            />
          </div>

          <Panel>
            <PanelHeader
              title="Deterministic 80 / 10 / 10 Stratified Partitions"
              subtitle={`Random State: ${splits?.random_state ?? 42} · Zero Data Leakage Guaranteed`}
              action={
                <div className="flex flex-wrap gap-2">
                  <Button variant="secondary" onClick={handleValidate}>
                    <ShieldCheck className="h-4 w-4 text-emerald-400" />
                    Validate Integrity
                  </Button>
                  <a
                    href={api.manifestDownloadUrl(overview.dataset_id)}
                    className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-sm text-slate-200 hover:bg-slate-700"
                  >
                    <Download className="h-4 w-4 text-cyan-400" />
                    Manifest JSON
                  </a>
                </div>
              }
            />

            {/* Visual 80/10/10 bar */}
            <div className="mb-4 flex h-5 w-full overflow-hidden rounded-full bg-slate-800 text-[11px] font-semibold">
              <div
                className="flex items-center justify-center bg-emerald-500/80 text-slate-950"
                style={{ width: "80%" }}
              >
                Train 80% ({overview.train_count})
              </div>
              <div
                className="flex items-center justify-center bg-amber-400/80 text-slate-950"
                style={{ width: "10%" }}
              >
                Val 10%
              </div>
              <div
                className="flex items-center justify-center bg-cyan-400/80 text-slate-950"
                style={{ width: "10%" }}
              >
                Test 10%
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              {(["train", "val", "test"] as const).map((sp) => (
                <div
                  key={sp}
                  className="rounded-lg border border-slate-800 bg-slate-900/60 p-3.5"
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                      {sp === "val" ? "Validation" : sp === "test" ? "Untouched Test" : "Training"}
                    </span>
                    <Badge tone={sp === "test" ? "cyan" : sp === "val" ? "amber" : "emerald"}>
                      {overview.splits[sp].total} images
                    </Badge>
                  </div>
                  <div className="mt-2 flex justify-between font-mono text-xs text-slate-400">
                    <span>Cat: {overview.splits[sp].cat}</span>
                    <span>Dog: {overview.splits[sp].dog}</span>
                  </div>
                </div>
              ))}
            </div>

            {splits && (
              <div className="mt-4 flex flex-wrap items-center gap-3 text-xs">
                <Badge tone={splits.leakage_free ? "emerald" : "rose"}>
                  {splits.leakage_free ? (
                    <CheckCircle2 className="h-3.5 w-3.5" />
                  ) : (
                    <AlertTriangle className="h-3.5 w-3.5" />
                  )}
                  Cross-Split Hash Overlaps: {splits.cross_split_hash_overlaps}
                </Badge>
                {validation && (
                  <Badge tone={validation.valid ? "emerald" : "rose"}>
                    Verified Files: {validation.verified_files} · Missing: {validation.missing_files} ·
                    Corrupted: {validation.corrupted_or_modified_files}
                  </Badge>
                )}
              </div>
            )}
          </Panel>

          {/* Image Gallery & Quarantine Inspector */}
          <Panel>
            <PanelHeader
              title="Dataset Gallery & Quarantine Inspector"
              subtitle="Browse accepted split samples or inspect rejected and duplicate items."
              action={
                <div className="flex flex-wrap gap-2">
                  <select
                    aria-label="Filter status"
                    value={statusFilter}
                    onChange={(e) => {
                      setPage(1);
                      setStatusFilter(e.target.value);
                    }}
                    className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200"
                  >
                    <option value="accepted">Accepted</option>
                    <option value="duplicate">Quarantined: Duplicates</option>
                    <option value="rejected">Quarantined: Rejected</option>
                  </select>
                  {statusFilter === "accepted" && (
                    <select
                      aria-label="Filter split"
                      value={splitFilter}
                      onChange={(e) => {
                        setPage(1);
                        setSplitFilter(e.target.value);
                      }}
                      className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200"
                    >
                      <option value="">All Splits</option>
                      <option value="train">Train</option>
                      <option value="val">Validation</option>
                      <option value="test">Test</option>
                    </select>
                  )}
                  <select
                    aria-label="Filter class"
                    value={labelFilter}
                    onChange={(e) => {
                      setPage(1);
                      setLabelFilter(e.target.value);
                    }}
                    className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200"
                  >
                    <option value="">All Classes</option>
                    <option value="Cat">Cat</option>
                    <option value="Dog">Dog</option>
                  </select>
                </div>
              }
            />

            {!gallery || gallery.items.length === 0 ? (
              <div className="py-8 text-center text-sm text-slate-400">
                No items match the selected filter.
              </div>
            ) : (
              <>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6">
                  {gallery.items.map((item) => {
                    const imgUrl = api.datasetImageFileUrl(item.dataset_id, item.image_id);
                    return (
                      <div
                        key={item.image_id}
                        className="overflow-hidden rounded-lg border border-slate-800 bg-slate-900/70"
                      >
                        {item.status === "accepted" ? (
                          <button
                            type="button"
                            onClick={() =>
                              setPreviewItem({ url: imgUrl, title: `${item.filename} (${item.label})` })
                            }
                            className="block w-full overflow-hidden bg-slate-950"
                          >
                            <img
                              src={imgUrl}
                              alt={item.filename}
                              className="h-28 w-full object-cover transition hover:scale-105"
                              loading="lazy"
                            />
                          </button>
                        ) : (
                          <div className="flex h-28 items-center justify-center bg-slate-950 px-2 text-center text-[11px] text-rose-300">
                            {item.reason || item.status}
                          </div>
                        )}
                        <div className="p-2 text-[11px]">
                          <div className="truncate font-medium text-slate-200">{item.filename}</div>
                          <div className="mt-1 flex items-center justify-between text-slate-400">
                            <span>{item.label || "—"}</span>
                            <span className="font-mono uppercase">{item.split || item.status}</span>
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>

                <div className="mt-4 flex items-center justify-between text-xs text-slate-400">
                  <span>
                    Showing page {gallery.page} ({gallery.total} total)
                  </span>
                  <div className="flex gap-2">
                    <Button
                      variant="secondary"
                      disabled={page <= 1}
                      onClick={() => setPage((p) => Math.max(1, p - 1))}
                    >
                      Previous
                    </Button>
                    <Button
                      variant="secondary"
                      disabled={page * gallery.page_size >= gallery.total}
                      onClick={() => setPage((p) => p + 1)}
                    >
                      Next
                    </Button>
                  </div>
                </div>
              </>
            )}
          </Panel>
        </>
      )}

      {/* Lightbox preview */}
      {previewItem && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4"
          onClick={() => setPreviewItem(null)}
        >
          <div className="lab-panel max-w-lg rounded-xl p-4" onClick={(e) => e.stopPropagation()}>
            <div className="mb-2 text-sm font-medium text-slate-200">{previewItem.title}</div>
            <img src={previewItem.url} alt={previewItem.title} className="max-h-[70vh] rounded-lg" />
          </div>
        </div>
      )}
    </div>
  );
}
