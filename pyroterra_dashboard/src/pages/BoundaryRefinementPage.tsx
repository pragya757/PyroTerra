import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Download,
  FileJson,
  FileSpreadsheet,
  Play,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Trash2,
} from "lucide-react";
import { CohortRefinementSection } from "../components/CohortRefinementSection";
import { StudyAreaMap, type RasterOverlayLayer } from "../components/StudyAreaMap";
import { api } from "../services/apiClient";
import type { RefinementParams, RefinementRecord, RefinementSource } from "../types/pyroterra";

const DEFAULT_PARAMS: RefinementParams = {
  min_component_pixels: 16,
  component_connectivity: 8,
  opening_radius: 0,
  closing_radius: 1,
  fill_holes: true,
  max_hole_pixels: 250,
  smooth_radius: 1,
  smooth_iterations: 1,
  boundary_tolerance_px: 2,
};

const MODEL_LABELS: Record<string, string> = {
  siamese_unet: "A1 — Siamese U-Net",
  a3_terrain_film: "A3 — Terrain FiLM",
  wst_mtunet: "A5 — WST-MTUNet",
  a7_wst_mtunet_v2: "A7 — WST-MTUNet Lite",
  mtu_net: "MTU-Net",
};

function fmtMetric(v: number | null | undefined, digits = 4): string {
  return v === null || v === undefined ? "—" : v.toFixed(digits);
}

function fmtDelta(v: number | null | undefined, lowerIsBetter = false): { text: string; cls: string } {
  if (v === null || v === undefined) return { text: "—", cls: "text-[#8fa197]" };
  if (Math.abs(v) < 1e-6) return { text: "0.0000", cls: "text-[#a6b4ac]" };
  const improved = lowerIsBetter ? v < 0 : v > 0;
  return {
    text: `${v > 0 ? "+" : ""}${v.toFixed(4)}`,
    cls: improved ? "text-emerald-300 font-semibold" : "text-rose-300 font-semibold",
  };
}

function splitBadge(split: string | undefined): { label: string; cls: string } {
  const s = (split ?? "unknown").toLowerCase();
  if (s === "val") return { label: "VALIDATION SPLIT", cls: "border-emerald-500/45 bg-emerald-500/15 text-emerald-300" };
  if (s === "train") return { label: "TRAINING SPLIT", cls: "border-rose-500/55 bg-rose-500/20 text-rose-200" };
  if (s === "test") return { label: "LOCKED TEST SPLIT", cls: "border-purple-500/55 bg-purple-500/20 text-purple-200" };
  return { label: "SPLIT UNKNOWN", cls: "border-[#94ad9e]/35 bg-white/5 text-[#c6d3cb]" };
}

export function BoundaryRefinementPage() {
  const [sources, setSources] = useState<RefinementSource[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState<string>("");
  const [selectedModelId, setSelectedModelId] = useState<string>("");
  const [selectedResultId, setSelectedResultId] = useState<string>("");
  const [params, setParams] = useState<RefinementParams>({ ...DEFAULT_PARAMS });
  const [runLabel, setRunLabel] = useState<string>("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<RefinementRecord[]>([]);
  const [active, setActive] = useState<RefinementRecord | null>(null);
  const [opacity, setOpacity] = useState(0.85);

  const loadSources = useCallback(async () => {
    try {
      const r = await api.listRefinementSources();
      setSources(r.sources);
      if (r.sources.length > 0 && !selectedResultId) {
        const first = r.sources[0];
        setSelectedProjectId(first.project_id);
        setSelectedModelId(first.model_id);
        setSelectedResultId(first.result_id);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load prediction sources.");
    }
  }, [selectedResultId]);

  const loadHistory = useCallback(async (resultId: string) => {
    if (!resultId) {
      setHistory([]);
      setActive(null);
      return;
    }
    try {
      const r = await api.listRefinements(resultId);
      setHistory(r.refinements);
      setActive((prev) => (prev && r.refinements.some((x) => x.id === prev.id) ? prev : r.refinements[0] ?? null));
    } catch {
      setHistory([]);
    }
  }, []);

  useEffect(() => {
    void loadSources();
  }, [loadSources]);

  useEffect(() => {
    void loadHistory(selectedResultId);
  }, [selectedResultId, loadHistory]);

  const projects = useMemo(() => {
    const map = new Map<string, string>();
    for (const s of sources) map.set(s.project_id, s.project_name);
    return Array.from(map.entries()).map(([id, name]) => ({ id, name }));
  }, [sources]);

  const availableModels = useMemo(() => {
    const set = new Set(sources.filter((s) => !selectedProjectId || s.project_id === selectedProjectId).map((s) => s.model_id));
    return Array.from(set);
  }, [sources, selectedProjectId]);

  const filteredResults = useMemo(
    () =>
      sources.filter(
        (s) => (!selectedProjectId || s.project_id === selectedProjectId) && (!selectedModelId || s.model_id === selectedModelId)
      ),
    [sources, selectedProjectId, selectedModelId]
  );

  const selectedSource = useMemo(() => sources.find((s) => s.result_id === selectedResultId) ?? null, [sources, selectedResultId]);

  const handleProjectChange = (pid: string) => {
    setSelectedProjectId(pid);
    const matching = sources.filter((s) => s.project_id === pid);
    if (matching.length > 0) {
      setSelectedModelId(matching[0].model_id);
      setSelectedResultId(matching[0].result_id);
    } else {
      setSelectedModelId("");
      setSelectedResultId("");
    }
  };

  const handleModelChange = (mid: string) => {
    setSelectedModelId(mid);
    const matching = sources.filter((s) => (!selectedProjectId || s.project_id === selectedProjectId) && s.model_id === mid);
    setSelectedResultId(matching[0]?.result_id ?? "");
  };

  const handleRun = async () => {
    if (!selectedResultId) return;
    setRunning(true);
    setError(null);
    try {
      const rec = await api.runRefinement({
        source_result_id: selectedResultId,
        params,
        label: runLabel.trim() || undefined,
      });
      setHistory((prev) => [rec, ...prev]);
      setActive(rec);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Refinement failed.");
    } finally {
      setRunning(false);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteRefinement(id);
      setHistory((prev) => {
        const next = prev.filter((x) => x.id !== id);
        if (active?.id === id) setActive(next[0] ?? null);
        return next;
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to delete refinement.");
    }
  };

  const origOverlays = useMemo<RasterOverlayLayer[]>(() => {
    if (!active?.bounds_wgs84) return [];
    const preCoords = (active.artifacts.pre_fire_corners_wgs84 as [number, number][] | null) ?? active.bounds_wgs84;
    const list: RasterOverlayLayer[] = [];
    if (active.urls.pre_fire_preview_url) list.push({ id: "pre", label: "Pre-Fire", url: api.assetUrl(active.urls.pre_fire_preview_url), coordinates: preCoords, opacity: 1.0, visible: true });
    if (active.urls.post_fire_preview_url) list.push({ id: "post", label: "Post-Fire", url: api.assetUrl(active.urls.post_fire_preview_url), coordinates: preCoords, opacity: 1.0, visible: false });
    if (active.urls.reference_mask_png) list.push({ id: "ref", label: "Reference GT", url: api.assetUrl(active.urls.reference_mask_png), coordinates: active.bounds_wgs84, opacity: 0.75, visible: false });
    list.push({ id: "orig", label: "Original Prediction", url: api.assetUrl(active.urls.original_mask_png), coordinates: active.bounds_wgs84, opacity: 1.0, visible: true });
    return list;
  }, [active]);

  const refiOverlays = useMemo<RasterOverlayLayer[]>(() => {
    if (!active?.bounds_wgs84) return [];
    const preCoords = (active.artifacts.pre_fire_corners_wgs84 as [number, number][] | null) ?? active.bounds_wgs84;
    const list: RasterOverlayLayer[] = [];
    if (active.urls.pre_fire_preview_url) list.push({ id: "pre", label: "Pre-Fire", url: api.assetUrl(active.urls.pre_fire_preview_url), coordinates: preCoords, opacity: 1.0, visible: true });
    if (active.urls.post_fire_preview_url) list.push({ id: "post", label: "Post-Fire", url: api.assetUrl(active.urls.post_fire_preview_url), coordinates: preCoords, opacity: 1.0, visible: false });
    if (active.urls.reference_mask_png) list.push({ id: "ref", label: "Reference GT", url: api.assetUrl(active.urls.reference_mask_png), coordinates: active.bounds_wgs84, opacity: 0.75, visible: false });
    list.push({ id: "refi", label: "Refined Post-Processed", url: api.assetUrl(active.urls.refined_mask_png), coordinates: active.bounds_wgs84, opacity: 1.0, visible: true });
    return list;
  }, [active]);

  const diffOverlays = useMemo<RasterOverlayLayer[]>(() => {
    if (!active?.bounds_wgs84) return [];
    const preCoords = (active.artifacts.pre_fire_corners_wgs84 as [number, number][] | null) ?? active.bounds_wgs84;
    const list: RasterOverlayLayer[] = [];
    if (active.urls.post_fire_preview_url) list.push({ id: "post", label: "Post-Fire", url: api.assetUrl(active.urls.post_fire_preview_url), coordinates: preCoords, opacity: 0.85, visible: true });
    if (active.urls.reference_mask_png) list.push({ id: "ref", label: "Reference GT", url: api.assetUrl(active.urls.reference_mask_png), coordinates: active.bounds_wgs84, opacity: 0.55, visible: false });
    list.push({ id: "diff", label: "Pixel Change Overlay", url: api.assetUrl(active.urls.diff_overlay_png), coordinates: active.bounds_wgs84, opacity: 1.0, visible: true });
    return list;
  }, [active]);

  const metricRows = active?.metrics
    ? [
        { key: "dice_f1", label: "Dice / F1", lower: false },
        { key: "iou", label: "IoU", lower: false },
        { key: "precision", label: "Precision", lower: false },
        { key: "recall", label: "Recall", lower: false },
        { key: "boundary_f1", label: `Boundary F1 (tol=${active.metrics.before.tolerance_px} px)`, lower: false },
        { key: "boundary_precision", label: "Boundary Precision", lower: false },
        { key: "boundary_recall", label: "Boundary Recall", lower: false },
        { key: "fp_rate", label: "False Positive Rate", lower: true },
      ]
    : [];

  return (
    <div className="pyro-fade-in space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="mb-2 flex flex-wrap items-center gap-2 text-[11px] font-semibold uppercase tracking-wider">
            <span className="inline-flex items-center gap-1 rounded-full border border-sky-500/40 bg-sky-500/12 px-2.5 py-0.5 text-sky-300">
              <ShieldCheck className="h-3.5 w-3.5" /> Module 1 · Post-Processing Only
            </span>
            <span className="rounded-full border border-[#ff6a1a]/45 bg-[#ff6a1a]/14 px-2.5 py-0.5 text-[#ffd2b5]">
              Originals Never Overwritten
            </span>
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Burned-Area Boundary Refinement</h1>
          <p className="mt-1 max-w-3xl text-sm text-[#a6b4ac]">
            Apply configurable, reference-independent geospatial post-processing to existing frozen prediction GeoTIFFs. Compare original model
            predictions against post-processed masks side by side, inspect pixel-change overlays, and export georeferenced GeoTIFF / GeoJSON.
          </p>
        </div>
      </div>

      {/* Safeguard banner */}
      <div className="flex items-start gap-3 rounded-xl border border-amber-500/35 bg-amber-500/10 px-4 py-3 text-xs text-amber-100">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
        <p>
          <strong>Scientific Safeguard:</strong> Refinement runs strictly independently of any reference mask. Reference masks (when present) are
          loaded <em>after</em> refinement solely to compute evaluation deltas. Never claim improvement unless Dice, IoU, or Boundary F1 actually increase.
          Only real persisted prediction GeoTIFFs appear below (no demo data); A3/A7 appear automatically once run through the dashboard pipeline.
        </p>
      </div>

      {error && <div className="rounded-xl border border-[#e0483a]/45 bg-[#e0483a]/12 px-4 py-3 text-xs text-[#ffb0a8]">{error}</div>}

      {/* Selector + Parameter Panel */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="pyro-card space-y-4 p-4 xl:col-span-4">
          <h2 className="inline-flex items-center gap-1.5 text-sm font-semibold text-white">
            <SlidersHorizontal className="h-4 w-4 text-[#ff8e47]" /> Source Selection &amp; Parameters
          </h2>

          <div className="space-y-3 text-xs">
            <label className="block space-y-1">
              <span className="text-[#a6b4ac]">Project</span>
              <select
                value={selectedProjectId}
                onChange={(e) => handleProjectChange(e.target.value)}
                className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 text-white"
              >
                {projects.map((p) => (
                  <option key={p.id} value={p.id}>{p.name}</option>
                ))}
              </select>
            </label>

            <div className="grid grid-cols-2 gap-2">
              <label className="block space-y-1">
                <span className="text-[#a6b4ac]">Model</span>
                <select
                  value={selectedModelId}
                  onChange={(e) => handleModelChange(e.target.value)}
                  className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2 text-white"
                >
                  {availableModels.map((m) => (
                    <option key={m} value={m}>{MODEL_LABELS[m] ?? m}</option>
                  ))}
                </select>
              </label>

              <label className="block space-y-1">
                <span className="text-[#a6b4ac]">Prediction Result</span>
                <select
                  value={selectedResultId}
                  onChange={(e) => setSelectedResultId(e.target.value)}
                  className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2 text-white"
                >
                  {filteredResults.map((r) => (
                    <option key={r.result_id} value={r.result_id}>
                      {r.result_id} (S{r.seed} · {(r.provenance?.split ?? "unknown").toUpperCase()})
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {selectedSource && (
              <div className="space-y-1.5 rounded-lg border border-[#94ad9e]/18 bg-white/[0.02] p-2.5 text-[11px] text-[#c6d3cb]">
                <div className="flex items-center justify-between">
                  <span>Source Split</span>
                  <span className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${splitBadge(selectedSource.provenance?.split).cls}`}>
                    {splitBadge(selectedSource.provenance?.split).label}
                  </span>
                </div>
                {selectedSource.provenance?.sample_id && (
                  <div className="flex justify-between gap-2">
                    <span>Sample</span>
                    <span className="truncate font-mono text-[10px] text-white" title={selectedSource.provenance.sample_id}>{selectedSource.provenance.sample_id}</span>
                  </div>
                )}
                <div className="flex justify-between"><span>CRS / Shape</span><span className="font-mono text-white">{selectedSource.crs ?? "None"} · {selectedSource.shape[1]}×{selectedSource.shape[0]}</span></div>
                <div className="flex justify-between"><span>Original Burned</span><span className="font-mono text-white">{selectedSource.burned_pixels.toLocaleString()} px ({selectedSource.burned_area_ha ?? "—"} ha)</span></div>
                <div className="flex justify-between">
                  <span>Reference Mask</span>
                  <span className={selectedSource.has_reference_mask ? "text-emerald-300 font-semibold" : "text-amber-300"}>
                    {selectedSource.has_reference_mask ? "Available (Eval Only)" : "None (Stats Only)"}
                  </span>
                </div>
              </div>
            )}

            {/* Presets */}
            <div className="flex flex-wrap gap-1.5">
              <button type="button" onClick={() => setParams({ min_component_pixels: 0, component_connectivity: 8, opening_radius: 0, closing_radius: 0, fill_holes: false, max_hole_pixels: 0, smooth_radius: 0, smooth_iterations: 0, boundary_tolerance_px: 2 })} className="rounded border border-[#94ad9e]/25 bg-[#090d0b] px-2 py-1 text-[10px] text-[#c6d3cb] hover:text-white">No-Op Baseline</button>
              <button type="button" onClick={() => setParams({ min_component_pixels: 16, component_connectivity: 8, opening_radius: 0, closing_radius: 0, fill_holes: false, max_hole_pixels: 0, smooth_radius: 0, smooth_iterations: 0, boundary_tolerance_px: 2 })} className="rounded border border-[#94ad9e]/25 bg-[#090d0b] px-2 py-1 text-[10px] text-[#c6d3cb] hover:text-white">Noise Cleanup</button>
              <button type="button" onClick={() => setParams({ ...DEFAULT_PARAMS })} className="rounded border border-[#94ad9e]/25 bg-[#090d0b] px-2 py-1 text-[10px] text-[#c6d3cb] hover:text-white">Fill &amp; Smooth</button>
            </div>

            <div className="grid grid-cols-2 gap-2.5 pt-1">
              <label className="space-y-1">
                <span className="text-[#a6b4ac]">Min Component (px)</span>
                <input type="number" min={0} max={5000} value={params.min_component_pixels} onChange={(e) => setParams({ ...params, min_component_pixels: Number(e.target.value) })} className="h-8 w-full rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white" />
              </label>
              <label className="space-y-1">
                <span className="text-[#a6b4ac]">Connectivity</span>
                <select value={params.component_connectivity} onChange={(e) => setParams({ ...params, component_connectivity: Number(e.target.value) as 4 | 8 })} className="h-8 w-full rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white">
                  <option value={4}>4-connected</option>
                  <option value={8}>8-connected</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[#a6b4ac]">Opening Radius (px)</span>
                <input type="number" min={0} max={5} value={params.opening_radius} onChange={(e) => setParams({ ...params, opening_radius: Number(e.target.value) })} className="h-8 w-full rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white" />
              </label>
              <label className="space-y-1">
                <span className="text-[#a6b4ac]">Closing Radius (px)</span>
                <input type="number" min={0} max={5} value={params.closing_radius} onChange={(e) => setParams({ ...params, closing_radius: Number(e.target.value) })} className="h-8 w-full rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white" />
              </label>
              <label className="flex items-center gap-2 pt-5 text-[#d5dfd9]">
                <input type="checkbox" checked={params.fill_holes} onChange={(e) => setParams({ ...params, fill_holes: e.target.checked })} className="accent-[#ff6a1a]" />
                Fill Interior Holes
              </label>
              <label className="space-y-1">
                <span className="text-[#a6b4ac]">Max Hole (0=all)</span>
                <input type="number" min={0} max={50000} disabled={!params.fill_holes} value={params.max_hole_pixels} onChange={(e) => setParams({ ...params, max_hole_pixels: Number(e.target.value) })} className="h-8 w-full rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white disabled:opacity-40" />
              </label>
              <label className="space-y-1">
                <span className="text-[#a6b4ac]">Smooth Radius (px)</span>
                <input type="number" min={0} max={3} value={params.smooth_radius} onChange={(e) => setParams({ ...params, smooth_radius: Number(e.target.value) })} className="h-8 w-full rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white" />
              </label>
              <label className="space-y-1">
                <span className="text-[#a6b4ac]">Smooth Iterations</span>
                <input type="number" min={0} max={3} value={params.smooth_iterations} onChange={(e) => setParams({ ...params, smooth_iterations: Number(e.target.value) })} className="h-8 w-full rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white" />
              </label>
            </div>

            <label className="block space-y-1">
              <span className="text-[#a6b4ac]">Boundary F1 Tolerance (eval-only, px)</span>
              <input type="number" min={1} max={5} value={params.boundary_tolerance_px} onChange={(e) => setParams({ ...params, boundary_tolerance_px: Number(e.target.value) })} className="h-8 w-full rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white" />
            </label>

            <label className="block space-y-1">
              <span className="text-[#a6b4ac]">Run Label (optional)</span>
              <input value={runLabel} onChange={(e) => setRunLabel(e.target.value)} placeholder="e.g., Close1 + Fill250 + Smooth1" className="h-8 w-full rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 text-white placeholder:text-[#6f8177]" />
            </label>

            <div className="flex gap-2 pt-1">
              <button
                type="button"
                disabled={running || !selectedResultId}
                onClick={() => void handleRun()}
                className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-[#ff6a1a]/60 bg-[#ff6a1a]/22 px-3 py-2 text-xs font-semibold text-[#ffe0cc] hover:bg-[#ff6a1a]/30 disabled:opacity-45"
              >
                <Play className="h-3.5 w-3.5" /> {running ? "Refining…" : "Run Refinement"}
              </button>
              <button type="button" onClick={() => setParams({ ...DEFAULT_PARAMS })} className="rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-3 py-2 text-[#c6d3cb] hover:text-white" title="Reset defaults">
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {/* Saved History */}
          {history.length > 0 && (
            <div className="space-y-2 border-t border-[#94ad9e]/18 pt-3">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#8fa197]">Saved Runs ({history.length})</h3>
              <div className="max-h-48 space-y-1.5 overflow-auto pr-1">
                {history.map((h) => (
                  <div
                    key={h.id}
                    className={`flex items-center justify-between gap-2 rounded-lg border px-2.5 py-1.5 text-[11px] ${
                      active?.id === h.id ? "border-[#ff6a1a]/55 bg-[#ff6a1a]/12 text-white" : "border-[#94ad9e]/18 bg-[#090d0b] text-[#c6d3cb]"
                    }`}
                  >
                    <button type="button" onClick={() => setActive(h)} className="min-w-0 flex-1 text-left">
                      <div className="flex items-center gap-1.5 truncate font-mono">
                        <span className="truncate">{h.id}{h.stats.label ? ` · ${h.stats.label}` : ""}</span>
                        <span className={`shrink-0 rounded border px-1.5 py-0 text-[9px] font-sans font-semibold ${splitBadge(h.provenance?.split ?? selectedSource?.provenance?.split).cls}`}>
                          {(h.provenance?.split ?? selectedSource?.provenance?.split ?? "unknown").toUpperCase()}
                        </span>
                      </div>
                      <div className="text-[10px] text-[#8fa197]">Δ {h.stats.net_change_pixels >= 0 ? "+" : ""}{h.stats.net_change_pixels} px · {h.stats.duration_sec}s</div>
                    </button>
                    <button type="button" onClick={() => void handleDelete(h.id)} className="text-[#8fa197] hover:text-rose-300" title="Delete refined output only">
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Right: Maps, Diff & Metrics */}
        <div className="space-y-5 xl:col-span-8">
          {!active ? (
            <div className="pyro-card flex h-72 flex-col items-center justify-center gap-2 p-8 text-center">
              <p className="text-sm font-semibold text-white">No refinement run selected</p>
              <p className="max-w-md text-xs text-[#8fa197]">
                Choose a project, model, and existing prediction result on the left, configure refinement parameters, and click{" "}
                <strong>Run Refinement</strong>.
              </p>
            </div>
          ) : (
            <>
              {/* Source Split Provenance & Training-Split Warning */}
              {(() => {
                const sp = active.provenance?.split ?? selectedSource?.provenance?.split ?? "unknown";
                const b = splitBadge(sp);
                return (
                  <div className="space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#94ad9e]/20 bg-[#0b110e] px-3.5 py-2 text-xs">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className={`rounded-full border px-2.5 py-0.5 text-[10px] font-semibold ${b.cls}`}>{b.label}</span>
                        <span className="font-mono text-[11px] text-[#c6d3cb]">
                          {active.provenance?.sample_id ?? active.source_result_id}
                        </span>
                      </div>
                      <span className="text-[10px] text-[#8fa197]">
                        {sp === "val"
                          ? "Single validation-split sample (see full cohort below for statistical evidence)."
                          : sp === "train"
                          ? "In-sample training data — NOT validation evidence."
                          : "Verify split membership before citing metrics."}
                      </span>
                    </div>
                    {sp === "train" && (
                      <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/55 bg-rose-950/45 px-4 py-3 text-xs text-rose-100">
                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                        <div>
                          <strong>Warning: Training-Split Sample — NOT Validation Evidence.</strong>{" "}
                          This refinement run uses sample <span className="font-mono text-white">{active.provenance?.sample_id ?? "unknown"}</span> from the model&apos;s{" "}
                          <strong>training split</strong>. Do not report these counts or metrics as validation or generalization performance.
                        </div>
                      </div>
                    )}
                  </div>
                );
              })()}

              {/* Pixel Change Cards */}
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
                <div className="pyro-card p-3">
                  <div className="text-[10px] uppercase text-[#8fa197]">Original Model</div>
                  <div className="mt-1 font-mono text-lg font-bold text-sky-300">{active.stats.original_burned_pixels.toLocaleString()} px</div>
                  <div className="text-[10px] text-[#a6b4ac]">{active.stats.original_burned_ha} ha · {active.stats.original_components} comps</div>
                </div>
                <div className="pyro-card p-3">
                  <div className="text-[10px] uppercase text-[#8fa197]">Refined Output</div>
                  <div className="mt-1 font-mono text-lg font-bold text-[#ff8e47]">{active.stats.refined_burned_pixels.toLocaleString()} px</div>
                  <div className="text-[10px] text-[#a6b4ac]">{active.stats.refined_burned_ha} ha · {active.stats.refined_components} comps</div>
                </div>
                <div className="pyro-card p-3">
                  <div className="text-[10px] uppercase text-[#8fa197]">Retained</div>
                  <div className="mt-1 font-mono text-lg font-bold text-amber-300">{active.stats.retained_pixels.toLocaleString()}</div>
                  <div className="text-[10px] text-[#a6b4ac]">Kept burned px</div>
                </div>
                <div className="pyro-card p-3">
                  <div className="text-[10px] uppercase text-[#8fa197]">Removed</div>
                  <div className="mt-1 font-mono text-lg font-bold text-rose-400">{active.stats.removed_pixels.toLocaleString()}</div>
                  <div className="text-[10px] text-[#a6b4ac]">{active.stats.components_removed_by_filter} small comps</div>
                </div>
                <div className="pyro-card p-3">
                  <div className="text-[10px] uppercase text-[#8fa197]">Added</div>
                  <div className="mt-1 font-mono text-lg font-bold text-cyan-300">{active.stats.added_pixels.toLocaleString()}</div>
                  <div className="text-[10px] text-[#a6b4ac]">{active.stats.holes_filled_count} holes filled</div>
                </div>
              </div>

              {/* Opacity Control */}
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#94ad9e]/22 bg-[#0b110e] px-4 py-2 text-xs">
                <span className="text-[#c6d3cb]">Map Overlay Opacity (Synced)</span>
                <div className="flex w-52 items-center gap-2">
                  <input type="range" min={0.15} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} className="pyro-compare-slider" />
                  <span className="font-mono text-[11px] text-[#ffd07a]">{Math.round(opacity * 100)}%</span>
                </div>
              </div>

              {/* Side-by-Side Maps */}
              {active.bounds_wgs84 && (
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold text-sky-300">Original Model Prediction ({active.source_result_id})</span>
                      <span className="text-[10px] text-[#8fa197]">Immutable source</span>
                    </div>
                    <StudyAreaMap heightClass="h-[340px]" overlays={origOverlays} overlayOpacity={opacity} />
                  </div>
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold text-[#ff8e47]">Post-Processed Refined Mask ({active.id})</span>
                      <span className="text-[10px] text-[#8fa197]">{active.stats.refined_polygon_count} polygons</span>
                    </div>
                    <StudyAreaMap heightClass="h-[340px]" overlays={refiOverlays} burnedPolygonsGeoJsonUrl={api.assetUrl(active.urls.refined_mask_geojson)} overlayOpacity={opacity} />
                  </div>
                </div>
              )}

              {/* Pixel Change Overlay */}
              {active.bounds_wgs84 && (
                <div className="space-y-1.5">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-semibold text-white">Change Overlay — Retained, Removed &amp; Added Pixels</span>
                    <div className="flex gap-3 text-[11px] text-[#c6d3cb]">
                      <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-sm bg-[#ffd046]" /> Retained</span>
                      <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-sm bg-[#ef4444]" /> Removed</span>
                      <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-sm bg-[#22d3ee]" /> Added</span>
                    </div>
                  </div>
                  <StudyAreaMap heightClass="h-[320px]" overlays={diffOverlays} overlayOpacity={opacity} />
                </div>
              )}

              {/* Evaluation Table OR Stats-Only Notice */}
              <div className="pyro-card overflow-hidden">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#94ad9e]/20 px-4 py-3">
                  <h2 className="text-sm font-semibold text-white">
                    {(active.provenance?.split ?? selectedSource?.provenance?.split) === "train"
                      ? active.metrics
                        ? "Training-Split Sample Diagnostics (NOT Validation Evidence)"
                        : "Prediction Statistics Only (Training Split — No Reference Mask)"
                      : active.metrics
                      ? "Validation-Sample Evaluation: Original Prediction vs. Post-Processed Output"
                      : "Prediction Statistics Only (No Reference Mask)"}
                  </h2>
                  {active.metrics && (
                    <span className="text-[11px] text-[#8fa197]">Ref: {active.metrics.reference_filename} ({active.metrics.reference_sha256_prefix}…)</span>
                  )}
                </div>
                {!active.metrics ? (
                  <div className="p-4 text-xs text-[#c6d3cb]">
                    No valid reference burn mask is attached to this source result, so accuracy/F1 metrics are intentionally omitted.
                    Prediction summary: <strong>{active.stats.original_burned_pixels.toLocaleString()}</strong> → <strong>{active.stats.refined_burned_pixels.toLocaleString()}</strong> px
                    (net <strong>{active.stats.net_change_pixels >= 0 ? "+" : ""}{active.stats.net_change_pixels}</strong> px / <strong>{active.stats.net_change_ha >= 0 ? "+" : ""}{active.stats.net_change_ha}</strong> ha),
                    NoData preserved: <strong>{active.stats.nodata_pixels.toLocaleString()}</strong> px.
                  </div>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-[#94ad9e]/18 bg-white/[0.02] text-[11px] uppercase tracking-wider text-[#8fa197]">
                        <tr>
                          <th className="px-4 py-2">Metric</th>
                          <th className="px-3 py-2 text-right">Original Prediction</th>
                          <th className="px-3 py-2 text-right">Refined Output</th>
                          <th className="px-3 py-2 text-right">Δ (Refined − Original)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#94ad9e]/12 font-mono">
                        {metricRows.map((row) => {
                          const b = active.metrics!.before[row.key as keyof typeof active.metrics.before] as number | null;
                          const a = active.metrics!.after[row.key as keyof typeof active.metrics.after] as number | null;
                          const d = fmtDelta(active.metrics!.delta_after_minus_before[row.key], row.lower);
                          return (
                            <tr key={row.key}>
                              <td className="px-4 py-2 font-sans text-white">{row.label}</td>
                              <td className="px-3 py-2 text-right text-sky-200">{fmtMetric(b, row.key === "fp_rate" ? 6 : 4)}</td>
                              <td className="px-3 py-2 text-right text-[#ffd2b5]">{fmtMetric(a, row.key === "fp_rate" ? 6 : 4)}</td>
                              <td className={`px-3 py-2 text-right ${d.cls}`}>{d.text}</td>
                            </tr>
                          );
                        })}
                        <tr>
                          <td className="px-4 py-2 font-sans text-[#a6b4ac]">Confusion (TP / FP / FN / TN)</td>
                          <td className="px-3 py-2 text-right text-[11px] text-[#c6d3cb]">{active.metrics.before.tp} / {active.metrics.before.fp} / {active.metrics.before.fn} / {active.metrics.before.tn}</td>
                          <td className="px-3 py-2 text-right text-[11px] text-[#c6d3cb]">{active.metrics.after.tp} / {active.metrics.after.fp} / {active.metrics.after.fn} / {active.metrics.after.tn}</td>
                          <td className="px-3 py-2 text-right text-[11px] text-[#8fa197]">eval px: {active.metrics.after.evaluated_pixels.toLocaleString()}</td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              {/* Downloads */}
              <div className="flex flex-wrap gap-2">
                <a href={api.assetUrl(active.urls.refined_mask_tif)} download className="inline-flex items-center gap-1.5 rounded-lg border border-[#ff6a1a]/50 bg-[#ff6a1a]/15 px-3 py-2 text-xs font-medium text-[#ffe0cc] hover:bg-[#ff6a1a]/25">
                  <Download className="h-3.5 w-3.5" /> Refined GeoTIFF
                </a>
                <a href={api.assetUrl(active.urls.refined_mask_geojson)} download className="inline-flex items-center gap-1.5 rounded-lg border border-[#94ad9e]/30 bg-[#0b110e] px-3 py-2 text-xs font-medium text-[#d5dfd9] hover:text-white">
                  <Download className="h-3.5 w-3.5 text-[#ff8e47]" /> Refined GeoJSON
                </a>
                <a href={api.assetUrl(active.urls.diff_overlay_png)} download className="inline-flex items-center gap-1.5 rounded-lg border border-[#94ad9e]/30 bg-[#0b110e] px-3 py-2 text-xs font-medium text-[#d5dfd9] hover:text-white">
                  <Download className="h-3.5 w-3.5 text-[#22d3ee]" /> Diff Overlay PNG
                </a>
                <a href={api.assetUrl(active.urls.metadata_json)} download className="inline-flex items-center gap-1.5 rounded-lg border border-[#94ad9e]/30 bg-[#0b110e] px-3 py-2 text-xs font-medium text-[#d5dfd9] hover:text-white">
                  <FileJson className="h-3.5 w-3.5 text-emerald-300" /> Reproducibility JSON
                </a>
                <a href={api.assetUrl(active.urls.report_csv)} download className="inline-flex items-center gap-1.5 rounded-lg border border-[#94ad9e]/30 bg-[#0b110e] px-3 py-2 text-xs font-medium text-[#d5dfd9] hover:text-white">
                  <FileSpreadsheet className="h-3.5 w-3.5 text-amber-300" /> Report CSV
                </a>
              </div>
            </>
          )}
        </div>
      </div>

      <CohortRefinementSection />
    </div>
  );
}
