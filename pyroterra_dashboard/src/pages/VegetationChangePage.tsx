import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Crosshair,
  Download,
  FileJson,
  FileSpreadsheet,
  FileText,
  Leaf,
  Play,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { StudyAreaMap, type RasterOverlayLayer } from "../components/StudyAreaMap";
import { api } from "../services/apiClient";
import type { VegAnalysisRecord, VegCatalogDataset } from "../types/pyroterra";

const STAGE_LABELS: Record<string, string> = {
  pre_fire: "Pre-fire",
  during_fire: "During-fire",
  early_post_fire: "Early post-fire",
  intermediate_post_fire: "Intermediate post-fire",
  long_term_post_fire: "Long-term post-fire",
};

export function VegetationChangePage() {
  const [catalog, setCatalog] = useState<VegCatalogDataset[]>([]);
  const [selectedDsId, setSelectedDsId] = useState<string>("");
  const [selectedDates, setSelectedDates] = useState<string[]>([]);
  const [applyCloudMask, setApplyCloudMask] = useState(true);
  const [name, setName] = useState("");
  const [th, setTh] = useState({
    strong_decline: -0.25,
    moderate_decline: -0.1,
    moderate_increase: 0.1,
    strong_increase: 0.25,
    recovery_pct_target: 80,
  });
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<VegAnalysisRecord[]>([]);
  const [active, setActive] = useState<VegAnalysisRecord | null>(null);
  const [activeDiffLayer, setActiveDiffLayer] = useState<"dndvi_png" | "dndmi_png" | "dnbr_png" | "change_class_png">("dndvi_png");
  const [opacity, setOpacity] = useState(0.85);
  const [pxLon, setPxLon] = useState("");
  const [pxLat, setPxLat] = useState("");
  const [pixelResult, setPixelResult] = useState<Record<string, number | null> | null>(null);

  const loadAll = useCallback(async () => {
    try {
      const [src, list] = await Promise.all([api.getVegSources(), api.listVegAnalyses()]);
      setCatalog(src.datasets);
      setHistory(list.analyses);
      if (src.datasets.length > 0 && !selectedDsId) {
        const first = src.datasets[0];
        setSelectedDsId(first.id);
        setSelectedDates(first.observations.map((o) => o.date));
        setName(`${first.sensor.toUpperCase()} — ${first.id}`);
      }
      if (list.analyses.length > 0) setActive((prev) => prev ?? list.analyses[0]);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load vegetation datasets.");
    }
  }, [selectedDsId]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const selectedDs = useMemo(() => catalog.find((c) => c.id === selectedDsId) ?? null, [catalog, selectedDsId]);

  const handleDsChange = (id: string) => {
    setSelectedDsId(id);
    const ds = catalog.find((c) => c.id === id);
    if (ds) {
      setSelectedDates(ds.observations.map((o) => o.date));
      setName(`${ds.name.split("—")[0].trim()} (${ds.sensor})`);
    }
  };

  const toggleDate = (d: string) => {
    setSelectedDates((prev) => (prev.includes(d) ? prev.filter((x) => x !== d) : [...prev, d].sort()));
  };

  const handleRun = async () => {
    if (!selectedDsId || selectedDates.length < 2) {
      setError("Select at least 2 observation dates (1 pre-fire + ≥1 post-fire).");
      return;
    }
    setRunning(true);
    setError(null);
    try {
      const rec = await api.runVegAnalysis({
        name: name.trim() || `${selectedDsId} Analysis`,
        catalog_dataset_id: selectedDsId,
        selected_dates: selectedDates,
        apply_cloud_mask: applyCloudMask,
        thresholds: th,
      });
      setHistory((prev) => [rec, ...prev]);
      setActive(rec);
      if (rec.bounds_wgs84) {
        const lons = rec.bounds_wgs84.map((c) => c[0]);
        const lats = rec.bounds_wgs84.map((c) => c[1]);
        setPxLon(((Math.min(...lons) + Math.max(...lons)) / 2).toFixed(5));
        setPxLat(((Math.min(...lats) + Math.max(...lats)) / 2).toFixed(5));
      }
      setPixelResult(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Vegetation analysis failed.");
    } finally {
      setRunning(false);
    }
  };

  const handleInspectPixel = async () => {
    if (!active) return;
    try {
      const r = await api.inspectVegPixel(active.id, Number(pxLon), Number(pxLat));
      setPixelResult(r.values);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Pixel inspection failed.");
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteVegAnalysis(id);
      setHistory((prev) => {
        const next = prev.filter((x) => x.id !== id);
        if (active?.id === id) setActive(next[0] ?? null);
        return next;
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to delete analysis.");
    }
  };

  const preOverlays = useMemo<RasterOverlayLayer[]>(() => {
    if (!active?.bounds_wgs84) return [];
    const u = active.urls;
    const out: RasterOverlayLayer[] = [];
    if (u.pre_rgb_png) out.push({ id: "pre-rgb", label: "Pre-Fire RGB", url: api.assetUrl(u.pre_rgb_png), coordinates: active.bounds_wgs84, opacity: 1, visible: true });
    if (u.pre_ndvi_png) out.push({ id: "pre-ndvi", label: "Pre-Fire NDVI", url: api.assetUrl(u.pre_ndvi_png), coordinates: active.bounds_wgs84, opacity: 0.85, visible: true });
    if (u.burn_mask_png) out.push({ id: "burn", label: "Ref Burn Mask", url: api.assetUrl(u.burn_mask_png), coordinates: active.bounds_wgs84, opacity: 0.6, visible: false });
    return out;
  }, [active]);

  const diffOverlays = useMemo<RasterOverlayLayer[]>(() => {
    if (!active?.bounds_wgs84) return [];
    const u = active.urls;
    const out: RasterOverlayLayer[] = [];
    if (u.post_rgb_png) out.push({ id: "post-rgb", label: "Post-Fire RGB", url: api.assetUrl(u.post_rgb_png), coordinates: active.bounds_wgs84, opacity: 0.9, visible: true });
    if (u[activeDiffLayer]) out.push({ id: activeDiffLayer, label: activeDiffLayer.replace("_png", "").toUpperCase(), url: api.assetUrl(u[activeDiffLayer]), coordinates: active.bounds_wgs84, opacity: 1, visible: true });
    if (u.burn_mask_png) out.push({ id: "burn", label: "Ref Burn Mask", url: api.assetUrl(u.burn_mask_png), coordinates: active.bounds_wgs84, opacity: 0.5, visible: false });
    return out;
  }, [active, activeDiffLayer]);

  const trendData = useMemo(() => {
    if (!active) return [];
    return active.summary.timeline.map((t) => ({
      date: t.date,
      NDVI: t.ndvi.mean,
      NDMI: t.ndmi.mean,
      NBR: t.nbr.mean,
      burnedNDVI: t.burned_region_ndvi_mean ?? undefined,
      unburnedNDVI: t.unburned_region_ndvi_mean ?? undefined,
    }));
  }, [active]);

  const hasBurnComparison = useMemo(() => active?.summary.timeline.some((t) => t.burned_region_ndvi_mean != null) ?? false, [active]);

  return (
    <div className="pyro-fade-in space-y-6">
      {/* Header */}
      <div>
        <div className="mb-2 flex flex-wrap items-center gap-2 text-[11px] font-semibold uppercase tracking-wider">
          <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/12 px-2.5 py-0.5 text-emerald-300">
            <Leaf className="h-3.5 w-3.5" /> Module 2 · Multi-Temporal Spectral Analysis
          </span>
          <span className="rounded-full border border-[#94ad9e]/30 bg-white/5 px-2.5 py-0.5 text-[#c6d3cb]">
            Sentinel-2 · Landsat 8/9 · MODIS · Zero API Keys
          </span>
        </div>
        <h1 className="text-2xl font-bold tracking-tight text-white">Multi-Temporal Vegetation Change Analysis</h1>
        <p className="mt-1 max-w-3xl text-sm text-[#a6b4ac]">
          Compute exact <strong>NDVI</strong>, <strong>NDMI</strong>, <strong>NBR</strong>, temporal differences (<code>dNDVI</code>,{" "}
          <code>dNDMI</code>, <code>dNBR = NBR_pre − NBR_post</code>), configurable change classes, and qualified spectral greenness trends
          from real georeferenced satellite observations. <em>Sentinel-2 has no thermal band — LST is excluded.</em>
        </p>
      </div>

      {error && <div className="rounded-xl border border-[#e0483a]/45 bg-[#e0483a]/12 px-4 py-3 text-xs text-[#ffb0a8]">{error}</div>}

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* Left Control Panel */}
        <div className="pyro-card space-y-4 p-4 xl:col-span-4">
          <h2 className="text-sm font-semibold text-white">Dataset, Dates &amp; Thresholds</h2>
          <div className="space-y-3 text-xs">
            <label className="block space-y-1">
              <span className="text-[#a6b4ac]">Verified Local Dataset</span>
              <select value={selectedDsId} onChange={(e) => handleDsChange(e.target.value)} className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2 text-white">
                {catalog.map((ds) => (
                  <option key={ds.id} value={ds.id}>{ds.name}</option>
                ))}
              </select>
            </label>

            {selectedDs && (
              <div className="space-y-1 rounded-lg border border-[#94ad9e]/18 bg-white/[0.02] p-2.5 text-[11px] text-[#c6d3cb]">
                <div><strong className="text-white">CRS / Grid:</strong> {selectedDs.crs} · {selectedDs.shape[1]}×{selectedDs.shape[0]} @ {selectedDs.native_res_m} m</div>
                <div><strong className="text-white">Cloud QA:</strong> {selectedDs.qa_description}</div>
                <div className="text-[#8fa197]">{selectedDs.notes}</div>
              </div>
            )}

            {selectedDs && (
              <div className="space-y-1.5">
                <span className="text-[#a6b4ac]">Observation Dates (select ≥ 2)</span>
                {selectedDs.observations.map((o) => (
                  <label key={o.date} className="flex items-start gap-2 rounded border border-[#94ad9e]/16 bg-[#090d0b] px-2.5 py-1.5">
                    <input type="checkbox" checked={selectedDates.includes(o.date)} onChange={() => toggleDate(o.date)} className="mt-0.5 accent-[#ff6a1a]" />
                    <span className="min-w-0 flex-1">
                      <span className="font-mono text-white">{o.date}</span>{" "}
                      <span className="text-[10px] text-emerald-300">{STAGE_LABELS[o.stage] ?? o.stage}</span>
                      <div className="text-[10px] text-[#8fa197]">{o.label}</div>
                    </span>
                  </label>
                ))}
              </div>
            )}

            <label className="flex items-center gap-2 text-[#d5dfd9]">
              <input type="checkbox" checked={applyCloudMask} onChange={(e) => setApplyCloudMask(e.target.checked)} className="accent-[#ff6a1a]" />
              Apply official cloud/shadow QA mask (when available)
            </label>

            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-1">
                <span className="text-[10px] text-[#a6b4ac]">Strong Decline ≤</span>
                <input type="number" step="0.05" value={th.strong_decline} onChange={(e) => setTh({ ...th, strong_decline: Number(e.target.value) })} className="h-8 w-full rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white" />
              </label>
              <label className="space-y-1">
                <span className="text-[10px] text-[#a6b4ac]">Mod. Decline ≤</span>
                <input type="number" step="0.05" value={th.moderate_decline} onChange={(e) => setTh({ ...th, moderate_decline: Number(e.target.value) })} className="h-8 w-full rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white" />
              </label>
              <label className="space-y-1">
                <span className="text-[10px] text-[#a6b4ac]">Mod. Increase ≥</span>
                <input type="number" step="0.05" value={th.moderate_increase} onChange={(e) => setTh({ ...th, moderate_increase: Number(e.target.value) })} className="h-8 w-full rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white" />
              </label>
              <label className="space-y-1">
                <span className="text-[10px] text-[#a6b4ac]">Strong Increase ≥</span>
                <input type="number" step="0.05" value={th.strong_increase} onChange={(e) => setTh({ ...th, strong_increase: Number(e.target.value) })} className="h-8 w-full rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white" />
              </label>
            </div>

            <label className="block space-y-1">
              <span className="text-[#a6b4ac]">Analysis Name</span>
              <input value={name} onChange={(e) => setName(e.target.value)} className="h-8 w-full rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 text-white" />
            </label>

            <button
              type="button"
              disabled={running || selectedDates.length < 2}
              onClick={() => void handleRun()}
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-[#ff6a1a]/60 bg-[#ff6a1a]/22 px-3 py-2 font-semibold text-[#ffe0cc] hover:bg-[#ff6a1a]/30 disabled:opacity-45"
            >
              <Play className="h-3.5 w-3.5" /> {running ? "Computing Indices…" : "Run Vegetation Analysis"}
            </button>
          </div>

          {history.length > 0 && (
            <div className="space-y-2 border-t border-[#94ad9e]/18 pt-3">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[#8fa197]">Saved Analyses ({history.length})</h3>
              <div className="max-h-48 space-y-1.5 overflow-auto pr-1">
                {history.map((h) => (
                  <div key={h.id} className={`flex items-center justify-between gap-2 rounded-lg border px-2.5 py-1.5 text-[11px] ${active?.id === h.id ? "border-[#ff6a1a]/55 bg-[#ff6a1a]/12 text-white" : "border-[#94ad9e]/18 bg-[#090d0b] text-[#c6d3cb]"}`}>
                    <button type="button" onClick={() => setActive(h)} className="min-w-0 flex-1 text-left">
                      <div className="truncate font-semibold">{h.name}</div>
                      <div className="font-mono text-[10px] text-[#8fa197]">{h.sensor} · {h.summary.timeline.length} dates · {h.summary.duration_sec}s</div>
                    </button>
                    <button type="button" onClick={() => void handleDelete(h.id)} className="text-[#8fa197] hover:text-rose-300">
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Right Analytics & Maps */}
        <div className="space-y-5 xl:col-span-8">
          {!active ? (
            <div className="pyro-card flex h-72 flex-col items-center justify-center gap-2 p-8 text-center">
              <p className="text-sm font-semibold text-white">No vegetation analysis run selected</p>
              <p className="max-w-md text-xs text-[#8fa197]">Select a verified satellite dataset and dates on the left, then click <strong>Run Vegetation Analysis</strong>.</p>
            </div>
          ) : (
            <>
              {/* Caveat / Warnings */}
              <div className="space-y-2 rounded-xl border border-amber-500/35 bg-amber-500/10 px-4 py-3 text-xs text-amber-100">
                <div className="flex items-start gap-2">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                  <div>
                    <p className="font-semibold text-amber-200">{active.summary.assessment_type}</p>
                    <p>{active.summary.recovery.caveat}</p>
                  </div>
                </div>
                {active.summary.warnings.map((w) => (
                  <p key={w} className="pl-6 text-[11px] text-amber-200/85">• {w}</p>
                ))}
              </div>

              {/* KPI Cards */}
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="pyro-card p-3">
                  <div className="text-[10px] uppercase text-[#8fa197]">Sensor &amp; Coverage</div>
                  <div className="mt-1 text-sm font-bold text-white">{active.summary.sensor_name}</div>
                  <div className="font-mono text-[11px] text-emerald-300">{active.summary.grid.valid_coverage_pct}% valid ({active.summary.grid.common_valid_pixels.toLocaleString()} px)</div>
                </div>
                <div className="pyro-card p-3">
                  <div className="text-[10px] uppercase text-[#8fa197]">Mean NDVI (Pre → Latest)</div>
                  <div className="mt-1 font-mono text-base font-bold text-white">
                    {active.summary.timeline[0].ndvi.mean?.toFixed(3) ?? "—"} → {active.summary.timeline[active.summary.timeline.length - 1].ndvi.mean?.toFixed(3) ?? "—"}
                  </div>
                  <div className="font-mono text-[11px] text-[#ffd2b5]">dNDVI: {active.summary.diffs.dndvi.mean?.toFixed(4) ?? "—"}</div>
                </div>
                <div className="pyro-card p-3">
                  <div className="text-[10px] uppercase text-[#8fa197]">Mean dNDMI / dNBR</div>
                  <div className="mt-1 font-mono text-base font-bold text-white">
                    {active.summary.diffs.dndmi.mean?.toFixed(3) ?? "—"} / {active.summary.diffs.dnbr.mean?.toFixed(3) ?? "—"}
                  </div>
                  <div className="text-[10px] text-[#8fa197]">dNBR = NBR_pre − NBR_post</div>
                </div>
                <div className="pyro-card p-3">
                  <div className="text-[10px] uppercase text-[#8fa197]">Greenness Recovery %</div>
                  <div className="mt-1 font-mono text-base font-bold text-emerald-300">
                    {active.summary.recovery.baseline_greenness_recovered_pct !== null ? `${active.summary.recovery.baseline_greenness_recovered_pct}%` : "N/A"}
                  </div>
                  <div className="text-[10px] text-[#8fa197]">
                    {active.summary.recovery.assessment_mode === "two_date_only" ? "2-date only (no trend)" : `Target: ${active.summary.recovery.recovery_target_pct}%`}
                  </div>
                </div>
              </div>

              {/* Layer Switcher + Opacity */}
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#94ad9e]/22 bg-[#0b110e] px-3 py-2 text-xs">
                <div className="flex flex-wrap gap-1">
                  {([
                    ["dndvi_png", "dNDVI"],
                    ["dndmi_png", "dNDMI"],
                    ["dnbr_png", "dNBR"],
                    ["change_class_png", "Change Classes"],
                  ] as const).map(([k, lbl]) => (
                    <button key={k} type="button" onClick={() => setActiveDiffLayer(k)} className={`rounded px-2.5 py-1 ${activeDiffLayer === k ? "bg-[#ff6a1a]/25 text-[#ffd2b5]" : "text-[#8fa197] hover:text-white"}`}>{lbl}</button>
                  ))}
                </div>
                <div className="flex w-44 items-center gap-2">
                  <input type="range" min={0.15} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} className="pyro-compare-slider" />
                  <span className="font-mono text-[11px] text-[#ffd07a]">{Math.round(opacity * 100)}%</span>
                </div>
              </div>

              {/* Side-by-Side Maps */}
              {active.bounds_wgs84 && (
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                  <div className="space-y-1">
                    <div className="text-xs font-semibold text-white">Pre-Fire RGB &amp; NDVI ({active.summary.timeline[0].date})</div>
                    <StudyAreaMap heightClass="h-[340px]" overlays={preOverlays} overlayOpacity={opacity} />
                  </div>
                  <div className="space-y-1">
                    <div className="text-xs font-semibold text-[#ff8e47]">Post-Fire &amp; {activeDiffLayer.replace("_png", "").toUpperCase()} ({active.summary.timeline[active.summary.timeline.length - 1].date})</div>
                    <StudyAreaMap heightClass="h-[340px]" overlays={diffOverlays} overlayOpacity={opacity} />
                  </div>
                </div>
              )}

              {/* Pixel Inspector */}
              <div className="pyro-card flex flex-wrap items-center gap-2 p-3 text-xs">
                <Crosshair className="h-4 w-4 text-[#ff8e47]" />
                <span className="font-medium text-white">Inspect Pixel (WGS84):</span>
                <input value={pxLon} onChange={(e) => setPxLon(e.target.value)} placeholder="Lon" className="h-7 w-28 rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white" />
                <input value={pxLat} onChange={(e) => setPxLat(e.target.value)} placeholder="Lat" className="h-7 w-28 rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white" />
                <button type="button" onClick={() => void handleInspectPixel()} className="h-7 rounded border border-[#ff6a1a]/50 bg-[#ff6a1a]/15 px-3 font-medium text-[#ffe0cc]">Read Raster</button>
                {pixelResult && (
                  <div className="flex flex-wrap gap-3 font-mono text-[11px] text-emerald-300">
                    {Object.entries(pixelResult).map(([k, v]) => (
                      <span key={k}>{k}={v !== null ? v.toFixed(4) : "NoData"}</span>
                    ))}
                  </div>
                )}
              </div>

              {/* Time-Series & Change Distribution Charts */}
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <div className="pyro-card space-y-2 p-4">
                  <h3 className="text-xs font-semibold text-white">Chronological NDVI / NDMI / NBR Trend</h3>
                  <div className="h-[250px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={trendData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#24332a" />
                        <XAxis dataKey="date" tick={{ fill: "#c6d3cb", fontSize: 10 }} />
                        <YAxis domain={[-0.4, 1.0]} tick={{ fill: "#c6d3cb", fontSize: 10 }} />
                        <Tooltip contentStyle={{ background: "#0b110e", border: "1px solid #304137", fontSize: 11 }} />
                        <Legend wrapperStyle={{ fontSize: 10 }} />
                        <Line type="monotone" dataKey="NDVI" stroke="#22c55e" strokeWidth={2} dot={{ r: 4 }} />
                        <Line type="monotone" dataKey="NDMI" stroke="#38bdf8" strokeWidth={2} dot={{ r: 4 }} />
                        <Line type="monotone" dataKey="NBR" stroke="#ff6a1a" strokeWidth={2} dot={{ r: 4 }} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="pyro-card space-y-2 p-4">
                  <h3 className="text-xs font-semibold text-white">Change Classes on dNDVI (post − pre; opposite sign to dNBR)</h3>
                  <div className="h-[250px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={active.summary.change_classes} margin={{ bottom: 20 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#24332a" />
                        <XAxis dataKey="key" tick={{ fill: "#c6d3cb", fontSize: 9 }} angle={-18} textAnchor="end" />
                        <YAxis tick={{ fill: "#c6d3cb", fontSize: 10 }} />
                        <Tooltip contentStyle={{ background: "#0b110e", border: "1px solid #304137", fontSize: 11 }} />
                        <Bar dataKey="pct_of_valid" name="% Valid Pixels" fill="#ff6a1a" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              {hasBurnComparison && (
                <div className="pyro-card space-y-2 p-4">
                  <h3 className="text-xs font-semibold text-white">Burned vs. Unburned Reference Region NDVI ({active.summary.reference_burn_mask_label})</h3>
                  <div className="h-[220px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={trendData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#24332a" />
                        <XAxis dataKey="date" tick={{ fill: "#c6d3cb", fontSize: 10 }} />
                        <YAxis tick={{ fill: "#c6d3cb", fontSize: 10 }} />
                        <Tooltip contentStyle={{ background: "#0b110e", border: "1px solid #304137", fontSize: 11 }} />
                        <Legend wrapperStyle={{ fontSize: 10 }} />
                        <Line type="monotone" dataKey="burnedNDVI" name="Burned Mask NDVI" stroke="#ef4444" strokeWidth={2} dot={{ r: 4 }} />
                        <Line type="monotone" dataKey="unburnedNDVI" name="Unburned Ref NDVI" stroke="#22c55e" strokeWidth={2} dot={{ r: 4 }} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Exports */}
              <div className="flex flex-wrap gap-2">
                {Object.entries({
                  dndvi_tif: ["dNDVI GeoTIFF", Download],
                  dndmi_tif: ["dNDMI GeoTIFF", Download],
                  dnbr_tif: ["dNBR GeoTIFF", Download],
                  change_class_tif: ["Change Class GeoTIFF", Download],
                  summary_geojson: ["Summary GeoJSON", Download],
                  temporal_statistics_csv: ["Temporal CSV", FileSpreadsheet],
                  analysis_config_json: ["Config JSON", FileJson],
                  report_pdf: ["PDF Report", FileText],
                } as const).map(([key, [lbl, Icon]]) =>
                  active.urls[key] ? (
                    <a key={key} href={api.assetUrl(active.urls[key])} download className="inline-flex items-center gap-1.5 rounded-lg border border-[#94ad9e]/30 bg-[#0b110e] px-3 py-1.5 text-xs text-[#d5dfd9] hover:border-[#ff6a1a]/60 hover:text-white">
                      <Icon className="h-3.5 w-3.5 text-[#ff8e47]" /> {lbl}
                    </a>
                  ) : null
                )}
              </div>

              <div className="flex items-center gap-2 text-[11px] text-[#8fa197]">
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
                Cloud QA: {active.summary.cloud_mask_summary} · Formulas stored in analysis_config.json.
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
