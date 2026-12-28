import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  Crosshair,
  Download,
  FileJson,
  FileSpreadsheet,
  FileText,
  Flame,
  GitCompareArrows,
  Play,
  ShieldAlert,
  Trash2,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { StudyAreaMap, type RasterOverlayLayer } from "../components/StudyAreaMap";
import { api } from "../services/apiClient";
import type {
  ReferenceLabelAudit,
  SeverityAnalysisRecord,
  SeverityCatalogDataset,
  SeverityCompareResponse,
  SeverityThresholdPreset,
  SeverityThresholds,
} from "../types/pyroterra";

function rgbaToHex(rgba: number[]): string {
  const [r, g, b] = rgba;
  return `#${[r, g, b].map((x) => Math.max(0, Math.min(255, x)).toString(16).padStart(2, "0")).join("")}`;
}

export function BurnSeverityPage() {
  const [catalog, setCatalog] = useState<SeverityCatalogDataset[]>([]);
  const [presets, setPresets] = useState<Record<string, SeverityThresholdPreset>>({});
  const [audit, setAudit] = useState<ReferenceLabelAudit | null>(null);
  const [compatRows, setCompatRows] = useState<Array<Record<string, string>>>([]);
  const [history, setHistory] = useState<SeverityAnalysisRecord[]>([]);
  const [active, setActive] = useState<SeverityAnalysisRecord | null>(null);

  const [selectedDsId, setSelectedDsId] = useState("");
  const [name, setName] = useState("");
  const [applyCloudMask, setApplyCloudMask] = useState(true);
  const [computeRdnbr, setComputeRdnbr] = useState(true);
  const [computeRbr, setComputeRbr] = useState(true);
  const [includeDem, setIncludeDem] = useState(true);
  const [scheme, setScheme] = useState<"usgs_reference" | "sensitive_tropical" | "conservative_high" | "custom">("usgs_reference");
  const [th, setTh] = useState<SeverityThresholds>({
    t_regrowth: -0.25,
    t_low_change: -0.1,
    t_unburned_upper: 0.1,
    t_low_upper: 0.27,
    t_mod_low_upper: 0.44,
    t_mod_high_upper: 0.66,
  });

  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [opacity, setOpacity] = useState(0.85);
  const [activeOverlay, setActiveOverlay] = useState<"severity_png" | "dnbr_png" | "post_rgb_png" | "pre_rgb_png" | "dem_png">("severity_png");
  const [pxLon, setPxLon] = useState("");
  const [pxLat, setPxLat] = useState("");
  const [pixelResult, setPixelResult] = useState<{ values: Record<string, number | null>; class_label: string | null } | null>(null);

  // Multi-sensor comparison state
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [comparing, setComparing] = useState(false);
  const [compareResult, setCompareResult] = useState<SeverityCompareResponse | null>(null);
  const [compareErr, setCompareErr] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    try {
      const [src, compat, list] = await Promise.all([
        api.getSeveritySources(),
        api.getSeverityCompatibility(),
        api.listSeverityAnalyses(),
      ]);
      setCatalog(src.datasets);
      setPresets(src.threshold_presets);
      setAudit(src.reference_label_audit);
      setCompatRows(compat.rows);
      setHistory(list.analyses);
      if (src.datasets.length > 0 && !selectedDsId) {
        const first = src.datasets[0];
        setSelectedDsId(first.id);
        setName(`${first.name}`);
      }
      if (list.analyses.length > 0) {
        setActive((prev) => {
          const chosen = prev ?? list.analyses[0];
          if (chosen.bounds_wgs84 && !pxLon) {
            const lons = chosen.bounds_wgs84.map((c) => c[0]);
            const lats = chosen.bounds_wgs84.map((c) => c[1]);
            setPxLon(((Math.min(...lons) + Math.max(...lons)) / 2).toFixed(5));
            setPxLat(((Math.min(...lats) + Math.max(...lats)) / 2).toFixed(5));
          }
          return chosen;
        });
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load burn severity module.");
    }
  }, [selectedDsId, pxLon]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const selectedDs = useMemo(() => catalog.find((c) => c.id === selectedDsId) ?? null, [catalog, selectedDsId]);

  const handleSelectDs = (id: string) => {
    setSelectedDsId(id);
    const ds = catalog.find((c) => c.id === id);
    if (ds) setName(ds.name);
  };

  const handlePresetChange = (key: "usgs_reference" | "sensitive_tropical" | "conservative_high" | "custom") => {
    setScheme(key);
    if (key !== "custom" && presets[key]) {
      const p = presets[key];
      setTh({
        t_regrowth: p.t_regrowth,
        t_low_change: p.t_low_change,
        t_unburned_upper: p.t_unburned_upper,
        t_low_upper: p.t_low_upper,
        t_mod_low_upper: p.t_mod_low_upper,
        t_mod_high_upper: p.t_mod_high_upper,
      });
    }
  };

  const handleThresholdEdit = (field: keyof SeverityThresholds, val: number) => {
    setScheme("custom");
    setTh((prev) => ({ ...prev, [field]: val }));
  };

  const handleRun = async () => {
    if (!selectedDsId) return;
    setRunning(true);
    setError(null);
    try {
      const rec = await api.runSeverityAnalysis({
        name: name.trim() || selectedDsId,
        catalog_dataset_id: selectedDsId,
        apply_cloud_mask: applyCloudMask,
        threshold_scheme: scheme,
        thresholds: th,
        compute_rdnbr: computeRdnbr,
        compute_rbr: computeRbr,
        include_dem_context: includeDem,
      });
      setHistory((prev) => [rec, ...prev]);
      setActive(rec);
      setPixelResult(null);
      if (rec.bounds_wgs84) {
        const lons = rec.bounds_wgs84.map((c) => c[0]);
        const lats = rec.bounds_wgs84.map((c) => c[1]);
        setPxLon(((Math.min(...lons) + Math.max(...lons)) / 2).toFixed(5));
        setPxLat(((Math.min(...lats) + Math.max(...lats)) / 2).toFixed(5));
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Burn severity analysis failed.");
    } finally {
      setRunning(false);
    }
  };

  const inspectAt = async (lon: number, lat: number) => {
    if (!active) return;
    setPxLon(lon.toFixed(5));
    setPxLat(lat.toFixed(5));
    try {
      const r = await api.inspectSeverityPixel(active.id, lon, lat);
      setPixelResult({ values: r.values, class_label: r.class_label });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Pixel inspection failed.");
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteSeverityAnalysis(id);
      setHistory((prev) => {
        const next = prev.filter((x) => x.id !== id);
        if (active?.id === id) setActive(next[0] ?? null);
        return next;
      });
      setCompareIds((prev) => prev.filter((x) => x !== id));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to delete analysis.");
    }
  };

  const toggleCompareId = (id: string) => {
    setCompareIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const handleCompare = async () => {
    setCompareErr(null);
    setComparing(true);
    try {
      const res = await api.compareSeverityAnalyses(compareIds);
      setCompareResult(res);
    } catch (e) {
      setCompareErr(e instanceof Error ? e.message : "Multi-sensor comparison failed.");
      setCompareResult(null);
    } finally {
      setComparing(false);
    }
  };

  const mapOverlays = useMemo<RasterOverlayLayer[]>(() => {
    if (!active?.bounds_wgs84) return [];
    const u = active.urls;
    const out: RasterOverlayLayer[] = [];
    if (u.pre_rgb_png) out.push({ id: "pre_rgb", label: "Pre-fire RGB", url: api.assetUrl(u.pre_rgb_png), coordinates: active.bounds_wgs84, opacity: 1, visible: activeOverlay === "pre_rgb_png" });
    if (u.post_rgb_png) out.push({ id: "post_rgb", label: "Post-fire RGB", url: api.assetUrl(u.post_rgb_png), coordinates: active.bounds_wgs84, opacity: 1, visible: activeOverlay === "post_rgb_png" || activeOverlay === "severity_png" || activeOverlay === "dnbr_png" });
    if (u.dem_png) out.push({ id: "dem", label: "DEM Context (30 m)", url: api.assetUrl(u.dem_png), coordinates: active.bounds_wgs84, opacity: 0.75, visible: activeOverlay === "dem_png" });
    if (u.dnbr_png) out.push({ id: "dnbr", label: "dNBR Raster", url: api.assetUrl(u.dnbr_png), coordinates: active.bounds_wgs84, opacity: 0.9, visible: activeOverlay === "dnbr_png" });
    if (u.severity_png) out.push({ id: "sev", label: "Severity Classes", url: api.assetUrl(u.severity_png), coordinates: active.bounds_wgs84, opacity: 0.9, visible: activeOverlay === "severity_png" });
    if (u.burn_mask_png) out.push({ id: "ref_burn", label: "Ref Burned-Area Mask", url: api.assetUrl(u.burn_mask_png), coordinates: active.bounds_wgs84, opacity: 0.7, visible: false });
    return out;
  }, [active, activeOverlay]);

  const prePostComparisonData = useMemo(() => {
    if (!active) return [];
    const idx = active.summary.indices;
    return [
      { index: "NBR", pre: idx.nbr_pre?.mean ?? 0, post: idx.nbr_post?.mean ?? 0 },
      { index: "NDVI", pre: idx.ndvi_pre?.mean ?? 0, post: idx.ndvi_post?.mean ?? 0 },
      { index: "NDMI", pre: idx.ndmi_pre?.mean ?? 0, post: idx.ndmi_post?.mean ?? 0 },
    ];
  }, [active]);

  const sameEventGroups = useMemo(() => {
    const m: Record<string, SeverityAnalysisRecord[]> = {};
    for (const r of history) {
      if (!m[r.event_id]) m[r.event_id] = [];
      m[r.event_id].push(r);
    }
    return m;
  }, [history]);

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 text-[11px] font-semibold tracking-wider text-[#ff8e47] uppercase">
            <Flame className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Module 3 · Spectral Burn Severity Assessment</span>
          </div>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-white">Burn Severity Assessment</h1>
          <p className="mt-1 max-w-3xl text-xs text-[#9eb0a5]">
            Multi-temporal spectral severity analysis using <span className="font-mono text-[#ffd2b5]">dNBR = NBR_pre − NBR_post</span>,{" "}
            <span className="font-mono text-[#ffd2b5]">dNDVI</span>, <span className="font-mono text-[#ffd2b5]">dNDMI</span>,{" "}
            <span className="font-mono text-[#ffd2b5]">BAI</span>, and optional <span className="font-mono text-[#ffd2b5]">RdNBR / RBR</span> with configurable USGS-style reference thresholds and honest multi-sensor comparison.
          </p>
        </div>
        <div className="rounded-lg border border-amber-500/35 bg-amber-950/35 px-3 py-1.5 text-[11px] text-amber-200">
          Spectral assessment only · No field CBI ground truth
        </div>
      </div>

      {/* Scientific Qualification Banner */}
      <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/30 bg-amber-950/25 px-4 py-3 text-xs text-amber-100/95">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" aria-hidden="true" />
        <div className="space-y-1">
          <p className="font-semibold text-amber-200">Strict Reference-Label Distinction</p>
          <p className="text-[11px] leading-relaxed text-amber-100/80">
            {audit?.verdict ?? "Threshold-derived dNBR classes are spectral surface-change indicators, NOT independently validated ecological burn severity. No accuracy, F1, or confidence scores are fabricated."}
          </p>
        </div>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-xl border border-red-500/40 bg-red-950/35 px-4 py-2.5 text-xs text-red-200">
          <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {/* Main Split: Configuration + History | Live Map & Analytics */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[360px_1fr]">
        {/* Left Control Panel */}
        <div className="space-y-4">
          <div className="pyro-card space-y-3 p-4">
            <h2 className="text-sm font-semibold text-white">Configure Single-Event Run</h2>

            <label className="block space-y-1 text-xs">
              <span className="text-[#9eb0a5]">Fire Event &amp; Satellite Source</span>
              <select
                value={selectedDsId}
                onChange={(e) => handleSelectDs(e.target.value)}
                className="w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 py-2 text-xs text-white"
              >
                {catalog.map((ds) => (
                  <option key={ds.id} value={ds.id}>
                    {ds.name} [{ds.event_id}]
                  </option>
                ))}
              </select>
            </label>

            {selectedDs && (
              <div className="rounded-lg border border-[#94ad9e]/20 bg-[#080d0a] p-2.5 text-[11px] text-[#b8c7be]">
                <div className="flex justify-between">
                  <span className="text-[#8fa197]">Event</span>
                  <span className="font-mono text-[#ffd2b5]">{selectedDs.event_id}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#8fa197]">Pre → Post</span>
                  <span className="font-mono text-white">
                    {selectedDs.pre_observation.date} → {selectedDs.post_observations[0]?.date}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#8fa197]">Native Res / CRS</span>
                  <span className="font-mono text-white">{selectedDs.native_res_m} m · {selectedDs.crs}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#8fa197]">Cloud QA</span>
                  <span className={selectedDs.has_cloud_qa ? "text-emerald-300" : "text-amber-300"}>
                    {selectedDs.has_cloud_qa ? "Available" : "Unavailable"}
                  </span>
                </div>
                <div className="mt-1 text-[10px] text-[#8fa197]">{selectedDs.scale_info}</div>
              </div>
            )}

            <label className="block space-y-1 text-xs">
              <span className="text-[#9eb0a5]">Run Name</span>
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 py-1.5 text-xs text-white"
              />
            </label>

            {/* Threshold Preset & Editable Values */}
            <div className="space-y-2 border-t border-[#94ad9e]/15 pt-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-white">dNBR Threshold Scheme</span>
                <span className="text-[10px] text-amber-300">Editable · Reference only</span>
              </div>
              <select
                value={scheme}
                onChange={(e) => handlePresetChange(e.target.value as typeof scheme)}
                className="w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 py-1.5 text-xs text-white"
              >
                <option value="usgs_reference">USGS-style Reference (Key &amp; Benson, 2006)</option>
                <option value="sensitive_tropical">Sensitive / Lower Breakpoints (Exploratory)</option>
                <option value="conservative_high">Conservative High-Severity (Exploratory)</option>
                <option value="custom">Custom Thresholds</option>
              </select>

              <div className="grid grid-cols-2 gap-1.5 text-[10px]">
                {([
                  ["t_regrowth", "Regrowth upper"],
                  ["t_low_change", "Low-change upper"],
                  ["t_unburned_upper", "Unburned upper"],
                  ["t_low_upper", "Low-sev upper"],
                  ["t_mod_low_upper", "Mod-low upper"],
                  ["t_mod_high_upper", "Mod-high upper"],
                ] as Array<[keyof SeverityThresholds, string]>).map(([k, lbl]) => (
                  <label key={k} className="space-y-0.5 text-[#9eb0a5]">
                    <span>{lbl}</span>
                    <input
                      type="number"
                      step={0.01}
                      value={th[k]}
                      onChange={(e) => handleThresholdEdit(k, Number(e.target.value))}
                      className="w-full rounded border border-[#94ad9e]/25 bg-[#090d0b] px-2 py-1 font-mono text-[11px] text-white"
                    />
                  </label>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2 pt-1 text-[11px] text-[#c7d4cc]">
              <label className="flex items-center gap-1.5">
                <input type="checkbox" checked={applyCloudMask} onChange={(e) => setApplyCloudMask(e.target.checked)} className="accent-[#ff6a1a]" />
                Cloud/shadow QA
              </label>
              <label className="flex items-center gap-1.5">
                <input type="checkbox" checked={computeRdnbr} onChange={(e) => setComputeRdnbr(e.target.checked)} className="accent-[#ff6a1a]" />
                Compute RdNBR
              </label>
              <label className="flex items-center gap-1.5">
                <input type="checkbox" checked={computeRbr} onChange={(e) => setComputeRbr(e.target.checked)} className="accent-[#ff6a1a]" />
                Compute RBR
              </label>
              <label className="flex items-center gap-1.5">
                <input type="checkbox" checked={includeDem} onChange={(e) => setIncludeDem(e.target.checked)} className="accent-[#ff6a1a]" />
                DEM context
              </label>
            </div>

            <button
              type="button"
              disabled={running || !selectedDsId}
              onClick={() => void handleRun()}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#ff6a1a] px-4 py-2 text-xs font-semibold text-white transition hover:bg-[#ff7a33] disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" aria-hidden="true" />
              {running ? "Processing GeoTIFFs & Reports…" : "Run Burn Severity Assessment"}
            </button>
          </div>

          {/* Saved Runs History */}
          <div className="pyro-card space-y-2.5 p-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-white">Saved Analyses ({history.length})</h2>
              <span className="text-[10px] text-[#8fa197]">Check ≥2 to compare</span>
            </div>
            {history.length === 0 ? (
              <p className="text-xs text-[#8fa197]">No burn severity runs saved yet.</p>
            ) : (
              <div className="max-h-[300px] space-y-1.5 overflow-y-auto pr-1">
                {history.map((r) => (
                  <div
                    key={r.id}
                    className={`flex items-start gap-2 rounded-lg border p-2 text-xs transition ${
                      active?.id === r.id
                        ? "border-[#ff6a1a]/60 bg-[#ff6a1a]/12"
                        : "border-[#94ad9e]/20 bg-[#090d0b] hover:border-[#94ad9e]/40"
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={compareIds.includes(r.id)}
                      onChange={() => toggleCompareId(r.id)}
                      aria-label={`Select ${r.name} for multi-sensor comparison`}
                      className="mt-1 accent-[#ff6a1a]"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        setActive(r);
                        setPixelResult(null);
                      }}
                      className="min-w-0 flex-1 text-left"
                    >
                      <div className="truncate font-medium text-white">{r.name}</div>
                      <div className="mt-0.5 flex flex-wrap gap-x-2 text-[10px] text-[#9eb0a5]">
                        <span>{r.summary.sensor_name}</span>
                        <span>{r.event_id}</span>
                        <span>dNBR={r.summary.indices.dnbr?.mean?.toFixed(3) ?? "—"}</span>
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleDelete(r.id)}
                      aria-label={`Delete ${r.name}`}
                      className="rounded p-1 text-[#8fa197] hover:bg-red-950/50 hover:text-red-300"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                ))}
              </div>
            )}

            <button
              type="button"
              disabled={compareIds.length < 2 || comparing}
              onClick={() => void handleCompare()}
              className="flex w-full items-center justify-center gap-2 rounded-lg border border-[#ff6a1a]/45 bg-[#ff6a1a]/12 px-3 py-1.5 text-xs font-medium text-[#ffd2b5] hover:bg-[#ff6a1a]/20 disabled:opacity-40"
            >
              <GitCompareArrows className="h-3.5 w-3.5" aria-hidden="true" />
              {comparing ? "Comparing…" : `Compare Selected Sensors (${compareIds.length})`}
            </button>
            {compareErr && <p className="text-[11px] text-red-300">{compareErr}</p>}
          </div>
        </div>

        {/* Right Analysis Canvas */}
        <div className="space-y-4">
          {!active ? (
            <div className="pyro-card flex min-h-[260px] flex-col items-center justify-center gap-2 p-8 text-center">
              <Flame className="h-8 w-8 text-[#ff8e47]/70" aria-hidden="true" />
              <p className="text-sm font-semibold text-white">Run or select a Burn Severity Assessment</p>
              <p className="max-w-md text-xs text-[#8fa197]">
                Choose a verified single-event Sentinel-2, Landsat 8/9, or MODIS pair on the left to compute real georeferenced dNBR, dNDVI, dNDMI, BAI, RdNBR, RBR, and area summaries.
              </p>
            </div>
          ) : (
            <>
              {/* Active Warnings */}
              {active.summary.warnings.length > 0 && (
                <div className="rounded-xl border border-amber-500/25 bg-[#12100a] px-3.5 py-2.5 text-[11px] text-amber-200/90">
                  {active.summary.warnings.slice(0, 4).map((w, i) => (
                    <div key={i}>• {w}</div>
                  ))}
                </div>
              )}

              {/* Summary KPI Cards */}
              <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
                <div className="pyro-card p-3">
                  <div className="text-[10px] tracking-wider text-[#8fa197] uppercase">Assessed Valid Area</div>
                  <div className="mt-1 font-mono text-lg font-bold text-white">
                    {active.summary.area_summary.total_assessed_ha.toLocaleString(undefined, { maximumFractionDigits: 1 })} ha
                  </div>
                  <div className="text-[10px] text-[#9eb0a5]">{active.summary.grid.valid_coverage_pct}% valid coverage</div>
                </div>
                <div className="pyro-card p-3">
                  <div className="text-[10px] tracking-wider text-[#8fa197] uppercase">Mean dNBR</div>
                  <div className="mt-1 font-mono text-lg font-bold text-[#ff8e47]">
                    {active.summary.indices.dnbr?.mean !== null && active.summary.indices.dnbr?.mean !== undefined
                      ? active.summary.indices.dnbr.mean.toFixed(4)
                      : "N/A"}
                  </div>
                  <div className="text-[10px] text-[#9eb0a5]">
                    Med: {active.summary.indices.dnbr?.median?.toFixed(4) ?? "N/A"}
                  </div>
                </div>
                <div className="pyro-card p-3">
                  <div className="text-[10px] tracking-wider text-[#8fa197] uppercase">Moderate (Low+High)</div>
                  <div className="mt-1 font-mono text-lg font-bold text-orange-300">
                    {active.summary.area_summary.moderate_severity_ha.toLocaleString(undefined, { maximumFractionDigits: 1 })} ha
                  </div>
                  <div className="text-[10px] text-[#9eb0a5]">
                    Low: {active.summary.area_summary.low_severity_ha.toLocaleString(undefined, { maximumFractionDigits: 1 })} ha
                  </div>
                </div>
                <div className="pyro-card p-3">
                  <div className="text-[10px] tracking-wider text-[#8fa197] uppercase">High Severity (dNBR)</div>
                  <div className="mt-1 font-mono text-lg font-bold text-red-400">
                    {active.summary.area_summary.high_severity_ha.toLocaleString(undefined, { maximumFractionDigits: 1 })} ha
                  </div>
                  <div className="text-[10px] text-[#9eb0a5]">
                    {active.summary.pre_date} → {active.summary.post_date} ({active.summary.temporal_gap_days}d)
                  </div>
                </div>
              </div>

              {/* Map Controls */}
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#94ad9e]/22 bg-[#0b110e] px-3 py-2 text-xs">
                <div className="flex flex-wrap gap-1">
                  {([
                    ["severity_png", "Severity Classes"],
                    ["dnbr_png", "dNBR"],
                    ["post_rgb_png", "Post RGB"],
                    ["pre_rgb_png", "Pre RGB"],
                    ...(active.urls.dem_png ? [["dem_png", "DEM Context"] as const] : []),
                  ] as const).map(([k, lbl]) => (
                    <button
                      key={k}
                      type="button"
                      onClick={() => setActiveOverlay(k)}
                      className={`rounded px-2.5 py-1 transition ${
                        activeOverlay === k ? "bg-[#ff6a1a]/25 text-[#ffd2b5]" : "text-[#8fa197] hover:text-white"
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
                <div className="flex w-44 items-center gap-2">
                  <span className="text-[10px] text-[#8fa197]">Opacity</span>
                  <input type="range" min={0.15} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} className="pyro-compare-slider" />
                  <span className="font-mono text-[11px] text-[#ffd07a]">{Math.round(opacity * 100)}%</span>
                </div>
              </div>

              {/* Interactive Georeferenced MapLibre Map + Legend */}
              {active.bounds_wgs84 && (
                <div className="space-y-2">
                  <StudyAreaMap
                    heightClass="h-[420px]"
                    overlays={mapOverlays}
                    overlayOpacity={opacity}
                    showCursorCoords
                    onMapClick={(lon, lat) => void inspectAt(lon, lat)}
                  />
                  {/* Legend */}
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 rounded-lg border border-[#94ad9e]/18 bg-[#0b110e] px-3 py-2 text-[10px] text-[#c7d4cc]">
                    {active.summary.classes.map((c) => (
                      <div key={c.code} className="flex items-center gap-1.5">
                        <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: rgbaToHex(c.rgba) }} />
                        <span className="font-medium text-white">{c.short}</span>
                        <span className="font-mono text-[#8fa197]">{c.range_label}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Pixel Inspector */}
              <div className="pyro-card flex flex-wrap items-center gap-2 p-3 text-xs">
                <Crosshair className="h-4 w-4 text-[#ff8e47]" aria-hidden="true" />
                <span className="font-medium text-white">Pixel Inspector (click map or enter WGS84):</span>
                <input value={pxLon} onChange={(e) => setPxLon(e.target.value)} placeholder="Lon" className="h-7 w-28 rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white" />
                <input value={pxLat} onChange={(e) => setPxLat(e.target.value)} placeholder="Lat" className="h-7 w-28 rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 font-mono text-white" />
                <button
                  type="button"
                  onClick={() => void inspectAt(Number(pxLon), Number(pxLat))}
                  className="h-7 rounded border border-[#ff6a1a]/50 bg-[#ff6a1a]/15 px-3 font-medium text-[#ffe0cc]"
                >
                  Inspect
                </button>
                {pixelResult && (
                  <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-emerald-300">
                    {pixelResult.class_label && <span className="rounded bg-white/10 px-2 py-0.5 text-amber-200">{pixelResult.class_label}</span>}
                    {Object.entries(pixelResult.values).map(([k, v]) => (
                      <span key={k}>{k}={v !== null ? v.toFixed(4) : "NoData"}</span>
                    ))}
                  </div>
                )}
              </div>

              {/* Observation Metadata Table */}
              <div className="pyro-card overflow-hidden p-4">
                <h3 className="mb-2 text-xs font-semibold text-white">Observation Metadata &amp; Band Mapping</h3>
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[680px] text-left text-[11px]">
                    <thead className="border-b border-[#94ad9e]/20 text-[#8fa197]">
                      <tr>
                        <th className="py-1.5 pr-3">Role</th>
                        <th className="py-1.5 pr-3">Date</th>
                        <th className="py-1.5 pr-3">Res / CRS</th>
                        <th className="py-1.5 pr-3">Bands Used</th>
                        <th className="py-1.5 pr-3">Scaling</th>
                        <th className="py-1.5 pr-3">QA / Valid %</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#94ad9e]/10 text-[#d5dfd9]">
                      {active.summary.observations.map((o) => (
                        <tr key={o.role}>
                          <td className="py-1.5 pr-3 font-mono text-[#ffd2b5]">{o.role}</td>
                          <td className="py-1.5 pr-3 font-mono">{o.date}</td>
                          <td className="py-1.5 pr-3 font-mono">{o.resolution[0]} m · {o.crs}</td>
                          <td className="py-1.5 pr-3 font-mono text-[10px]">
                            R:{o.band_used.red} N:{o.band_used.nir} S1:{o.band_used.swir1} S2:{o.band_used.swir2}
                          </td>
                          <td className="py-1.5 pr-3 text-[10px]">{o.scale_note}</td>
                          <td className="py-1.5 pr-3">
                            {o.qa_applied ? `QA OK (${o.cloud_masked_px.toLocaleString()} msk)` : "No QA"} · {o.valid_pct_native}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Charts Row */}
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <div className="pyro-card space-y-2 p-4">
                  <h3 className="flex items-center gap-1.5 text-xs font-semibold text-white">
                    <BarChart3 className="h-3.5 w-3.5 text-[#ff8e47]" aria-hidden="true" />
                    Severity-Class Area (ha) — Reference Thresholds
                  </h3>
                  <div className="h-[240px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={active.summary.classes} margin={{ bottom: 18 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#24332a" />
                        <XAxis dataKey="short" tick={{ fill: "#c6d3cb", fontSize: 10 }} angle={-15} textAnchor="end" />
                        <YAxis tick={{ fill: "#c6d3cb", fontSize: 10 }} />
                        <Tooltip contentStyle={{ background: "#0b110e", border: "1px solid #304137", fontSize: 11 }} />
                        <Bar dataKey="area_ha" name="Area (ha)" radius={[4, 4, 0, 0]}>
                          {active.summary.classes.map((c) => (
                            <Cell key={c.code} fill={rgbaToHex(c.rgba)} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="pyro-card space-y-2 p-4">
                  <h3 className="text-xs font-semibold text-white">dNBR Value Distribution (NBR_pre − NBR_post)</h3>
                  <div className="h-[240px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={active.summary.dnbr_histogram} margin={{ bottom: 18 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#24332a" />
                        <XAxis dataKey="label" tick={{ fill: "#c6d3cb", fontSize: 9 }} interval={2} angle={-25} textAnchor="end" />
                        <YAxis tick={{ fill: "#c6d3cb", fontSize: 10 }} unit="%" />
                        <Tooltip contentStyle={{ background: "#0b110e", border: "1px solid #304137", fontSize: 11 }} />
                        <Bar dataKey="pct" name="% Valid Pixels" fill="#ff6a1a" radius={[2, 2, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="pyro-card space-y-2 p-4">
                  <h3 className="text-xs font-semibold text-white">Pre-Fire vs. Post-Fire Mean Spectral Indices</h3>
                  <div className="h-[220px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={prePostComparisonData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#24332a" />
                        <XAxis dataKey="index" tick={{ fill: "#c6d3cb", fontSize: 11 }} />
                        <YAxis domain={[-0.2, 0.9]} tick={{ fill: "#c6d3cb", fontSize: 10 }} />
                        <Tooltip contentStyle={{ background: "#0b110e", border: "1px solid #304137", fontSize: 11 }} />
                        <Legend wrapperStyle={{ fontSize: 10 }} />
                        <Bar dataKey="pre" name="Pre-fire Mean" fill="#22c55e" radius={[4, 4, 0, 0]} />
                        <Bar dataKey="post" name="Post-fire Mean" fill="#ef4444" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="pyro-card space-y-2 p-4">
                  <h3 className="text-xs font-semibold text-white">Severity Percentage &amp; Relativized Indices</h3>
                  <div className="grid grid-cols-2 gap-2 text-[11px]">
                    <div className="rounded-lg bg-[#090d0b] p-2.5">
                      <div className="text-[#8fa197]">dNDVI (post − pre)</div>
                      <div className="font-mono text-sm font-semibold text-white">{active.summary.indices.dndvi?.mean?.toFixed(4) ?? "N/A"}</div>
                    </div>
                    <div className="rounded-lg bg-[#090d0b] p-2.5">
                      <div className="text-[#8fa197]">dNDMI (post − pre)</div>
                      <div className="font-mono text-sm font-semibold text-white">{active.summary.indices.dndmi?.mean?.toFixed(4) ?? "N/A"}</div>
                    </div>
                    <div className="rounded-lg bg-[#090d0b] p-2.5">
                      <div className="text-[#8fa197]">BAI post (mean)</div>
                      <div className="font-mono text-sm font-semibold text-white">{active.summary.indices.bai_post?.mean?.toFixed(2) ?? "N/A"}</div>
                    </div>
                    <div className="rounded-lg bg-[#090d0b] p-2.5">
                      <div className="text-[#8fa197]">RdNBR / RBR (mean)</div>
                      <div className="font-mono text-xs font-semibold text-white">
                        {active.summary.indices.rdnbr?.mean?.toFixed(2) ?? "—"} / {active.summary.indices.rbr?.mean?.toFixed(4) ?? "—"}
                      </div>
                    </div>
                  </div>
                  <p className="text-[10px] text-[#8fa197]">
                    Zero-denom masked: RdNBR={active.summary.zero_denom_masked.rdnbr_unstable_pre ?? 0} px, RBR={active.summary.zero_denom_masked.rbr_unstable_pre ?? 0} px, BAI_post={active.summary.zero_denom_masked.bai_post ?? 0} px.{" "}
                    {active.summary.thermal_lst_note}
                  </p>
                </div>
              </div>

              {/* Area Summary Table */}
              <div className="pyro-card overflow-hidden p-4">
                <h3 className="mb-2 text-xs font-semibold text-white">
                  Severity Class Area Breakdown ({active.summary.grid.pixel_area_method})
                </h3>
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[600px] text-left text-[11px]">
                    <thead className="border-b border-[#94ad9e]/20 text-[#8fa197]">
                      <tr>
                        <th className="py-1.5 pr-3">Code</th>
                        <th className="py-1.5 pr-3">Class</th>
                        <th className="py-1.5 pr-3">dNBR Range</th>
                        <th className="py-1.5 pr-3 text-right">Pixels</th>
                        <th className="py-1.5 pr-3 text-right">Area (ha)</th>
                        <th className="py-1.5 text-right">% Valid</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#94ad9e]/10 text-[#d5dfd9]">
                      {active.summary.classes.map((c) => (
                        <tr key={c.code}>
                          <td className="py-1.5 pr-3 font-mono">{c.code}</td>
                          <td className="flex items-center gap-2 py-1.5 pr-3">
                            <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: rgbaToHex(c.rgba) }} />
                            <span>{c.label}</span>
                          </td>
                          <td className="py-1.5 pr-3 font-mono text-[#9eb0a5]">{c.range_label}</td>
                          <td className="py-1.5 pr-3 text-right font-mono">{c.pixels.toLocaleString()}</td>
                          <td className="py-1.5 pr-3 text-right font-mono">{c.area_ha.toLocaleString(undefined, { maximumFractionDigits: 2 })}</td>
                          <td className="py-1.5 text-right font-mono">{c.pct_of_valid.toFixed(2)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Export Bundle */}
              <div className="flex flex-wrap gap-2">
                {([
                  ["dnbr_tif", "dNBR.tif", Download],
                  ["dndvi_tif", "dNDVI.tif", Download],
                  ["dndmi_tif", "dNDMI.tif", Download],
                  ["severity_classes_tif", "severity_classes.tif", Download],
                  ["severity_statistics_csv", "severity_statistics.csv", FileSpreadsheet],
                  ["severity_area_summary_csv", "severity_area_summary.csv", FileSpreadsheet],
                  ["analysis_config_json", "analysis_config.json", FileJson],
                  ["dataset_provenance_json", "dataset_provenance.json", FileJson],
                  ["study_area_geojson", "study_area.geojson", Download],
                  ["scientific_limitations_md", "scientific_limitations.md", FileText],
                  ["report_pdf", "report.pdf", FileText],
                ] as const).map(([k, lbl, Icon]) =>
                  active.urls[k] ? (
                    <a
                      key={k}
                      href={api.assetUrl(active.urls[k])}
                      download
                      className="inline-flex items-center gap-1.5 rounded-lg border border-[#94ad9e]/30 bg-[#0b110e] px-3 py-1.5 text-xs text-[#d5dfd9] hover:border-[#ff6a1a]/60 hover:text-white"
                    >
                      <Icon className="h-3.5 w-3.5 text-[#ff8e47]" aria-hidden="true" />
                      {lbl}
                    </a>
                  ) : null
                )}
              </div>
            </>
          )}

          {/* Multi-Sensor Comparison Results */}
          {compareResult && (
            <div className="pyro-card space-y-3 border-[#ff6a1a]/35 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
                  <GitCompareArrows className="h-4 w-4 text-[#ff8e47]" aria-hidden="true" />
                  Multi-Sensor Severity Comparison — {compareResult.event_id}
                </h3>
                <span className="font-mono text-[10px] text-[#9eb0a5]">
                  Common coarsest grid: {compareResult.common_grid.width}×{compareResult.common_grid.height} @ {compareResult.common_grid.resolution_m[0]} m ({compareResult.common_grid.crs})
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[680px] text-left text-[11px]">
                  <thead className="border-b border-[#94ad9e]/20 text-[#8fa197]">
                    <tr>
                      <th className="py-1.5 pr-3">Sensor Pair</th>
                      <th className="py-1.5 pr-3">Date Diff (pre/post)</th>
                      <th className="py-1.5 pr-3 text-right">Common px</th>
                      <th className="py-1.5 pr-3 text-right">Pearson r</th>
                      <th className="py-1.5 pr-3 text-right">Spearman ρ</th>
                      <th className="py-1.5 pr-3 text-right">MAE / RMSE</th>
                      <th className="py-1.5 text-right">Class Agree / κ*</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#94ad9e]/10 text-[#d5dfd9]">
                    {compareResult.pairwise_agreement.map((p, idx) => (
                      <tr key={idx}>
                        <td className="py-1.5 pr-3">{p.sensor_a} ({p.res_a_m}m) vs {p.sensor_b} ({p.res_b_m}m)</td>
                        <td className="py-1.5 pr-3 font-mono">{p.pre_date_diff_days}d / {p.post_date_diff_days}d</td>
                        <td className="py-1.5 pr-3 text-right font-mono">{p.common_pixels.toLocaleString()}</td>
                        <td className="py-1.5 pr-3 text-right font-mono">{p.pearson_r?.toFixed(4) ?? "—"}</td>
                        <td className="py-1.5 pr-3 text-right font-mono">{p.spearman_rho?.toFixed(4) ?? "—"}</td>
                        <td className="py-1.5 pr-3 text-right font-mono">{p.mae_dnbr?.toFixed(4) ?? "—"} / {p.rmse_dnbr?.toFixed(4) ?? "—"}</td>
                        <td className="py-1.5 text-right font-mono">{p.class_agreement_pct?.toFixed(1) ?? "—"}% / {p.inter_sensor_kappa?.toFixed(4) ?? "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="h-[220px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={compareResult.native_and_common_summaries}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#24332a" />
                    <XAxis dataKey="sensor_name" tick={{ fill: "#c6d3cb", fontSize: 10 }} />
                    <YAxis tick={{ fill: "#c6d3cb", fontSize: 10 }} />
                    <Tooltip contentStyle={{ background: "#0b110e", border: "1px solid #304137", fontSize: 11 }} />
                    <Legend wrapperStyle={{ fontSize: 10 }} />
                    <Bar dataKey="dnbr_mean_native" name="Mean dNBR (native)" fill="#ff6a1a" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="dnbr_mean_common_grid" name="Mean dNBR (common grid)" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <ul className="space-y-0.5 text-[10px] text-[#9eb0a5]">
                {compareResult.resampling_notes.map((n, i) => <li key={i}>• {n}</li>)}
                {compareResult.limitations.map((l, i) => <li key={`l${i}`} className="text-amber-200/80">! {l}</li>)}
              </ul>
              <p className="text-[10px] text-[#8fa197]">
                * Inter-sensor agreement only — NOT ground-truth burn-severity accuracy. Saved event groups available: {Object.keys(sameEventGroups).join(", ")}.
              </p>
            </div>
          )}

          {/* Dataset Compatibility & Reference-Label Audit Table */}
          {compatRows.length > 0 && (
            <div className="pyro-card overflow-hidden p-4">
              <h3 className="mb-2 text-xs font-semibold text-white">Local Dataset &amp; Reference-Label Compatibility Audit</h3>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[720px] text-left text-[10px]">
                  <thead className="border-b border-[#94ad9e]/20 text-[#8fa197]">
                    <tr>
                      <th className="py-1.5 pr-3">Dataset</th>
                      <th className="py-1.5 pr-3">Pairing</th>
                      <th className="py-1.5 pr-3">Res / QA</th>
                      <th className="py-1.5 pr-3">Label Category</th>
                      <th className="py-1.5 pr-3">Severity Truth?</th>
                      <th className="py-1.5">Key Caveat</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#94ad9e]/10 text-[#c7d4cc]">
                    {compatRows.map((row) => (
                      <tr key={row.dataset_id}>
                        <td className="py-1.5 pr-3 font-medium text-white">{row.dataset_name}</td>
                        <td className="py-1.5 pr-3">{row.temporal_pairing}</td>
                        <td className="py-1.5 pr-3 font-mono">{row.spatial_res_m} m · {row.qa_type}</td>
                        <td className="py-1.5 pr-3 font-mono text-[#ffd2b5]">{row.label_category}</td>
                        <td className={`py-1.5 pr-3 font-semibold ${row.severity_ground_truth === "no" ? "text-amber-300" : "text-sky-300"}`}>
                          {row.severity_ground_truth}
                        </td>
                        <td className="py-1.5 text-[#9eb0a5]">{row.notes}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
