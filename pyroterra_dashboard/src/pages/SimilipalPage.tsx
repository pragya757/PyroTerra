import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Download,
  FileJson,
  FileSpreadsheet,
  FileText,
  Flame,
  Layers,
  MapPin,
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

/* eslint-disable @typescript-eslint/no-explicit-any */
type AnyRec = Record<string, any>;

function rgbaToHex(rgba: number[]): string {
  const [r, g, b] = rgba;
  return `#${[r, g, b].map((x) => Math.max(0, Math.min(255, x)).toString(16).padStart(2, "0")).join("")}`;
}

const CAPABILITY_LAYERS = [
  ["post_rgb_png", "Post RGB"],
  ["pre_rgb_png", "Pre RGB"],
  ["post_falsecolor_png", "Post False-Color (NIR)"],
  ["pred_mask_png", "Burned-Area Pred (Zero-Shot)"],
  ["refined_mask_png", "Refined Mask"],
  ["refinement_diff_png", "Refinement Diff"],
  ["severity_png", "Severity Classes (USGS Ref)"],
  ["dnbr_png", "dNBR"],
  ["dndvi_png", "dNDVI"],
  ["dndmi_png", "dNDMI"],
  ["mcd64a1_png", "MCD64A1 Ref (500 m)"],
  ["dem_png", "DEM Context (30 m)"],
] as const;

export function SimilipalPage() {
  const [inventory, setInventory] = useState<AnyRec | null>(null);
  const [workflows, setWorkflows] = useState<AnyRec[]>([]);
  const [active, setActive] = useState<AnyRec | null>(null);

  const [seasonId, setSeasonId] = useState<"similipal_2021" | "similipal_2023">("similipal_2021");
  const [modelId, setModelId] = useState<"siamese_unet" | "mtu_net">("siamese_unet");
  const [seed, setSeed] = useState<42 | 123 | 2024>(42);
  const [name, setName] = useState("Similipal 2021 — Full Impact Assessment");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [opacity, setOpacity] = useState(0.85);
  const [activeLayer, setActiveLayer] = useState<string>("severity_png");
  const [vectorLayer, setVectorLayer] = useState<"none" | "pred" | "refined" | "globfire" | "hydro">("refined");

  const loadAll = useCallback(async () => {
    try {
      const [inv, wfs] = await Promise.all([api.getSimilipalInventory(), api.listSimilipalWorkflows()]);
      setInventory(inv);
      const list = (wfs.workflows ?? []) as AnyRec[];
      setWorkflows(list);
      if (list.length > 0) setActive((prev) => prev ?? list[0]);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load Similipal Hub.");
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const handleSeasonChange = (s: "similipal_2021" | "similipal_2023") => {
    setSeasonId(s);
    setName(`${s === "similipal_2021" ? "Similipal 2021" : "Similipal 2023"} — Full Impact Assessment`);
  };

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    try {
      const rec = await api.runSimilipalWorkflow({
        name: name.trim() || `${seasonId} Assessment`,
        season_id: seasonId,
        model_id: modelId,
        seed,
        tile_stride: 384,
      });
      setWorkflows((prev) => [rec, ...prev]);
      setActive(rec);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Similipal workflow execution failed.");
    } finally {
      setRunning(false);
    }
  };

  const handleSelectWorkflow = (w: AnyRec) => {
    setActive(w);
    if (vectorLayer === "globfire" && !w?.urls?.globfire_geojson) {
      setVectorLayer("refined");
    }
    if (!w?.urls?.[activeLayer]) {
      setActiveLayer("severity_png");
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteSimilipalWorkflow(id);
      setWorkflows((prev) => {
        const next = prev.filter((x) => x.id !== id);
        if (active?.id === id) {
          const fallback = next[0] ?? null;
          setActive(fallback);
          if (vectorLayer === "globfire" && !fallback?.urls?.globfire_geojson) setVectorLayer("refined");
        }
        return next;
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to delete workflow.");
    }
  };

  const coreStudyAreaPoly = useMemo<GeoJSON.Polygon | null>(() => {
    const bx = active?.summary?.bbox_wgs84;
    if (!Array.isArray(bx) || bx.length !== 4) return null;
    const [minx, miny, maxx, maxy] = bx as number[];
    return {
      type: "Polygon",
      coordinates: [[[minx, miny], [maxx, miny], [maxx, maxy], [minx, maxy], [minx, miny]]],
    };
  }, [active]);

  const vectorStyle = useMemo(() => {
    if (vectorLayer === "pred") return { fill: "#ff561a", line: "#ff561a", fillOpacity: 0.14 };
    if (vectorLayer === "refined") return { fill: "#f59e0b", line: "#fbbf24", fillOpacity: 0.16 };
    if (vectorLayer === "globfire") return { fill: "#10b981", line: "#059669", fillOpacity: 0.16 };
    if (vectorLayer === "hydro") return { fill: "#64748b", line: "#334155", fillOpacity: 0.06 };
    return { fill: "#ff6a1a", line: "#ff9f61", fillOpacity: 0.2 };
  }, [vectorLayer]);

  const overlays = useMemo<RasterOverlayLayer[]>(() => {
    if (!active?.bounds_wgs84) return [];
    const u = active.urls ?? {};
    const out: RasterOverlayLayer[] = [];
    for (const [key, label] of CAPABILITY_LAYERS) {
      if (!u[key]) continue;
      out.push({
        id: key,
        label,
        url: api.assetUrl(u[key]),
        coordinates: active.bounds_wgs84,
        opacity: key === "post_rgb_png" || key === "pre_rgb_png" ? 1 : 0.9,
        visible: key === activeLayer || (key === "post_rgb_png" && activeLayer !== "pre_rgb_png" && activeLayer !== "post_falsecolor_png"),
      });
    }
    return out;
  }, [active, activeLayer]);

  const vectorUrl = useMemo(() => {
    if (!active?.urls) return null;
    if (vectorLayer === "pred") return active.urls.pred_polygons_geojson ? api.assetUrl(active.urls.pred_polygons_geojson) : null;
    if (vectorLayer === "refined") return active.urls.refined_polygons_geojson ? api.assetUrl(active.urls.refined_polygons_geojson) : null;
    if (vectorLayer === "globfire") return active.urls.globfire_geojson ? api.assetUrl(active.urls.globfire_geojson) : null;
    if (vectorLayer === "hydro") return active.urls.hydrobasins_geojson ? api.assetUrl(active.urls.hydrobasins_geojson) : null;
    return null;
  }, [active, vectorLayer]);

  const s = active?.summary ?? null;

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 text-[11px] font-semibold tracking-wider text-[#ff8e47] uppercase">
            <MapPin className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Reference Study Area · Similipal Forest, Odisha, India (EPSG:32645)</span>
          </div>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-white">Similipal Unified Wildfire Hub</h1>
          <p className="mt-1 max-w-3xl text-xs text-[#9eb0a5]">
            End-to-end 14-step orchestration integrating all 7 PyroTerra capabilities on actual Similipal Sentinel-2 L2A (20 m),
            Landsat 8/9 C2 L2 (30 m), and MODIS MOD09GA (500 m) datasets — keeping the 2021 and 2023 fire seasons strictly separated.
          </p>
        </div>
        <div className="rounded-lg border border-amber-500/35 bg-amber-950/35 px-3 py-1.5 text-[11px] text-amber-200">
          Zero-shot transfer &amp; ref thresholds unvalidated locally
        </div>
      </div>

      {/* Scientific Honesty Banner */}
      <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/30 bg-amber-950/25 px-4 py-3 text-xs text-amber-100/90">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" aria-hidden="true" />
        <p className="text-[11px] leading-relaxed">
          <strong>Scientific Safeguards:</strong> No Similipal-trained model checkpoint or pixel-perfect ground-truth burn/severity mask exists locally.
          Zero-shot burned-area detection uses CaBuAr-trained weights (<code>Siamese U-Net A1</code> or <code>MTU-Net</code>) with Hann-blended overlap tiling.
          {inventory?.phase2_a5_inputs?.ready ? (
            <>
              <code>WST-MTUNet (A5)</code> Phase 2 inputs are <strong>READY</strong> (5-band terrain incl. TPI &amp; rasterized HydroBASINS L12, 1660×1667, 20 m); this hub runner executes Siamese A1 &amp; MTU-Net only (A5 runnable via Upload/Processing or Streamlit).
            </>
          ) : (
            <>
              <code>WST-MTUNet (A5)</code> is <strong>BLOCKED</strong> (missing 5th terrain channel &amp; rasterized HydroBASINS grid).
            </>
          )}
          Thermal LST is disabled (no <code>ST_B10</code> band). 2021 and 2023 are never merged into one recovery curve.
        </p>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-xl border border-red-500/40 bg-red-950/35 px-4 py-2.5 text-xs text-red-200">
          <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[350px_1fr]">
        {/* Left Controls */}
        <div className="space-y-4">
          <div className="pyro-card space-y-3 p-4">
            <h2 className="flex items-center gap-1.5 text-sm font-semibold text-white">
              <Flame className="h-4 w-4 text-[#ff8e47]" /> Run 14-Step Assessment
            </h2>
            <label className="block space-y-1 text-xs">
              <span className="text-[#9eb0a5]">Fire Season (Strictly Separated)</span>
              <select
                value={seasonId}
                onChange={(e) => handleSeasonChange(e.target.value as "similipal_2021" | "similipal_2023")}
                className="w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 py-2 text-xs text-white"
              >
                <option value="similipal_2021">Similipal 2021 (Feb–Mar 2021)</option>
                <option value="similipal_2023">Similipal 2023 (Jan–Mar 2023)</option>
              </select>
            </label>
            <div className="grid grid-cols-2 gap-2 text-xs">
              <label className="space-y-1">
                <span className="text-[#9eb0a5]">Zero-Shot Model</span>
                <select value={modelId} onChange={(e) => setModelId(e.target.value as typeof modelId)} className="w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2 py-1.5 text-xs text-white">
                  <option value="siamese_unet">Siamese A1</option>
                  <option value="mtu_net">MTU-Net</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-[#9eb0a5]">Frozen Seed</span>
                <select value={seed} onChange={(e) => setSeed(Number(e.target.value) as typeof seed)} className="w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2 py-1.5 text-xs text-white">
                  <option value={42}>42</option>
                  <option value={123}>123</option>
                  <option value={2024}>2024</option>
                </select>
              </label>
            </div>
            <label className="block space-y-1 text-xs">
              <span className="text-[#9eb0a5]">Assessment Name</span>
              <input value={name} onChange={(e) => setName(e.target.value)} className="w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 py-1.5 text-xs text-white" />
            </label>
            <button
              type="button"
              disabled={running}
              onClick={() => void handleRun()}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#ff6a1a] px-4 py-2 text-xs font-semibold text-white hover:bg-[#ff7a33] disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {running ? "Running 14-Step Pipeline (MPS/CPU)…" : "Run Complete Similipal Workflow"}
            </button>
            <p className="text-[10px] text-[#8fa197]">
              Runs S2/L8-9/MODIS severity, vegetation change, zero-shot detection (stride 384 Hann overlap), boundary refinement, cross-sensor comparison &amp; PDF export.
            </p>
          </div>

          {/* History */}
          <div className="pyro-card space-y-2 p-4">
            <h2 className="text-sm font-semibold text-white">Saved Workflows ({workflows.length})</h2>
            {workflows.length === 0 ? (
              <p className="text-xs text-[#8fa197]">No Similipal workflows executed yet.</p>
            ) : (
              <div className="max-h-60 space-y-1.5 overflow-y-auto pr-1">
                {workflows.map((w) => (
                  <div
                    key={w.id}
                    className={`flex items-start gap-2 rounded-lg border p-2 text-xs ${
                      active?.id === w.id ? "border-[#ff6a1a]/60 bg-[#ff6a1a]/12" : "border-[#94ad9e]/20 bg-[#090d0b]"
                    }`}
                  >
                    <button type="button" onClick={() => handleSelectWorkflow(w)} className="min-w-0 flex-1 text-left">
                      <div className="truncate font-medium text-white">{w.name}</div>
                      <div className="text-[10px] text-[#9eb0a5]">
                        {w.season_id} · {w.summary?.detection?.burned_area_ha ?? "—"} ha · {w.summary?.total_duration_sec ?? "—"}s
                      </div>
                    </button>
                    <button type="button" onClick={() => void handleDelete(w.id)} className="rounded p-1 text-[#8fa197] hover:text-rose-300" aria-label="Delete workflow">
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* 14-Step Tracker */}
          {s?.steps && (
            <div className="pyro-card space-y-1.5 p-4">
              <h2 className="mb-2 text-xs font-semibold text-white uppercase tracking-wider">14-Step Pipeline Log</h2>
              <div className="max-h-[420px] space-y-1.5 overflow-y-auto pr-1 text-[11px]">
                {s.steps.map((st: AnyRec) => (
                  <div key={st.step} className="rounded-lg border border-[#94ad9e]/15 bg-[#090d0b] px-2.5 py-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="flex items-center gap-1.5 font-medium text-white">
                        {st.status === "completed" ? (
                          <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                        ) : (
                          <Clock className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                        )}
                        {st.step}. {st.title}
                      </span>
                      <span className="font-mono text-[10px] text-[#8fa197]">{st.duration_sec}s</span>
                    </div>
                    <p className="mt-0.5 text-[10px] text-[#9eb0a5]">{st.detail}</p>
                    {st.warnings?.map((w: string, i: number) => (
                      <p key={i} className="mt-0.5 text-[10px] text-amber-300/90">! {w}</p>
                    ))}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Right Unified Results Dashboard */}
        <div className="space-y-4">
          {!active || !s ? (
            <div className="pyro-card flex min-h-[260px] flex-col items-center justify-center gap-2 p-8 text-center">
              <Layers className="h-8 w-8 text-[#ff8e47]/70" />
              <p className="text-sm font-semibold text-white">Run or select a Similipal Workflow</p>
              <p className="max-w-md text-xs text-[#8fa197]">
                Executes all feasible capabilities end-to-end on actual Similipal 2021 or 2023 satellite imagery and displays every map, chart, and export here.
              </p>
            </div>
          ) : (
            <>
              {/* Five-Category Scientific Distinction Strip */}
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
                <div className="pyro-card border-[#ff561a]/35 p-3">
                  <div className="text-[10px] font-semibold uppercase tracking-wide text-[#ff9b70]">1. Zero-Shot Predicted</div>
                  <div className="mt-1 font-mono text-lg font-bold text-[#ff8e47]">{s.detection.burned_area_ha.toLocaleString()} ha</div>
                  <div className="font-mono text-[10px] text-[#c7d4cc]">{s.detection.burned_pixels.toLocaleString()} px · {s.detection.burned_pct_of_valid}% valid</div>
                  <div className="mt-0.5 text-[10px] text-amber-300">{s.detection.model_id} s{s.detection.seed} · Unvalidated transfer</div>
                </div>
                <div className="pyro-card border-amber-400/30 p-3">
                  <div className="text-[10px] font-semibold uppercase tracking-wide text-amber-200">2. Refined Burned Area</div>
                  <div className="mt-1 font-mono text-lg font-bold text-white">{s.refinement.refined_burned_ha.toLocaleString()} ha</div>
                  <div className="font-mono text-[10px] text-[#c7d4cc]">{s.refinement.refined_burned_pixels.toLocaleString()} px (net {(s.refinement.added_pixels - s.refinement.removed_pixels) >= 0 ? "+" : ""}{s.refinement.added_pixels - s.refinement.removed_pixels})</div>
                  <div className="mt-0.5 text-[10px] text-[#9eb0a5]">+{s.refinement.added_pixels.toLocaleString()} / −{s.refinement.removed_pixels.toLocaleString()} px · M1 stats-only</div>
                </div>
                <div className="pyro-card border-sky-400/30 p-3">
                  <div className="text-[10px] font-semibold uppercase tracking-wide text-sky-300">3. MCD64A1 Coarse Ref</div>
                  <div className="mt-1 font-mono text-lg font-bold text-sky-300">
                    IoU {s.detection.coarse_mcd64a1_comparison?.iou ?? "—"}
                  </div>
                  <div className="font-mono text-[10px] text-[#c7d4cc]">
                    {s.detection.coarse_mcd64a1_comparison?.mcd64a1_burned_px_in_core != null
                      ? `${(s.detection.coarse_mcd64a1_comparison.mcd64a1_burned_px_in_core * 0.04).toLocaleString(undefined, { maximumFractionDigits: 1 })} ha (${s.detection.coarse_mcd64a1_comparison.mcd64a1_burned_px_in_core.toLocaleString()} px)`
                      : "500 m grid"}
                  </div>
                  <div className="mt-0.5 text-[10px] text-sky-200/80">500 m context ONLY · NOT truth</div>
                </div>
                <div className="pyro-card border-orange-400/30 p-3">
                  <div className="text-[10px] font-semibold uppercase tracking-wide text-orange-200">4. Spectral Severity</div>
                  <div className="mt-1 font-mono text-lg font-bold text-orange-300">dNBR {s.severity_s2.mean_dnbr?.toFixed(4)}</div>
                  <div className="font-mono text-[10px] text-[#c7d4cc]">
                    High: {s.severity_s2.high_ha.toLocaleString()} ha · Mod: {s.severity_s2.mod_ha.toLocaleString()} ha
                  </div>
                  <div className="mt-0.5 text-[10px] text-amber-200/85">USGS dNBR ref ONLY · NOT CBI</div>
                </div>
                <div className="pyro-card border-rose-500/40 bg-rose-950/20 p-3">
                  <div className="text-[10px] font-semibold uppercase tracking-wide text-rose-300">5. Independently Validated</div>
                  <div className="mt-1 font-mono text-lg font-bold text-rose-300">UNAVAILABLE</div>
                  <div className="text-[10px] text-rose-100/85">No field CBI or ≤20 m burn mask</div>
                  <div className="mt-0.5 text-[10px] text-[#9eb0a5]">Veg: dNDVI {s.vegetation_s2.mean_dndvi?.toFixed(3)} · dNDMI {s.vegetation_s2.mean_dndmi?.toFixed(3)}</div>
                </div>
              </div>

              {/* Layer + Vector Controls */}
              <div className="space-y-2 rounded-xl border border-[#94ad9e]/22 bg-[#0b110e] p-3 text-xs">
                <div className="flex flex-wrap gap-1">
                  {CAPABILITY_LAYERS.filter(([k]) => active.urls?.[k]).map(([k, lbl]) => (
                    <button
                      key={k}
                      type="button"
                      onClick={() => setActiveLayer(k)}
                      className={`rounded px-2 py-1 text-[11px] ${activeLayer === k ? "bg-[#ff6a1a]/25 text-[#ffd2b5]" : "text-[#8fa197] hover:text-white"}`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#94ad9e]/15 pt-2">
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                    <span className="text-[#8fa197]">Vector Overlay:</span>
                    {([
                      ["none", "None"],
                      ["pred", "Pred Polygons"],
                      ["refined", "Refined Polygons"],
                      ...(active.urls?.globfire_geojson ? [["globfire", "GlobFire 2021"]] : []),
                      ["hydro", "HydroBASINS L12"],
                    ] as Array<[typeof vectorLayer, string]>).map(([k, lbl]) => (
                      <button key={k} type="button" onClick={() => setVectorLayer(k)} className={`rounded px-2 py-0.5 ${vectorLayer === k ? "bg-sky-500/25 text-sky-200" : "text-[#8fa197] hover:text-white"}`}>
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
              </div>

              {/* Model, Data & Validation Status Provenance Banner (Always follows active workflow) */}
              <div className="pyro-card grid grid-cols-1 gap-3 p-3.5 text-[11px] md:grid-cols-3">
                <div>
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[#8fa197]">Model &amp; Checkpoint Provenance</div>
                  <div className="mt-1 font-mono text-white">{s.detection.model_id} (Seed {s.detection.seed}) · thr={s.detection.threshold_used}</div>
                  <div className="truncate font-mono text-[10px] text-[#9eb0a5]" title={s.detection.checkpoint}>{s.detection.checkpoint}</div>
                  <div className="mt-0.5 text-[10px] text-amber-300">{s.detection.validation_status}</div>
                </div>
                <div>
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[#8fa197]">Data &amp; Study-Area Extent</div>
                  <div className="mt-1 font-mono text-white">{s.season_id} · EPSG:32645 · 20/30/500 m</div>
                  <div className="font-mono text-[10px] text-[#9eb0a5]">S2: {s.dates.sentinel2[0]} → {s.dates.sentinel2[1]} | L8/9: {s.dates.landsat[0]} → {s.dates.landsat[1]}</div>
                  <div className="mt-0.5 text-[10px] text-[#9eb0a5]">Rectangular core clip (no official park boundary locally).</div>
                </div>
                <div>
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[#8fa197]">Refinement &amp; Validation Status</div>
                  <div className="mt-1 font-mono text-white">
                    {s.refinement.original_burned_pixels.toLocaleString()} → {s.refinement.refined_burned_pixels.toLocaleString()} px (ret {s.refinement.retained_pixels.toLocaleString()} / rem {s.refinement.removed_pixels.toLocaleString()} / add {s.refinement.added_pixels.toLocaleString()})
                  </div>
                  <div className="text-[10px] text-[#9eb0a5]">Comps: {s.refinement.original_components} → {s.refinement.refined_components} · {s.refinement.refined_polygon_count} valid polygons</div>
                  <div className="mt-0.5 text-[10px] text-sky-300">Stats-only (NOT claimed as accuracy improvement).</div>
                </div>
              </div>

              {/* Unified Light Geographical MapLibre Map */}
              {active.bounds_wgs84 && (
                <div className="space-y-2">
                  <StudyAreaMap
                    heightClass="h-[460px]"
                    resetKey={active.id}
                    studyAreaGeometry={coreStudyAreaPoly}
                    overlays={overlays}
                    burnedPolygonsGeoJsonUrl={vectorUrl}
                    vectorStyle={vectorStyle}
                    overlayOpacity={opacity}
                    showCursorCoords
                  />
                  {/* Distinct Layer Separation Legend */}
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 rounded-lg border border-[#94ad9e]/18 bg-[#0b110e] px-3 py-2 text-[10px] text-[#c7d4cc]">
                    <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-[#ff561a]" /> Zero-Shot Pred (unvalidated)</span>
                    <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-[#f59e0b]" /> Refined Pred (M1 stats-only)</span>
                    <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-[#38bdf8]" /> MCD64A1 (500 m coarse ref, NOT ground truth)</span>
                    <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm border border-[#f5a623] bg-[#f5a623]/20" /> Core Clip Boundary (rectangular)</span>
                    {active.urls?.globfire_geojson && (
                      <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-[#10b981]" /> GlobFire 2021 (full tile, unclipped ref)</span>
                    )}
                  </div>
                  {/* Exact Severity Thresholds Reference Strip */}
                  <div className="flex flex-wrap items-center gap-x-3.5 gap-y-1 rounded-lg border border-[#94ad9e]/14 bg-[#090d0b] px-3 py-1.5 text-[10px] text-[#9eb0a5]">
                    <span className="font-semibold text-white">USGS-style dNBR Reference Classes (spectral only, NOT field CBI):</span>
                    {s.severity_s2.classes.map((c: AnyRec) => (
                      <span key={c.code} className="inline-flex items-center gap-1">
                        <span className="h-2 w-2 rounded-sm" style={{ backgroundColor: rgbaToHex(c.rgba) }} />
                        <span className="text-[#d5dfd9]">{c.short}</span>
                        <span className="font-mono text-[#8fa197]">{c.range_label}</span>
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {/* Charts (keyed by active.id so no prior-season state persists) */}
              <div key={active.id} className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <div className="pyro-card space-y-2 p-4">
                  <h3 className="text-xs font-semibold text-white">S2 Severity-Class Area (ha, USGS Ref Thresholds)</h3>
                  <div className="h-[230px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={s.severity_s2.classes} margin={{ bottom: 18 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#24332a" />
                        <XAxis dataKey="short" tick={{ fill: "#c6d3cb", fontSize: 10 }} angle={-15} textAnchor="end" />
                        <YAxis tick={{ fill: "#c6d3cb", fontSize: 10 }} />
                        <Tooltip contentStyle={{ background: "#0b110e", border: "1px solid #304137", fontSize: 11 }} />
                        <Bar dataKey="area_ha" name="Area (ha)" radius={[4, 4, 0, 0]}>
                          {s.severity_s2.classes.map((c: AnyRec) => (
                            <Cell key={c.code} fill={rgbaToHex(c.rgba)} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="pyro-card space-y-2 p-4">
                  <h3 className="text-xs font-semibold text-white">Cross-Sensor dNBR Comparison (Native vs. 500 m Grid)</h3>
                  <div className="h-[230px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={s.cross_sensor_compare.native_and_common_summaries}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#24332a" />
                        <XAxis dataKey="sensor_name" tick={{ fill: "#c6d3cb", fontSize: 10 }} />
                        <YAxis tick={{ fill: "#c6d3cb", fontSize: 10 }} />
                        <Tooltip contentStyle={{ background: "#0b110e", border: "1px solid #304137", fontSize: 11 }} />
                        <Legend wrapperStyle={{ fontSize: 10 }} />
                        <Bar dataKey="dnbr_mean_native" name="Native dNBR" fill="#ff6a1a" radius={[4, 4, 0, 0]} />
                        <Bar dataKey="dnbr_mean_common_grid" name="500 m Common Grid" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              {/* Cross-Sensor Table */}
              <div className="pyro-card overflow-hidden p-4">
                <h3 className="mb-2 text-xs font-semibold text-white">Cross-Sensor Agreement ({s.season_id}, 500 m Coarsest Grid — NOT Ground-Truth Accuracy)</h3>
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[640px] text-left text-[11px]">
                    <thead className="border-b border-[#94ad9e]/20 text-[#8fa197]">
                      <tr>
                        <th className="py-1.5 pr-3">Sensor Pair</th>
                        <th className="py-1.5 pr-3 text-right">n (500 m)</th>
                        <th className="py-1.5 pr-3 text-right">Pearson r</th>
                        <th className="py-1.5 pr-3 text-right">MAE / RMSE</th>
                        <th className="py-1.5 text-right">Class Agree / κ*</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#94ad9e]/10 text-[#d5dfd9]">
                      {s.cross_sensor_compare.pairwise_agreement.map((p: AnyRec, i: number) => (
                        <tr key={i}>
                          <td className="py-1.5 pr-3">{p.sensor_a} vs {p.sensor_b}</td>
                          <td className="py-1.5 pr-3 text-right font-mono">{p.common_pixels.toLocaleString()}</td>
                          <td className="py-1.5 pr-3 text-right font-mono">{p.pearson_r?.toFixed(4) ?? "—"}</td>
                          <td className="py-1.5 pr-3 text-right font-mono">{p.mae_dnbr?.toFixed(4) ?? "—"} / {p.rmse_dnbr?.toFixed(4) ?? "—"}</td>
                          <td className="py-1.5 text-right font-mono">{p.class_agreement_pct?.toFixed(1) ?? "—"}% / {p.inter_sensor_kappa?.toFixed(4) ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Downloads */}
              <div className="space-y-2 rounded-xl border border-[#94ad9e]/20 bg-[#0b110e] p-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                  <span className="font-semibold text-white">
                    Exports for Active Workflow: <code className="text-[#ff8e47]">{active.id}</code> ({s.season_id})
                  </span>
                  <span className="text-[10px] text-[#9eb0a5]">
                    S2 {s.dates.sentinel2[0]} → {s.dates.sentinel2[1]} · Unvalidated zero-shot &amp; spectral ref outputs
                  </span>
                </div>
                <div className="flex flex-wrap gap-2">
                  {([
                    ["report_pdf", "Final Assessment PDF", FileText],
                    ["assessment_csv", "Summary CSV", FileSpreadsheet],
                    ["assessment_json", "Manifest JSON", FileJson],
                    ["pred_mask_tif", "Zero-Shot Pred GeoTIFF", Download],
                    ["refined_mask_tif", "Refined Mask GeoTIFF", Download],
                    ["refined_polygons_geojson", "Refined GeoJSON", Download],
                    ["dnbr_tif", "dNBR GeoTIFF", Download],
                    ["dndvi_tif", "dNDVI GeoTIFF", Download],
                    ["dndmi_tif", "dNDMI GeoTIFF", Download],
                    ["severity_classes_tif", "Severity Classes GeoTIFF", Download],
                  ] as const).map(([k, lbl, Icon]) =>
                    active.urls?.[k] ? (
                      <a key={`${active.id}-${k}`} href={api.assetUrl(active.urls[k])} download className="inline-flex items-center gap-1.5 rounded-lg border border-[#94ad9e]/30 bg-[#090d0b] px-3 py-1.5 text-xs text-[#d5dfd9] hover:border-[#ff6a1a]/60 hover:text-white">
                        <Icon className="h-3.5 w-3.5 text-[#ff8e47]" /> {lbl}
                      </a>
                    ) : null
                  )}
                </div>
              </div>
            </>
          )}

          {/* Live Dataset Inventory Summary */}
          {inventory && (
            <div className="pyro-card space-y-2 p-4">
              <h3 className="text-xs font-semibold text-white">Verified Similipal Data Inventory ({inventory.gee_file_count} GEE files + {inventory.phase5_patch_dirs?.reduce((a: number, b: AnyRec) => a + b.npz_count, 0)} Phase-5 NPZ patches)</h3>
              <div className="grid grid-cols-1 gap-3 text-[11px] md:grid-cols-2">
                <div className="rounded-lg border border-emerald-500/25 bg-emerald-950/20 p-2.5">
                  <div className="font-semibold text-emerald-300">Present &amp; Integrated</div>
                  <ul className="mt-1 space-y-0.5 text-[10px] text-[#c7d4cc]">
                    {inventory.coverage_classification.present_and_processed.map((x: string, i: number) => <li key={i}>• {x}</li>)}
                  </ul>
                </div>
                <div className="rounded-lg border border-amber-500/25 bg-amber-950/20 p-2.5">
                  <div className="font-semibold text-amber-300">Missing / Blocked (Honestly Reported)</div>
                  <ul className="mt-1 space-y-0.5 text-[10px] text-amber-100/85">
                    {inventory.coverage_classification.missing_or_blocked.map((x: string, i: number) => <li key={i}>! {x}</li>)}
                  </ul>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
