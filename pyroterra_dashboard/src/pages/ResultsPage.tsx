import { useEffect, useMemo, useState } from "react";
import { Download, FileJson, FileSpreadsheet, Layers } from "lucide-react";
import { StudyAreaMap, type RasterOverlayLayer } from "../components/StudyAreaMap";
import type { PageId, ProjectDetail, ResultRecord } from "../types/pyroterra";
import { api } from "../services/apiClient";

interface ResultsPageProps {
  project: ProjectDetail | null;
  selectedResultId: string | null;
  onSelectResult: (id: string) => void;
  onNavigate: (page: PageId) => void;
}

export function ResultsPage({ project, selectedResultId, onSelectResult, onNavigate }: ResultsPageProps) {
  const [detail, setDetail] = useState<ResultRecord | null>(null);
  const [opacity, setOpacity] = useState(0.8);
  const [error, setError] = useState<string | null>(null);

  const effectiveId = selectedResultId ?? project?.results?.[0]?.id ?? null;

  useEffect(() => {
    if (!effectiveId) {
      setDetail(null);
      return;
    }
    setError(null);
    api
      .getResult(effectiveId)
      .then(setDetail)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load result."));
  }, [effectiveId]);

  const overlays = useMemo<RasterOverlayLayer[]>(() => {
    if (!detail || !detail.bounds_wgs84 || !detail.urls) return [];
    const list: RasterOverlayLayer[] = [];
    const preCoords = (detail.artifacts?.pre_fire_corners_wgs84 as [number, number][] | null) ?? detail.bounds_wgs84;
    if (detail.urls.pre_fire_preview_url) {
      list.push({ id: "pre-fire", label: "Pre-Fire Image", url: api.assetUrl(detail.urls.pre_fire_preview_url), coordinates: preCoords, opacity: 1.0, visible: true });
    }
    if (detail.urls.post_fire_preview_url) {
      list.push({ id: "post-fire", label: "Post-Fire Image", url: api.assetUrl(detail.urls.post_fire_preview_url), coordinates: preCoords, opacity: 1.0, visible: false });
    }
    if (detail.urls.reference_mask_png) {
      list.push({ id: "ref-mask", label: "Reference Mask (GT)", url: api.assetUrl(detail.urls.reference_mask_png), coordinates: detail.bounds_wgs84, opacity: 0.9, visible: true });
    }
    list.push({ id: "confidence", label: "Confidence Heatmap", url: api.assetUrl(detail.urls.confidence_png), coordinates: detail.bounds_wgs84, opacity: 0.75, visible: true });
    list.push({ id: "pred-mask", label: "Predicted Burn Mask", url: api.assetUrl(detail.urls.predicted_mask_png), coordinates: detail.bounds_wgs84, opacity: 1.0, visible: true });
    return list;
  }, [detail]);

  if (!project) {
    return (
      <div className="pyro-card flex flex-col items-center gap-3 p-10 text-center">
        <p className="text-base font-semibold text-white">Select or create a project first</p>
        <button type="button" onClick={() => onNavigate("projects")} className="rounded-lg border border-[#ff6a1a]/55 bg-[#ff6a1a]/18 px-4 py-2 text-xs font-semibold text-[#ffe0cc]">
          Go to Projects
        </button>
      </div>
    );
  }

  return (
    <div className="pyro-fade-in space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Result Analysis &amp; Map Outputs</h1>
          <p className="mt-1 text-sm text-[#a6b4ac]">
            Actual georeferenced burned-area predictions from frozen PyTorch checkpoints. Predictions are clearly distinguished from reference validation.
          </p>
        </div>
        {project.results.length > 0 && (
          <select
            value={effectiveId ?? ""}
            onChange={(e) => onSelectResult(e.target.value)}
            className="h-9 rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-3 text-xs text-white"
          >
            {project.results.map((r) => (
              <option key={r.id} value={r.id} className="bg-[#0e1512]">
                {r.model_id} · Seed {r.seed} · {r.burned_pixels.toLocaleString()} px ({r.id})
              </option>
            ))}
          </select>
        )}
      </div>

      {error && <div className="rounded-xl border border-[#e0483a]/45 bg-[#e0483a]/12 px-4 py-3 text-xs text-[#ffb0a8]">{error}</div>}

      {!detail ? (
        <div className="pyro-card flex flex-col items-center gap-3 p-10 text-center">
          <p className="text-sm font-semibold text-white">No completed inference outputs yet</p>
          <p className="max-w-md text-xs text-[#8fa197]">
            Upload compatible 9-band pre-fire and post-fire GeoTIFFs, validate compatibility, and run a frozen model on the Processing page.
          </p>
          <button type="button" onClick={() => onNavigate("processing")} className="rounded-lg border border-[#ff6a1a]/55 bg-[#ff6a1a]/18 px-4 py-2 text-xs font-semibold text-[#ffe0cc]">
            Open Processing &amp; Models
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
          <div className="space-y-3 xl:col-span-8">
            {detail.bounds_wgs84 && detail.artifacts.georeferenced !== false ? (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#94ad9e]/22 bg-[#0b110e] px-4 py-2 text-xs">
                  <span className="inline-flex items-center gap-1.5 text-[#d5dfd9]">
                    <Layers className="h-3.5 w-3.5 text-[#ff8e47]" aria-hidden="true" />
                    Overlay Opacity
                  </span>
                  <div className="flex w-52 items-center gap-2">
                    <input
                      type="range"
                      min={0.1}
                      max={1}
                      step={0.05}
                      value={opacity}
                      onChange={(e) => setOpacity(Number(e.target.value))}
                      className="pyro-compare-slider"
                    />
                    <span className="font-mono text-[11px] text-[#ffd07a]">{Math.round(opacity * 100)}%</span>
                  </div>
                </div>

                <StudyAreaMap
                  heightClass="h-[540px]"
                  studyAreaGeometry={project.study_area?.geometry ?? null}
                  overlays={overlays}
                  burnedPolygonsGeoJsonUrl={detail.urls?.predicted_mask_geojson ? api.assetUrl(detail.urls.predicted_mask_geojson) : null}
                  overlayOpacity={opacity}
                />
              </>
            ) : (
              <div className="pyro-card space-y-3 p-4">
                <div className="rounded-lg border border-[#f5a623]/35 bg-[#f5a623]/10 px-3 py-2 text-xs text-[#ffd894]">
                  No verified CRS/affine transform was available for this input — map placement &amp; GeoTIFF/GeoJSON export are intentionally disabled. Showing pixel-space prediction overlays:
                </div>
                {detail.urls && (
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    <div className="space-y-1">
                      <div className="text-[11px] text-[#a6b4ac]">Predicted Burn Mask</div>
                      <img src={api.assetUrl(detail.urls.predicted_mask_png)} alt="Predicted mask" className="w-full rounded-lg border border-white/15 bg-black/50" />
                    </div>
                    <div className="space-y-1">
                      <div className="text-[11px] text-[#a6b4ac]">Confidence Heatmap</div>
                      <img src={api.assetUrl(detail.urls.confidence_png)} alt="Confidence heatmap" className="w-full rounded-lg border border-white/15 bg-black/50" />
                    </div>
                  </div>
                )}
              </div>
            )}

            <div className="flex flex-wrap items-center gap-4 text-[11px] text-[#b6c4bc]">
              <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-[#ff561a]" /> Predicted Burned</span>
              <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-[#36b5c9]" /> Reference Mask (when supplied)</span>
              <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm border border-[#f5a623]" /> Study Area Boundary</span>
            </div>
          </div>

          <aside className="space-y-4 xl:col-span-4">
            <div className="pyro-card space-y-2.5 p-4">
              <h2 className="text-sm font-semibold text-white">Model Prediction Summary</h2>
              <dl className="space-y-1.5 text-xs">
                <div className="flex justify-between"><dt className="text-[#84958c]">Model</dt><dd className="font-mono text-[#ff9f61]">{detail.model_id} (seed {detail.seed})</dd></div>
                <div className="flex justify-between"><dt className="text-[#84958c]">Locked Threshold τ*</dt><dd className="font-mono text-white">{detail.threshold_used}</dd></div>
                <div className="flex justify-between"><dt className="text-[#84958c]">Device</dt><dd className="font-mono text-white">{detail.artifacts.device ?? "—"}</dd></div>
                <div className="flex justify-between"><dt className="text-[#84958c]">Valid Pixels</dt><dd className="font-mono text-white">{detail.valid_pixels.toLocaleString()}</dd></div>
                <div className="flex justify-between"><dt className="text-[#84958c]">Predicted Burned px</dt><dd className="font-mono text-[#ffd07a]">{detail.burned_pixels.toLocaleString()}</dd></div>
                <div className="flex justify-between"><dt className="text-[#84958c]">Burned % of Valid</dt><dd className="font-mono text-white">{detail.burned_pct_of_valid}%</dd></div>
                <div className="flex justify-between"><dt className="text-[#84958c]">Predicted Area (ha)</dt><dd className="font-mono text-[#7ee0a8]">{detail.burned_area_ha !== null ? `${detail.burned_area_ha} ha` : "N/A (geographic CRS)"}</dd></div>
                <div className="flex justify-between"><dt className="text-[#84958c]">Burn Polygons</dt><dd className="font-mono text-white">{detail.artifacts.polygon_count ?? 0}</dd></div>
              </dl>
            </div>

            <div className="pyro-card space-y-2.5 p-4">
              <h2 className="text-sm font-semibold text-white">Reference Validation Metrics</h2>
              {detail.has_reference_mask && detail.metrics ? (
                <div className="space-y-3">
                  <dl className="grid grid-cols-2 gap-2 text-xs">
                    <div className="rounded bg-black/25 p-2"><dt className="text-[10px] text-[#84958c]">Precision</dt><dd className="font-mono text-sm text-white">{detail.metrics.precision !== null ? detail.metrics.precision.toFixed(4) : "N/A"}</dd></div>
                    <div className="rounded bg-black/25 p-2"><dt className="text-[10px] text-[#84958c]">Recall</dt><dd className="font-mono text-sm text-white">{detail.metrics.recall !== null ? detail.metrics.recall.toFixed(4) : "N/A"}</dd></div>
                    <div className="rounded bg-black/25 p-2"><dt className="text-[10px] text-[#84958c]">Dice / F1</dt><dd className="font-mono text-sm text-[#7ee0a8]">{detail.metrics.dice_f1 !== null ? detail.metrics.dice_f1.toFixed(4) : "N/A"}</dd></div>
                    <div className="rounded bg-black/25 p-2"><dt className="text-[10px] text-[#84958c]">IoU</dt><dd className="font-mono text-sm text-white">{detail.metrics.iou !== null ? detail.metrics.iou.toFixed(4) : "N/A"}</dd></div>
                    <div className="rounded bg-black/25 p-2"><dt className="text-[10px] text-[#84958c]">PR-AUC</dt><dd className="font-mono text-sm text-[#ffd07a]">{detail.metrics.pr_auc !== null ? detail.metrics.pr_auc.toFixed(4) : "N/A"}</dd></div>
                    <div className="rounded bg-black/25 p-2"><dt className="text-[10px] text-[#84958c]">FPR</dt><dd className="font-mono text-sm text-white">{detail.metrics.fp_rate !== null ? detail.metrics.fp_rate.toFixed(5) : "N/A"}</dd></div>
                  </dl>
                  <div className="border-t border-[#94ad9e]/14 pt-2.5">
                    <div className="mb-1.5 text-[10px] font-semibold tracking-wider text-[#99a9a0] uppercase">
                      Confusion Matrix (Valid Pixels = {detail.metrics.evaluated_pixels.toLocaleString()})
                    </div>
                    <div className="grid grid-cols-2 gap-1.5 text-center font-mono text-[11px]">
                      <div className="rounded border border-[#3ea36b]/35 bg-[#3ea36b]/12 p-2">
                        <div className="text-[10px] text-[#9cecc0]">TP (Burn → Burn)</div>
                        <div className="text-sm font-semibold text-white">{detail.metrics.tp.toLocaleString()}</div>
                      </div>
                      <div className="rounded border border-[#e0483a]/35 bg-[#e0483a]/12 p-2">
                        <div className="text-[10px] text-[#ffb0a8]">FP (Unburn → Burn)</div>
                        <div className="text-sm font-semibold text-white">{detail.metrics.fp.toLocaleString()}</div>
                      </div>
                      <div className="rounded border border-[#f5a623]/35 bg-[#f5a623]/12 p-2">
                        <div className="text-[10px] text-[#ffd894]">FN (Burn → Unburn)</div>
                        <div className="text-sm font-semibold text-white">{detail.metrics.fn.toLocaleString()}</div>
                      </div>
                      <div className="rounded border border-[#94ad9e]/25 bg-black/30 p-2">
                        <div className="text-[10px] text-[#a6b4ac]">TN (Unburn → Unburn)</div>
                        <div className="text-sm font-semibold text-white">{detail.metrics.tn.toLocaleString()}</div>
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                <p className="rounded-lg border border-[#36b5c9]/30 bg-[#36b5c9]/8 p-2.5 text-[11px] text-[#bceef7]">
                  No ground-truth reference mask was supplied for this run. Evaluation metrics are intentionally omitted — this output is an unvalidated model prediction only.
                </p>
              )}
            </div>

            {detail.urls && (
              <div className="pyro-card space-y-2 p-4">
                <h2 className="text-sm font-semibold text-white">Download Outputs</h2>
                <div className="grid grid-cols-1 gap-1.5 text-xs">
                  {detail.urls.predicted_mask_tif && (
                    <a href={api.assetUrl(detail.urls.predicted_mask_tif)} className="inline-flex items-center justify-between rounded-lg border border-[#94ad9e]/22 bg-white/5 px-3 py-2 text-[#e4ece7] hover:border-[#ff6a1a]">
                      <span>Predicted Mask (GeoTIFF)</span><Download className="h-3.5 w-3.5 text-[#ff8e47]" />
                    </a>
                  )}
                  {detail.urls.probability_map_tif && (
                    <a href={api.assetUrl(detail.urls.probability_map_tif)} className="inline-flex items-center justify-between rounded-lg border border-[#94ad9e]/22 bg-white/5 px-3 py-2 text-[#e4ece7] hover:border-[#ff6a1a]">
                      <span>Probability Map (GeoTIFF)</span><Download className="h-3.5 w-3.5 text-[#ff8e47]" />
                    </a>
                  )}
                  {detail.urls.predicted_mask_geojson && (
                    <a href={api.assetUrl(detail.urls.predicted_mask_geojson)} className="inline-flex items-center justify-between rounded-lg border border-[#94ad9e]/22 bg-white/5 px-3 py-2 text-[#e4ece7] hover:border-[#f5a623]">
                      <span>Burned Polygons (GeoJSON)</span><Download className="h-3.5 w-3.5 text-[#ffd07a]" />
                    </a>
                  )}
                  <div className="grid grid-cols-2 gap-1.5">
                    <a href={api.assetUrl(detail.urls.report_json)} className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#94ad9e]/22 bg-white/5 px-2 py-2 text-[#d5dfd9] hover:border-[#36b5c9]">
                      <FileJson className="h-3.5 w-3.5 text-[#7ce1f0]" /> JSON
                    </a>
                    <a href={api.assetUrl(detail.urls.report_csv)} className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[#94ad9e]/22 bg-white/5 px-2 py-2 text-[#d5dfd9] hover:border-[#3ea36b]">
                      <FileSpreadsheet className="h-3.5 w-3.5 text-[#7ee0a8]" /> CSV
                    </a>
                  </div>
                </div>
              </div>
            )}
          </aside>
        </div>
      )}
    </div>
  );
}
