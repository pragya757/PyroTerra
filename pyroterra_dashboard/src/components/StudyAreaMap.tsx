import { useEffect, useRef, useState } from "react";
import maplibregl from "maplibre-gl";
import { Layers, Pentagon, Square, Trash2, Undo2 } from "lucide-react";
import { BASEMAP_FALLBACK, BASEMAP_PRIMARY, createGlobalBasemapStyle } from "../config/basemapConfig";

export interface RasterOverlayLayer {
  id: string;
  label: string;
  url: string;
  coordinates: [number, number][]; // [TL, TR, BR, BL] EPSG:4326
  opacity?: number;
  visible?: boolean;
}

interface StudyAreaMapProps {
  heightClass?: string;
  initialCenter?: [number, number];
  initialZoom?: number;
  flyToTarget?: { center: [number, number]; zoom: number; nonce: number } | null;
  studyAreaGeometry?: GeoJSON.Polygon | GeoJSON.MultiPolygon | null;
  rasterFootprints?: GeoJSON.FeatureCollection | null;
  overlays?: RasterOverlayLayer[];
  burnedPolygonsGeoJsonUrl?: string | null;
  vectorStyle?: { fill: string; line: string; fillOpacity?: number };
  overlayOpacity?: number;
  resetKey?: string;
  onGeometryChange?: (geom: GeoJSON.Polygon | null) => void;
  onMapClick?: (lon: number, lat: number) => void;
  showCursorCoords?: boolean;
  drawable?: boolean;
}

function buildRectPolygon(p1: [number, number], p2: [number, number]): GeoJSON.Polygon {
  const minx = Math.min(p1[0], p2[0]);
  const maxx = Math.max(p1[0], p2[0]);
  const miny = Math.min(p1[1], p2[1]);
  const maxy = Math.max(p1[1], p2[1]);
  return {
    type: "Polygon",
    coordinates: [
      [
        [minx, miny],
        [maxx, miny],
        [maxx, maxy],
        [minx, maxy],
        [minx, miny],
      ],
    ],
  };
}

function fitBoundsFromCoords(map: maplibregl.Map, geom: GeoJSON.Polygon | GeoJSON.MultiPolygon) {
  const pts: [number, number][] = [];
  if (geom.type === "Polygon") {
    for (const ring of geom.coordinates) for (const c of ring) pts.push([c[0], c[1]]);
  } else {
    for (const poly of geom.coordinates) for (const ring of poly) for (const c of ring) pts.push([c[0], c[1]]);
  }
  if (!pts.length) return;
  const b = new maplibregl.LngLatBounds(pts[0], pts[0]);
  for (const pt of pts.slice(1)) b.extend(pt);
  map.fitBounds(b, { padding: 60, maxZoom: 13, duration: 700 });
}

export function StudyAreaMap({
  heightClass = "h-[500px]",
  initialCenter = [15.0, 26.0],
  initialZoom = 2.0,
  flyToTarget = null,
  studyAreaGeometry = null,
  rasterFootprints = null,
  overlays = [],
  burnedPolygonsGeoJsonUrl = null,
  vectorStyle,
  overlayOpacity = 0.78,
  resetKey,
  onGeometryChange,
  onMapClick,
  showCursorCoords = false,
  drawable = false,
}: StudyAreaMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const [ready, setReady] = useState(false);
  const [basemapLoading, setBasemapLoading] = useState(true);
  const [tileWarning, setTileWarning] = useState(false);
  const [fallbackFailed, setFallbackFailed] = useState(false);
  const [cursorCoords, setCursorCoords] = useState<[number, number] | null>(null);
  const [drawMode, setDrawMode] = useState<"none" | "rectangle" | "polygon">("none");
  const [vertices, setVertices] = useState<[number, number][]>([]);
  const [layerVis, setLayerVis] = useState<Record<string, boolean>>({});
  const drawModeRef = useRef(drawMode);
  const verticesRef = useRef(vertices);
  const onGeomRef = useRef(onGeometryChange);
  const onClickRef = useRef(onMapClick);
  const lastOverlayUrlRef = useRef<Record<string, string>>({});
  drawModeRef.current = drawMode;
  verticesRef.current = vertices;
  onGeomRef.current = onGeometryChange;
  onClickRef.current = onMapClick;

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: createGlobalBasemapStyle(),
      center: initialCenter,
      zoom: initialZoom,
      attributionControl: false,
    });

    map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "top-right");
    map.addControl(new maplibregl.ScaleControl({ maxWidth: 120, unit: "metric" }), "bottom-right");
    map.addControl(new maplibregl.AttributionControl({ compact: false }), "bottom-left");

    map.on("idle", () => {
      setBasemapLoading(false);
    });

    map.on("load", () => {
      // Subtle graticule grid for visual reference even if network tiles are unreachable
      const gridFeats: GeoJSON.Feature[] = [];
      for (let lon = -180; lon <= 180; lon += 30) {
        gridFeats.push({ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: [[lon, -80], [lon, 80]] } });
      }
      for (let lat = -60; lat <= 80; lat += 20) {
        gridFeats.push({ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: [[-180, lat], [180, lat]] } });
      }
      map.addSource("offline-grid", { type: "geojson", data: { type: "FeatureCollection", features: gridFeats } });
      map.addLayer({ id: "offline-grid-line", type: "line", source: "offline-grid", paint: { "line-color": "rgba(71,85,105,0.16)", "line-width": 1 } });

      // Raster footprints source
      map.addSource("footprints", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addLayer({ id: "footprints-fill", type: "fill", source: "footprints", paint: { "fill-color": "#36b5c9", "fill-opacity": 0.08 } });
      map.addLayer({ id: "footprints-line", type: "line", source: "footprints", paint: { "line-color": "#36b5c9", "line-width": 1.6, "line-dasharray": [4, 2] } });

      // Burned polygons GeoJSON source (from real inference!)
      map.addSource("pred-polygons", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addLayer({ id: "pred-polygons-fill", type: "fill", source: "pred-polygons", paint: { "fill-color": "#ff6a1a", "fill-opacity": 0.25 } });
      map.addLayer({ id: "pred-polygons-line", type: "line", source: "pred-polygons", paint: { "line-color": "#ff9f61", "line-width": 1.5 } });

      // Study area polygon
      map.addSource("study-area", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addLayer({ id: "study-area-fill", type: "fill", source: "study-area", paint: { "fill-color": "#f5a623", "fill-opacity": 0.14 } });
      map.addLayer({ id: "study-area-line", type: "line", source: "study-area", paint: { "line-color": "#f5a623", "line-width": 2.4 } });

      // Draft drawing vertices
      map.addSource("draw-draft", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      map.addLayer({ id: "draw-draft-line", type: "line", source: "draw-draft", paint: { "line-color": "#ff8e47", "line-width": 2, "line-dasharray": [2, 2] } });
      map.addLayer({ id: "draw-draft-pts", type: "circle", source: "draw-draft", paint: { "circle-radius": 5, "circle-color": "#ff6a1a", "circle-stroke-color": "#080b0a", "circle-stroke-width": 1.5 } });

      map.on("click", (e) => {
        const mode = drawModeRef.current;
        if (mode === "none") {
          if (onClickRef.current) onClickRef.current(+e.lngLat.lng.toFixed(6), +e.lngLat.lat.toFixed(6));
          return;
        }
        if (!onGeomRef.current) return;
        const pt: [number, number] = [+e.lngLat.lng.toFixed(6), +e.lngLat.lat.toFixed(6)];
        const prev = verticesRef.current;
        if (mode === "rectangle") {
          if (prev.length === 0) {
            setVertices([pt]);
          } else {
            const poly = buildRectPolygon(prev[0], pt);
            setVertices([]);
            setDrawMode("none");
            onGeomRef.current(poly);
          }
        } else if (mode === "polygon") {
          setVertices([...prev, pt]);
        }
      });

      map.on("mousemove", (e) => {
        if (showCursorCoords) setCursorCoords([+e.lngLat.lng.toFixed(5), +e.lngLat.lat.toFixed(5)]);
      });

      setReady(true);
    });

    let primaryErrCount = 0;
    let fallbackErrCount = 0;
    map.on("error", (ev) => {
      const srcId = String((ev as { sourceId?: string }).sourceId ?? "");
      const msg = String(ev.error?.message ?? "");
      if (srcId === BASEMAP_PRIMARY.id || (msg.includes("tile") && srcId !== BASEMAP_FALLBACK.id)) {
        primaryErrCount += 1;
        if (primaryErrCount >= 3) {
          setTileWarning(true);
          if (map.getLayer(BASEMAP_FALLBACK.layerId)) {
            map.setLayoutProperty(BASEMAP_FALLBACK.layerId, "visibility", "visible");
          }
          if (map.getLayer(BASEMAP_PRIMARY.layerId)) {
            map.setLayoutProperty(BASEMAP_PRIMARY.layerId, "visibility", "none");
          }
        }
      } else if (srcId === BASEMAP_FALLBACK.id) {
        fallbackErrCount += 1;
        if (fallbackErrCount >= 3) {
          setFallbackFailed(true);
        }
      }
    });

    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // Sync cursor
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !ready) return;
    map.getCanvas().style.cursor = drawMode !== "none" ? "crosshair" : "";
  }, [drawMode, ready]);

  // Sync flyTo
  useEffect(() => {
    if (!flyToTarget || !mapRef.current || !ready) return;
    mapRef.current.flyTo({ center: flyToTarget.center, zoom: flyToTarget.zoom, duration: 850 });
  }, [flyToTarget, ready]);

  // Sync study area
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !ready) return;
    const src = map.getSource("study-area") as maplibregl.GeoJSONSource | undefined;
    if (!src) return;
    if (studyAreaGeometry) {
      src.setData({ type: "FeatureCollection", features: [{ type: "Feature", properties: {}, geometry: studyAreaGeometry }] });
      fitBoundsFromCoords(map, studyAreaGeometry);
    } else {
      src.setData({ type: "FeatureCollection", features: [] });
    }
  }, [studyAreaGeometry, ready]);

  // Sync footprints
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !ready) return;
    const src = map.getSource("footprints") as maplibregl.GeoJSONSource | undefined;
    if (!src) return;
    src.setData(rasterFootprints ?? { type: "FeatureCollection", features: [] });
  }, [rasterFootprints, ready]);

  // Sync draft vertices
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !ready) return;
    const src = map.getSource("draw-draft") as maplibregl.GeoJSONSource | undefined;
    if (!src) return;
    const features: GeoJSON.Feature[] = vertices.map((v) => ({
      type: "Feature",
      properties: {},
      geometry: { type: "Point", coordinates: v },
    }));
    if (vertices.length >= 2) {
      features.push({
        type: "Feature",
        properties: {},
        geometry: { type: "LineString", coordinates: vertices },
      });
    }
    src.setData({ type: "FeatureCollection", features });
  }, [vertices, ready]);

  // Sync burned GeoJSON polygons URL (abort stale fetches and clear immediately on switch)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !ready) return;
    const src = map.getSource("pred-polygons") as maplibregl.GeoJSONSource | undefined;
    if (!src) return;
    src.setData({ type: "FeatureCollection", features: [] });
    if (!burnedPolygonsGeoJsonUrl) {
      return;
    }
    const controller = new AbortController();
    let cancelled = false;
    fetch(burnedPolygonsGeoJsonUrl, { signal: controller.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then((gj) => {
        if (cancelled) return;
        const target = map.getSource("pred-polygons") as maplibregl.GeoJSONSource | undefined;
        if (!target) return;
        target.setData(gj ?? { type: "FeatureCollection", features: [] });
      })
      .catch(() => {
        if (cancelled) return;
        const target = map.getSource("pred-polygons") as maplibregl.GeoJSONSource | undefined;
        if (target) target.setData({ type: "FeatureCollection", features: [] });
      });
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [burnedPolygonsGeoJsonUrl, ready]);

  // Reset manual layer checkboxes when switching workflows/seasons so stale state never leaks
  useEffect(() => {
    setLayerVis({});
  }, [resetKey]);

  // Apply distinct vector styling when provided
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !ready) return;
    if (map.getLayer("pred-polygons-fill")) {
      map.setPaintProperty("pred-polygons-fill", "fill-color", vectorStyle?.fill ?? "#ff6a1a");
      map.setPaintProperty("pred-polygons-fill", "fill-opacity", vectorStyle?.fillOpacity ?? 0.22);
    }
    if (map.getLayer("pred-polygons-line")) {
      map.setPaintProperty("pred-polygons-line", "line-color", vectorStyle?.line ?? "#ff9f61");
    }
  }, [vectorStyle, ready]);

  // Sync georeferenced raster image overlays (real outputs & previews!)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !ready) return;
    const activeIds = new Set(overlays.map((o) => `img-${o.id}`));
    // Remove stale overlay layers
    for (const styleLayer of map.getStyle().layers ?? []) {
      if (styleLayer.id.startsWith("img-") && !activeIds.has(styleLayer.id)) {
        map.removeLayer(styleLayer.id);
        if (map.getSource(styleLayer.id)) map.removeSource(styleLayer.id);
        delete lastOverlayUrlRef.current[styleLayer.id];
      }
    }
    const beforeId = map.getLayer("study-area-fill") ? "study-area-fill" : undefined;
    for (const ov of overlays) {
      const lid = `img-${ov.id}`;
      const isVis = layerVis[ov.id] ?? (ov.visible !== false);
      const op = (ov.opacity ?? 1.0) * overlayOpacity;
      if (!map.getSource(lid)) {
        map.addSource(lid, {
          type: "image",
          url: ov.url,
          coordinates: ov.coordinates as [[number, number], [number, number], [number, number], [number, number]],
        });
        lastOverlayUrlRef.current[lid] = ov.url;
        map.addLayer(
          {
            id: lid,
            type: "raster",
            source: lid,
            layout: { visibility: isVis ? "visible" : "none" },
            paint: { "raster-opacity": op, "raster-fade-duration": 0 },
          },
          beforeId
        );
      } else {
        const existingSrc = map.getSource(lid) as maplibregl.ImageSource | undefined;
        if (existingSrc && typeof existingSrc.updateImage === "function" && lastOverlayUrlRef.current[lid] !== ov.url) {
          existingSrc.updateImage({
            url: ov.url,
            coordinates: ov.coordinates as [[number, number], [number, number], [number, number], [number, number]],
          });
          lastOverlayUrlRef.current[lid] = ov.url;
        }
        map.setLayoutProperty(lid, "visibility", isVis ? "visible" : "none");
        map.setPaintProperty(lid, "raster-opacity", op);
      }
    }
    if (overlays.length > 0 && overlays[0].coordinates.length === 4 && !studyAreaGeometry) {
      const c = overlays[0].coordinates;
      const b = new maplibregl.LngLatBounds(c[3], c[1]);
      for (const pt of c) b.extend(pt);
      map.fitBounds(b, { padding: 48, maxZoom: 13, duration: 700 });
    }
  }, [overlays, overlayOpacity, layerVis, ready, studyAreaGeometry]);

  const finishPolygon = () => {
    if (vertices.length < 3 || !onGeometryChange) return;
    const ring = [...vertices, vertices[0]];
    onGeometryChange({ type: "Polygon", coordinates: [ring] });
    setVertices([]);
    setDrawMode("none");
  };

  return (
    <div className="relative overflow-hidden rounded-xl border border-[#94ad9e]/25 bg-[#070b09]">
      <div ref={containerRef} className={`w-full ${heightClass}`} />

      {drawable && (
        <div className="absolute left-3 top-3 z-10 flex flex-wrap items-center gap-1.5 rounded-xl border border-[#94ad9e]/28 bg-[#0a100d]/92 p-2 backdrop-blur-md">
          <button
            type="button"
            onClick={() => {
              setVertices([]);
              setDrawMode(drawMode === "rectangle" ? "none" : "rectangle");
            }}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[11px] font-medium ${
              drawMode === "rectangle" ? "bg-[#ff6a1a] text-[#080b0a]" : "bg-white/6 text-[#d5dfd9] hover:bg-white/12"
            }`}
          >
            <Square className="h-3.5 w-3.5" aria-hidden="true" />
            Rectangle
          </button>
          <button
            type="button"
            onClick={() => {
              setVertices([]);
              setDrawMode(drawMode === "polygon" ? "none" : "polygon");
            }}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[11px] font-medium ${
              drawMode === "polygon" ? "bg-[#ff6a1a] text-[#080b0a]" : "bg-white/6 text-[#d5dfd9] hover:bg-white/12"
            }`}
          >
            <Pentagon className="h-3.5 w-3.5" aria-hidden="true" />
            Polygon
          </button>
          {drawMode === "polygon" && vertices.length >= 3 && (
            <button
              type="button"
              onClick={finishPolygon}
              className="rounded-lg bg-[#3ea36b] px-2.5 py-1.5 text-[11px] font-semibold text-[#080b0a]"
            >
              Finish ({vertices.length} pts)
            </button>
          )}
          {vertices.length > 0 && (
            <button
              type="button"
              onClick={() => setVertices((v) => v.slice(0, -1))}
              className="inline-flex items-center gap-1 rounded-lg bg-white/6 px-2 py-1.5 text-[11px] text-[#d5dfd9] hover:bg-white/12"
              title="Undo last vertex"
            >
              <Undo2 className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          )}
          {studyAreaGeometry && onGeometryChange && (
            <button
              type="button"
              onClick={() => {
                setVertices([]);
                setDrawMode("none");
                onGeometryChange(null);
              }}
              className="inline-flex items-center gap-1 rounded-lg bg-[#e0483a]/20 px-2 py-1.5 text-[11px] text-[#ff9b91] hover:bg-[#e0483a]/30"
              title="Clear study area"
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          )}
        </div>
      )}

      {drawMode !== "none" && (
        <div className="pointer-events-none absolute bottom-10 left-1/2 z-10 -translate-x-1/2 rounded-full border border-[#ff6a1a]/50 bg-[#0a100d]/92 px-3 py-1 text-[11px] text-[#ffd2b5]">
          {drawMode === "rectangle"
            ? vertices.length === 0
              ? "Click first corner of study area rectangle"
              : "Click opposite corner to complete rectangle"
            : `Click map to add polygon vertices (${vertices.length} added; 3+ required, then Finish)`}
        </div>
      )}

      {overlays.length > 0 && (
        <div className="absolute left-3 top-3 z-10 rounded-xl border border-[#94ad9e]/26 bg-[#0a100d]/90 p-2.5 backdrop-blur-md">
          <div className="mb-1 flex items-center gap-1.5 text-[10px] font-semibold tracking-wider text-[#d5dfd9] uppercase">
            <Layers className="h-3 w-3 text-[#ff8e47]" aria-hidden="true" />
            <span>Map Layers</span>
          </div>
          {overlays.map((ov) => {
            const checked = layerVis[ov.id] ?? (ov.visible !== false);
            return (
              <label key={ov.id} className="flex cursor-pointer items-center gap-2 py-0.5 text-[11px] text-[#c7d4cc]">
                <input
                  type="checkbox"
                  checked={checked}
                  onChange={(e) => setLayerVis((prev) => ({ ...prev, [ov.id]: e.target.checked }))}
                  className="accent-[#ff6a1a]"
                />
                <span>{ov.label}</span>
              </label>
            );
          })}
        </div>
      )}

      {showCursorCoords && cursorCoords && (
        <div className="pointer-events-none absolute bottom-2 right-2 z-10 rounded-md border border-[#94ad9e]/28 bg-[#0a100d]/90 px-2 py-0.5 font-mono text-[10px] text-[#c7d4cc]">
          {cursorCoords[1].toFixed(5)}°N, {cursorCoords[0].toFixed(5)}°E
        </div>
      )}

      {basemapLoading && (
        <div className="pointer-events-none absolute right-14 top-3 z-10 rounded-lg border border-slate-500/35 bg-white/90 px-2.5 py-1 text-[10px] font-medium text-slate-700 shadow-sm">
          Loading {BASEMAP_PRIMARY.label}…
        </div>
      )}

      {tileWarning && !fallbackFailed && (
        <div className="pointer-events-none absolute right-14 top-3 z-10 rounded-lg border border-[#f5a623]/55 bg-[#0a100d]/92 px-2.5 py-1 text-[10px] text-[#ffd07a]">
          {BASEMAP_PRIMARY.label} unreachable — {BASEMAP_FALLBACK.label} fallback active
        </div>
      )}

      {fallbackFailed && (
        <div className="pointer-events-none absolute right-14 top-3 z-10 rounded-lg border border-rose-500/55 bg-rose-950/92 px-2.5 py-1 text-[10px] text-rose-100">
          External basemap tiles unreachable — raster overlays remain active on local grid
        </div>
      )}
    </div>
  );
}
