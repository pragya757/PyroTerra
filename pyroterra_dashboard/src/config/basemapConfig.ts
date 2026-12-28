import type { StyleSpecification } from "maplibre-gl";

/**
 * Centralized global basemap configuration for PyroTerra.
 *
 * Visual target: clean light geographical basemap (green forest/vegetation,
 * light settlements, visible roads/rivers, water bodies, readable place labels)
 * without API keys, watermarks, or policy-blocked volunteer tile servers.
 *
 * Usage policy note:
 * - Esri ArcGIS Online public basemap tiles (World_Topo_Map / World_Street_Map)
 *   are permitted for non-commercial/research local development with proper Esri
 *   attribution displayed on the map. For high-volume public production hosting,
 *   switch to a self-hosted PMTiles/OpenFreeMap stack or commercial tile plan.
 * - Removed legacy sources:
 *     * basemaps.cartocdn.com (returns HTTP 200 "API KEY REQUIRED" watermark)
 *     * tile.openstreetmap.org (blocks requests with x-blocked 403 tile)
 */

export const BASEMAP_PRIMARY = {
  id: "esriTopoPrimary",
  layerId: "esri-topo-primary",
  label: "Esri World Topo Map",
  tiles: [
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
  ],
  tileSize: 256,
  maxzoom: 19,
  attribution:
    "Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ, TomTom, Intermap, iPC, USGS, FAO, NPS, NRCAN, GeoBase, Kadaster NL, Ordnance Survey, Esri Japan, METI, Esri China (Hong Kong), and the GIS User Community",
} as const;

export const BASEMAP_FALLBACK = {
  id: "esriStreetFallback",
  layerId: "esri-street-fallback",
  label: "Esri World Street Map",
  tiles: [
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
  ],
  tileSize: 256,
  maxzoom: 19,
  attribution:
    "Tiles &copy; Esri &mdash; Source: Esri, DeLorme, NAVTEQ, USGS, Intermap, iPC, NRCAN, Esri Japan, METI, Esri China (Hong Kong), Esri (Thailand), TomTom",
} as const;

export function createGlobalBasemapStyle(): StyleSpecification {
  return {
    version: 8,
    sources: {
      [BASEMAP_PRIMARY.id]: {
        type: "raster",
        tiles: [...BASEMAP_PRIMARY.tiles],
        tileSize: BASEMAP_PRIMARY.tileSize,
        maxzoom: BASEMAP_PRIMARY.maxzoom,
        attribution: BASEMAP_PRIMARY.attribution,
      },
      [BASEMAP_FALLBACK.id]: {
        type: "raster",
        tiles: [...BASEMAP_FALLBACK.tiles],
        tileSize: BASEMAP_FALLBACK.tileSize,
        maxzoom: BASEMAP_FALLBACK.maxzoom,
        attribution: BASEMAP_FALLBACK.attribution,
      },
    },
    layers: [
      {
        id: "basemap-bg",
        type: "background",
        paint: { "background-color": "#e9efe9" },
      },
      {
        id: BASEMAP_FALLBACK.layerId,
        type: "raster",
        source: BASEMAP_FALLBACK.id,
        layout: { visibility: "none" },
        paint: { "raster-opacity": 1.0, "raster-fade-duration": 0 },
      },
      {
        id: BASEMAP_PRIMARY.layerId,
        type: "raster",
        source: BASEMAP_PRIMARY.id,
        paint: { "raster-opacity": 1.0, "raster-fade-duration": 0 },
      },
    ],
  };
}
