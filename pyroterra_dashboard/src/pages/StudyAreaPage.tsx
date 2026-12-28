import { useMemo, useRef, useState } from "react";
import { Info, Save, Search, Upload } from "lucide-react";
import { StudyAreaMap } from "../components/StudyAreaMap";
import type { PageId, ProjectDetail } from "../types/pyroterra";
import { api } from "../services/apiClient";

interface StudyAreaPageProps {
  project: ProjectDetail | null;
  onRefreshProject: () => Promise<void>;
  onNavigate: (page: PageId) => void;
}

export function StudyAreaPage({ project, onRefreshProject, onNavigate }: StudyAreaPageProps) {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [areaName, setAreaName] = useState(project?.study_area?.name ?? "Study Area");
  const [draftGeom, setDraftGeom] = useState<GeoJSON.Polygon | GeoJSON.MultiPolygon | null>(
    project?.study_area?.geometry ?? null
  );
  const [source, setSource] = useState<"drawn" | "uploaded_geojson">("drawn");
  const [searchQ, setSearchQ] = useState("");
  const [searchResults, setSearchResults] = useState<Array<{ display_name: string; lat: number; lon: number }>>([]);
  const [searchNote, setSearchNote] = useState<string | null>(null);
  const [flyTo, setFlyTo] = useState<{ center: [number, number]; zoom: number; nonce: number } | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const footprints = useMemo<GeoJSON.FeatureCollection | null>(() => {
    if (!project) return null;
    const feats: GeoJSON.Feature[] = [];
    for (const u of project.uploads) {
      const b = u.metadata.bounds_wgs84;
      if (!b) continue;
      feats.push({
        type: "Feature",
        properties: { name: u.original_filename, role: u.role },
        geometry: {
          type: "Polygon",
          coordinates: [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]], [b[0], b[1]]]],
        },
      });
    }
    return { type: "FeatureCollection", features: feats };
  }, [project]);

  if (!project) {
    return (
      <div className="pyro-card flex flex-col items-center gap-3 p-10 text-center">
        <p className="text-base font-semibold text-white">Select or create a project first</p>
        <button
          type="button"
          onClick={() => onNavigate("projects")}
          className="rounded-lg border border-[#ff6a1a]/55 bg-[#ff6a1a]/18 px-4 py-2 text-xs font-semibold text-[#ffe0cc]"
        >
          Go to Projects
        </button>
      </div>
    );
  }

  const doSearch = async () => {
    if (searchQ.trim().length < 2) return;
    setSearchNote(null);
    const res = await api.geocode(searchQ.trim());
    setSearchResults(res.results);
    if (!res.online) setSearchNote(res.note ?? "Offline: pan/zoom manually.");
    else if (res.results.length === 0) setSearchNote("No matching locations found.");
  };

  const handleSave = async () => {
    setError(null);
    setMsg(null);
    try {
      if (!draftGeom) {
        await api.deleteStudyArea(project.id);
        setMsg("Study area cleared.");
      } else {
        const saved = await api.saveStudyArea(project.id, {
          name: areaName.trim() || "Study Area",
          geometry: draftGeom as unknown as Record<string, unknown>,
          source,
        });
        setMsg(`Saved "${saved.name}" (${saved.area_ha.toLocaleString()} ha / ${saved.area_km2} km²).`);
      }
      await onRefreshProject();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save study area.");
    }
  };

  const handleGeoJsonFile = async (file: File) => {
    setError(null);
    try {
      const parsed = JSON.parse(await file.text());
      const geom =
        parsed.type === "FeatureCollection"
          ? parsed.features?.[0]?.geometry
          : parsed.type === "Feature"
            ? parsed.geometry
            : parsed;
      if (!geom || !["Polygon", "MultiPolygon"].includes(geom.type)) {
        throw new Error("GeoJSON must contain a Polygon or MultiPolygon geometry.");
      }
      setDraftGeom(geom);
      setSource("uploaded_geojson");
      setAreaName(file.name.replace(/\.(geo)?json$/i, ""));
      setMsg("Boundary loaded from GeoJSON — click Save Study Area to persist.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Invalid GeoJSON file.");
    }
  };

  const sa = project.study_area;

  return (
    <div className="pyro-fade-in space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Study-Area Selection</h1>
          <p className="mt-1 text-sm text-[#a6b4ac]">
            Draw a rectangle or polygon, search a location, or upload a GeoJSON boundary for <strong className="text-white">{project.name}</strong>.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onNavigate("upload")}
          className="rounded-lg border border-[#ff6a1a]/55 bg-[#ff6a1a]/18 px-3.5 py-2 text-xs font-semibold text-[#ffe0cc]"
        >
          Next: Upload Imagery
        </button>
      </div>

      {/* Honest disclaimer */}
      <div className="flex items-start gap-2 rounded-xl border border-[#36b5c9]/35 bg-[#36b5c9]/10 px-4 py-2.5 text-xs text-[#bceef7]">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#7ce1f0]" aria-hidden="true" />
        <span>
          Selecting a geographical area does <strong>not</strong> automatically download satellite imagery. Upload GeoTIFF scenes for this area (or upload first and draw the area afterward).
        </span>
      </div>

      {error && <div className="rounded-xl border border-[#e0483a]/45 bg-[#e0483a]/12 px-4 py-2.5 text-xs text-[#ffb0a8]">{error}</div>}
      {msg && <div className="rounded-xl border border-[#3ea36b]/45 bg-[#3ea36b]/12 px-4 py-2.5 text-xs text-[#9cecc0]">{msg}</div>}

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="space-y-3 xl:col-span-9">
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative flex flex-1 items-center">
              <Search className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-[#84958c]" aria-hidden="true" />
              <input
                value={searchQ}
                onChange={(e) => setSearchQ(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void doSearch();
                }}
                placeholder="Search location (optional no-key Nominatim lookup)..."
                className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] pl-8 pr-3 text-xs text-white placeholder-[#708078]"
              />
            </div>
            <button
              type="button"
              onClick={() => void doSearch()}
              className="h-9 rounded-lg border border-[#94ad9e]/28 bg-[#101714] px-3 text-xs text-[#d5dfd9] hover:border-[#ff6a1a]/50"
            >
              Locate
            </button>
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-[#94ad9e]/28 bg-[#101714] px-3 text-xs text-[#d5dfd9] hover:border-[#36b5c9]/50"
            >
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              Upload GeoJSON
            </button>
            <input
              ref={fileRef}
              type="file"
              accept=".geojson,.json"
              className="hidden"
              onChange={(e) => {
                if (e.target.files?.[0]) void handleGeoJsonFile(e.target.files[0]);
                e.target.value = "";
              }}
            />
          </div>

          {searchNote && <p className="text-[11px] text-[#ffd07a]">{searchNote}</p>}
          {searchResults.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {searchResults.map((r) => (
                <button
                  key={`${r.lat}_${r.lon}`}
                  type="button"
                  onClick={() => {
                    setFlyTo({ center: [r.lon, r.lat], zoom: 9.5, nonce: Date.now() });
                    setSearchResults([]);
                  }}
                  className="rounded-full border border-[#94ad9e]/28 bg-white/5 px-2.5 py-1 text-[11px] text-[#d5dfd9] hover:border-[#ff6a1a]"
                >
                  {r.display_name.slice(0, 48)}
                </button>
              ))}
            </div>
          )}

          <StudyAreaMap
            heightClass="h-[540px]"
            drawable
            flyToTarget={flyTo}
            studyAreaGeometry={draftGeom}
            rasterFootprints={footprints}
            onGeometryChange={(g) => {
              setDraftGeom(g);
              setSource("drawn");
            }}
          />
        </div>

        <aside className="space-y-3 xl:col-span-3">
          <div className="pyro-card space-y-3 p-4">
            <h2 className="text-sm font-semibold text-white">Study Area Details</h2>
            <div>
              <label className="mb-1 block text-[11px] text-[#99a9a0]">Area Name</label>
              <input
                value={areaName}
                onChange={(e) => setAreaName(e.target.value)}
                className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 text-xs text-white"
              />
            </div>
            <button
              type="button"
              onClick={() => void handleSave()}
              className="inline-flex h-9 w-full items-center justify-center gap-1.5 rounded-lg border border-[#ff6a1a]/60 bg-[#ff6a1a]/22 text-xs font-semibold text-[#ffe0cc] hover:bg-[#ff6a1a]/32"
            >
              <Save className="h-3.5 w-3.5" aria-hidden="true" />
              Save Study Area
            </button>

            {sa ? (
              <dl className="space-y-1.5 border-t border-[#94ad9e]/14 pt-3 text-xs">
                <div className="flex justify-between">
                  <dt className="text-[#84958c]">Approx. Area</dt>
                  <dd className="font-mono text-[#ffd07a]">{sa.area_ha.toLocaleString()} ha</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-[#84958c]">Area (km²)</dt>
                  <dd className="font-mono text-white">{sa.area_km2.toLocaleString()} km²</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-[#84958c]">CRS</dt>
                  <dd className="font-mono text-white">{sa.crs}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-[#84958c]">Source</dt>
                  <dd className="font-mono text-[#a6b4ac]">{sa.source}</dd>
                </div>
                <div className="pt-1 text-[10px] font-mono text-[#8fa197]">
                  BBox: [{sa.bbox.join(", ")}]
                </div>
              </dl>
            ) : (
              <p className="text-xs text-[#84958c]">No study area saved yet. Use Rectangle, Polygon, or Upload GeoJSON.</p>
            )}
          </div>

          <div className="pyro-card space-y-2 p-4">
            <h3 className="text-xs font-semibold text-white uppercase tracking-wider">Uploaded Imagery Coverage</h3>
            {project.uploads.filter((u) => u.is_georeferenced).length === 0 ? (
              <p className="text-[11px] text-[#84958c]">No georeferenced GeoTIFFs uploaded yet.</p>
            ) : (
              project.uploads
                .filter((u) => u.is_georeferenced)
                .map((u) => (
                  <div key={u.id} className="flex items-center justify-between gap-2 rounded bg-black/25 px-2.5 py-1.5 text-[11px]">
                    <span className="truncate text-[#d5dfd9]">{u.original_filename}</span>
                    <span className="font-mono text-[#7ce1f0]">
                      {u.coverage ? `${u.coverage.coverage_pct_of_study_area}%` : "Uploaded"}
                    </span>
                  </div>
                ))
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
