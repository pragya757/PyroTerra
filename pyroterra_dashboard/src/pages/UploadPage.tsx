import { useRef, useState, type DragEvent } from "react";
import { AlertTriangle, CheckCircle2, Image as ImageIcon, Trash2, UploadCloud } from "lucide-react";
import type { ImageRole, PageId, ProjectDetail } from "../types/pyroterra";
import { api } from "../services/apiClient";

const ROLE_OPTIONS: Array<{ value: ImageRole; label: string }> = [
  { value: "pre_fire", label: "Pre-Fire Satellite Image" },
  { value: "post_fire", label: "Post-Fire Satellite Image" },
  { value: "single_scene", label: "Single Scene" },
  { value: "reference_mask", label: "Reference Burned-Area Mask" },
  { value: "terrain_5band", label: "Terrain 5-Band GeoTIFF (WST-MTUNet)" },
  { value: "watershed_hybas_l12", label: "HydroBASINS L12 IDs (WST-MTUNet)" },
  { value: "watershed_valid_mask", label: "Watershed Valid Mask (optional)" },
  { value: "visualization_only", label: "Visualization Only (JPG/PNG)" },
];

interface UploadPageProps {
  project: ProjectDetail | null;
  onRefreshProject: () => Promise<void>;
  onNavigate: (page: PageId) => void;
}

export function UploadPage({ project, onRefreshProject, onNavigate }: UploadPageProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [defaultRole, setDefaultRole] = useState<ImageRole>("pre_fire");
  const [progress, setProgress] = useState<Record<string, number>>({});
  const [error, setError] = useState<string | null>(null);

  if (!project) {
    return (
      <div className="pyro-card flex flex-col items-center gap-3 p-10 text-center">
        <p className="text-base font-semibold text-white">Select or create a project first</p>
        <p className="max-w-md text-xs text-[#8fa197]">
          Uploads are attached to a persistent project so metadata, study-area coverage, preprocessing, and model outputs remain linked.
        </p>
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

  const uploadFiles = async (files: FileList | File[]) => {
    setError(null);
    for (const file of Array.from(files)) {
      const key = `${file.name}_${Date.now()}`;
      setProgress((p) => ({ ...p, [key]: 5 }));
      try {
        await api.uploadFileWithProgress(project.id, file, defaultRole, (pct) => {
          setProgress((p) => ({ ...p, [key]: pct }));
        });
        setProgress((p) => {
          const next = { ...p };
          delete next[key];
          return next;
        });
      } catch (err) {
        setProgress((p) => {
          const next = { ...p };
          delete next[key];
          return next;
        });
        setError(err instanceof Error ? err.message : `Upload failed for ${file.name}`);
      }
    }
    await onRefreshProject();
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    if (e.dataTransfer.files?.length) void uploadFiles(e.dataTransfer.files);
  };

  const badgeFor = (cls: string) => {
    if (cls === "georeferenced_analysis_ready") {
      return (
        <span className="inline-flex items-center gap-1 rounded-full border border-[#3ea36b]/40 bg-[#3ea36b]/14 px-2 py-0.5 text-[10px] font-semibold text-[#7ee0a8] uppercase">
          <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
          Analysis-Ready
        </span>
      );
    }
    if (cls === "visualization_only") {
      return (
        <span className="inline-flex items-center gap-1 rounded-full border border-[#36b5c9]/40 bg-[#36b5c9]/14 px-2 py-0.5 text-[10px] font-semibold text-[#7ce1f0] uppercase">
          <ImageIcon className="h-3 w-3" aria-hidden="true" />
          Visualization Only
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-[#f5a623]/40 bg-[#f5a623]/14 px-2 py-0.5 text-[10px] font-semibold text-[#ffd07a] uppercase">
        <AlertTriangle className="h-3 w-3" aria-hidden="true" />
        Requires Preprocessing
      </span>
    );
  };

  return (
    <div className="pyro-fade-in space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Satellite Image Upload</h1>
          <p className="mt-1 text-sm text-[#a6b4ac]">
            Active project: <strong className="text-white">{project.name}</strong> · GeoTIFF (.tif/.tiff) preferred for geospatial analysis; JPG/PNG accepted for visualization only.
          </p>
        </div>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => onNavigate("study-area")}
            className="rounded-lg border border-[#94ad9e]/28 bg-[#101714] px-3 py-2 text-xs text-[#d5dfd9] hover:border-[#f5a623]/50"
          >
            Select Study Area
          </button>
          <button
            type="button"
            onClick={() => onNavigate("processing")}
            className="rounded-lg border border-[#ff6a1a]/55 bg-[#ff6a1a]/18 px-3 py-2 text-xs font-semibold text-[#ffe0cc]"
          >
            Next: Processing &amp; Models
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-[#e0483a]/45 bg-[#e0483a]/12 px-4 py-3 text-xs text-[#ffb0a8]">
          {error}
        </div>
      )}

      {/* Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={onDrop}
        className={`pyro-card flex flex-col items-center gap-3 border-2 border-dashed p-8 text-center transition-colors ${
          dragActive ? "border-[#ff6a1a] bg-[#ff6a1a]/10" : "border-[#94ad9e]/30"
        }`}
      >
        <span className="flex h-12 w-12 items-center justify-center rounded-xl border border-[#ff6a1a]/40 bg-[#ff6a1a]/14 text-[#ff8e47]">
          <UploadCloud className="h-6 w-6" aria-hidden="true" />
        </span>
        <div>
          <p className="text-sm font-semibold text-white">
            Drag &amp; drop satellite imagery here, or browse files
          </p>
          <p className="mt-0.5 text-xs text-[#8fa197]">
            Multiple files supported · Max 250 MB per file · Formats: .npz (dataset-aware), .tif, .tiff, .jpg, .jpeg, .png
          </p>
        </div>
        <div className="flex flex-wrap items-center justify-center gap-2">
          <label className="text-[11px] text-[#a6b4ac]">Default role:</label>
          <select
            value={defaultRole}
            onChange={(e) => setDefaultRole(e.target.value as ImageRole)}
            className="h-9 rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 text-xs text-white"
          >
            {ROLE_OPTIONS.map((o) => (
              <option key={o.value} value={o.value} className="bg-[#0e1512]">
                {o.label}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="h-9 rounded-lg border border-[#ff6a1a]/60 bg-[#ff6a1a]/20 px-4 text-xs font-semibold text-[#ffe0cc] hover:bg-[#ff6a1a]/30"
          >
            Browse Files
          </button>
          <input
            ref={inputRef}
            type="file"
            multiple
            accept=".npz,.tif,.tiff,.jpg,.jpeg,.png"
            className="hidden"
            onChange={(e) => {
              if (e.target.files?.length) void uploadFiles(e.target.files);
              e.target.value = "";
            }}
          />
        </div>
      </div>

      {/* Active upload progress bars */}
      {Object.keys(progress).length > 0 && (
        <div className="pyro-card space-y-2 p-4">
          {Object.entries(progress).map(([k, pct]) => (
            <div key={k} className="space-y-1">
              <div className="flex justify-between text-xs text-[#d5dfd9]">
                <span className="truncate">{k.replace(/_\d+$/, "")}</span>
                <span className="font-mono text-[#ff9f61]">{pct}%</span>
              </div>
              <div className="h-1.5 overflow-hidden rounded-full bg-white/10">
                <div className="h-full bg-[#ff6a1a] transition-all" style={{ width: `${pct}%` }} />
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Uploaded files metadata cards */}
      {project.uploads.length === 0 ? (
        <div className="pyro-card p-8 text-center text-xs text-[#8fa197]">
          No files uploaded yet for this project.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {project.uploads.map((u) => (
            <div key={u.id} className="pyro-card flex flex-col gap-3 p-4">
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="truncate text-sm font-semibold text-white">{u.original_filename}</div>
                  <div className="mt-0.5 flex flex-wrap items-center gap-2 text-[11px] text-[#8fa197]">
                    <span>{(u.file_size_bytes / 1024).toFixed(1)} KB</span>
                    <span className="font-mono uppercase">{u.file_ext}</span>
                    {badgeFor(u.classification)}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={async () => {
                    await api.deleteUpload(u.id);
                    await onRefreshProject();
                  }}
                  className="rounded-md p-1.5 text-[#ff9b91] hover:bg-[#e0483a]/15"
                  title="Remove upload"
                >
                  <Trash2 className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>

              <div className="flex flex-col gap-3 sm:flex-row">
                {u.preview_url && (
                  <img
                    src={api.assetUrl(u.preview_url)}
                    alt={`Preview of ${u.original_filename}`}
                    className="h-28 w-28 shrink-0 rounded-lg border border-white/15 bg-black/40 object-contain"
                  />
                )}
                <dl className="grid flex-1 grid-cols-2 gap-x-3 gap-y-1 text-[11px]">
                  <dt className="text-[#84958c]">Dimensions</dt>
                  <dd className="font-mono text-[#e4ece7]">{u.metadata.width} × {u.metadata.height}</dd>
                  <dt className="text-[#84958c]">Bands</dt>
                  <dd className="font-mono text-[#e4ece7]">{u.metadata.band_count} ({u.metadata.dtype})</dd>
                  <dt className="text-[#84958c]">CRS</dt>
                  <dd className="font-mono text-[#e4ece7]">{u.metadata.crs ?? "None (non-georef)"}</dd>
                  <dt className="text-[#84958c]">Resolution</dt>
                  <dd className="font-mono text-[#e4ece7]">
                    {u.metadata.resolution ? `${u.metadata.resolution[0]} × ${u.metadata.resolution[1]}` : "—"}
                  </dd>
                  <dt className="text-[#84958c]">NoData</dt>
                  <dd className="font-mono text-[#e4ece7]">{u.metadata.nodata ?? "—"}</dd>
                  {u.coverage && (
                    <>
                      <dt className="text-[#84958c]">Study-area overlap</dt>
                      <dd className={`font-mono ${u.coverage.intersects ? "text-[#7ee0a8]" : "text-[#ff9b91]"}`}>
                        {u.coverage.coverage_pct_of_study_area}%
                      </dd>
                    </>
                  )}
                </dl>
              </div>

              {u.metadata.detected_format && (
                <div className="space-y-1.5 rounded-lg border border-[#36b5c9]/30 bg-[#36b5c9]/8 px-2.5 py-2 text-[10px]">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono font-semibold text-[#7ce1f0]">NPZ Format: {u.metadata.detected_format}</span>
                    <span className="text-[#b6c4bc]">{u.metadata.temporal_structure ?? ""}</span>
                  </div>
                  {u.metadata.arrays && (
                    <div className="flex flex-wrap gap-1 font-mono text-[#c7d4cc]">
                      {Object.entries(u.metadata.arrays).map(([k, info]) => (
                        <span key={k} className="rounded bg-black/35 px-1.5 py-0.5">
                          {k}: ({info.shape.join("×")}) {info.dtype}
                        </span>
                      ))}
                    </div>
                  )}
                  {u.metadata.metadata_source && (
                    <div className="text-[#9fb0a6]">Metadata source: {u.metadata.metadata_source}</div>
                  )}
                </div>
              )}

              {u.metadata.band_names?.some(Boolean) && (
                <div className="truncate rounded bg-black/30 px-2 py-1 font-mono text-[10px] text-[#9fb0a6]">
                  Bands: {u.metadata.band_names.map((b, i) => b ?? `B${i + 1}`).join(", ")}
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#94ad9e]/14 pt-2">
                <label className="flex items-center gap-2 text-[11px] text-[#99a9a0]">
                  <span>Role:</span>
                  <select
                    value={u.role}
                    onChange={async (e) => {
                      await api.updateUploadRole(u.id, e.target.value as ImageRole);
                      await onRefreshProject();
                    }}
                    className="rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 py-1 text-[11px] text-white"
                  >
                    {ROLE_OPTIONS.map((o) => (
                      <option key={o.value} value={o.value} className="bg-[#0e1512]">
                        {o.label}
                      </option>
                    ))}
                  </select>
                </label>
                {u.metadata.bounds_wgs84 && (
                  <span className="font-mono text-[10px] text-[#83948b]">
                    bbox: {u.metadata.bounds_wgs84.map((v) => v.toFixed(3)).join(", ")}
                  </span>
                )}
              </div>

              {u.validation.warnings?.length > 0 && (
                <ul className="space-y-1 rounded-lg border border-[#f5a623]/30 bg-[#f5a623]/8 px-2.5 py-2 text-[11px] text-[#ffd894]">
                  {u.validation.warnings.map((w) => (
                    <li key={w}>• {w}</li>
                  ))}
                </ul>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
