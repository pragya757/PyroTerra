import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Cpu, Loader2, Play, Scissors } from "lucide-react";
import type { CompatibilityResponse, JobRecord, ModelSpec, PageId, ProjectDetail } from "../types/pyroterra";
import { api } from "../services/apiClient";

interface ProcessingPageProps {
  project: ProjectDetail | null;
  models: ModelSpec[];
  onRefreshProject: () => Promise<void>;
  onSelectResult: (resultId: string) => void;
  onNavigate: (page: PageId) => void;
}

export function ProcessingPage({
  project,
  models,
  onRefreshProject,
  onSelectResult,
  onNavigate,
}: ProcessingPageProps) {
  const [prepUploadId, setPrepUploadId] = useState("");
  const [prepClip, setPrepClip] = useState(true);
  const [prepTargetCrs, setPrepTargetCrs] = useState("");
  const [prepAlignTo, setPrepAlignTo] = useState("");

  const [modelId, setModelId] = useState<"mtu_net" | "siamese_unet" | "wst_mtunet">("siamese_unet");
  const [seed, setSeed] = useState<42 | 123 | 2024>(42);
  const [preId, setPreId] = useState("");
  const [postId, setPostId] = useState("");
  const [terId, setTerId] = useState("");
  const [hybId, setHybId] = useState("");
  const [wvmId, setWvmId] = useState("");
  const [refId, setRefId] = useState("");
  const [reflMode, setReflMode] = useState<
    "auto_from_metadata" | "float_reflectance" | "s2_uint16_no_offset" | "s2_uint16_pb0400_0500_offset" | "floga_legacy_float_minus_0100"
  >("auto_from_metadata");
  const [allowFallback, setAllowFallback] = useState(false);

  const [compat, setCompat] = useState<CompatibilityResponse | null>(null);
  const [activeJob, setActiveJob] = useState<JobRecord | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Auto-select uploads by role when project changes
  useEffect(() => {
    if (!project) return;
    const find = (r: string) => project.uploads.find((u) => u.role === r && u.is_georeferenced)?.id ?? "";
    setPreId((v) => v || find("pre_fire"));
    setPostId((v) => v || find("post_fire"));
    setTerId((v) => v || find("terrain_5band"));
    setHybId((v) => v || find("watershed_hybas_l12"));
    setWvmId((v) => v || find("watershed_valid_mask"));
    setRefId((v) => v || find("reference_mask"));
    setPrepUploadId((v) => v || (project.uploads.find((u) => u.is_georeferenced)?.id ?? ""));
  }, [project]);

  // Poll active background job
  useEffect(() => {
    if (!activeJob || (activeJob.status !== "queued" && activeJob.status !== "running")) return;
    const timer = window.setInterval(async () => {
      try {
        const j = await api.getJob(activeJob.id);
        setActiveJob(j);
        if (j.status === "completed" || j.status === "failed") {
          await onRefreshProject();
          if (j.status === "completed" && j.job_type === "inference" && typeof j.output?.result_id === "string") {
            onSelectResult(j.output.result_id);
          }
        }
      } catch {
        // retry on next tick
      }
    }, 1200);
    return () => window.clearInterval(timer);
  }, [activeJob, onRefreshProject, onSelectResult]);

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

  const georefs = project.uploads.filter((u) => u.is_georeferenced || u.metadata.format_type === "npz");
  const spec = models.find((m) => m.id === modelId);

  const runPreprocess = async () => {
    if (!prepUploadId) return;
    setError(null);
    try {
      const job = await api.preprocess(project.id, {
        upload_id: prepUploadId,
        clip_to_study_area: prepClip,
        target_crs: prepTargetCrs.trim() || null,
        align_to_upload_id: prepAlignTo || null,
      });
      setActiveJob(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start preprocessing.");
    }
  };

  const doCompatCheck = async () => {
    setError(null);
    try {
      const res = await api.checkCompatibility(
        project.id,
        {
          model_id: modelId,
          seed,
          pre_fire_upload_id: preId || null,
          post_fire_upload_id: postId || null,
          terrain_upload_id: terId || null,
          hybas_upload_id: hybId || null,
          watershed_valid_upload_id: wvmId || null,
          reference_mask_upload_id: refId || null,
          reflectance_mode: reflMode,
        },
        allowFallback
      );
      setCompat(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Compatibility check failed.");
    }
  };

  const startInference = async () => {
    setError(null);
    try {
      const job = await api.runInference(project.id, {
        model_id: modelId,
        seed,
        pre_fire_upload_id: preId || null,
        post_fire_upload_id: postId || null,
        terrain_upload_id: terId || null,
        hybas_upload_id: hybId || null,
        watershed_valid_upload_id: wvmId || null,
        reference_mask_upload_id: refId || null,
        reflectance_mode: reflMode,
        allow_band_order_fallback: allowFallback,
        clip_to_study_area: false,
      });
      setActiveJob(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to launch inference.");
    }
  };

  const steps = ["Upload", "Validate", "Select Area", "Preprocess", "Preview", "Analyse"];

  return (
    <div className="pyro-fade-in space-y-5">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-white">Preprocessing &amp; Frozen Model Inference</h1>
        <p className="mt-1 text-sm text-[#a6b4ac]">
          Strict read-only frozen checkpoints · Zero retraining · Zero fabricated predictions.
        </p>
      </div>

      {/* Workflow stepper */}
      <div className="pyro-card flex flex-wrap items-center gap-2 px-4 py-3 text-[11px]">
        {steps.map((s, i) => (
          <span key={s} className="inline-flex items-center gap-2">
            <span className="rounded-full border border-[#ff6a1a]/35 bg-[#ff6a1a]/12 px-2.5 py-0.5 font-medium text-[#ffd2b5]">
              {i + 1}. {s}
            </span>
            {i < steps.length - 1 && <span className="text-[#7e8d85]">→</span>}
          </span>
        ))}
      </div>

      {error && <div className="rounded-xl border border-[#e0483a]/45 bg-[#e0483a]/12 px-4 py-3 text-xs text-[#ffb0a8]">{error}</div>}

      {/* Active Job Status Banner */}
      {activeJob && (
        <div className={`pyro-card space-y-2 p-4 ${activeJob.status === "failed" ? "border-[#e0483a]/50" : "border-[#ff6a1a]/40"}`}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-white">
              {(activeJob.status === "queued" || activeJob.status === "running") && <Loader2 className="h-4 w-4 animate-spin text-[#ff8e47]" />}
              {activeJob.status === "completed" && <CheckCircle2 className="h-4 w-4 text-[#7ee0a8]" />}
              {activeJob.status === "failed" && <AlertTriangle className="h-4 w-4 text-[#ff9b91]" />}
              <span className="capitalize">{activeJob.job_type} Job: {activeJob.status}</span>
            </div>
            <span className="font-mono text-[11px] text-[#99a9a0]">
              {activeJob.id} · {activeJob.progress}%
              {activeJob.duration_sec !== null ? ` · ${activeJob.duration_sec}s` : ""}
            </span>
          </div>
          <p className="text-xs text-[#c7d4cc]">{activeJob.message}</p>
          <div className="h-1.5 overflow-hidden rounded-full bg-white/10">
            <div
              className={`h-full transition-all ${activeJob.status === "failed" ? "bg-[#e0483a]" : activeJob.status === "completed" ? "bg-[#3ea36b]" : "bg-[#ff6a1a]"}`}
              style={{ width: `${activeJob.progress}%` }}
            />
          </div>
          {activeJob.error_detail && (
            <pre className="max-h-40 overflow-auto rounded bg-black/40 p-2 font-mono text-[10px] text-[#ffb0a8]">
              {activeJob.error_detail}
            </pre>
          )}
          {activeJob.status === "completed" && activeJob.job_type === "inference" && (
            <button
              type="button"
              onClick={() => onNavigate("results")}
              className="rounded-lg border border-[#3ea36b]/55 bg-[#3ea36b]/18 px-3 py-1.5 text-xs font-semibold text-[#9cecc0]"
            >
              Open Result Analysis Map →
            </button>
          )}
        </div>
      )}

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* Preprocess Panel */}
        <section className="pyro-card space-y-3 p-4 xl:col-span-5">
          <div className="flex items-center gap-2">
            <Scissors className="h-4 w-4 text-[#36b5c9]" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-white">1. Non-Destructive Preprocessing</h2>
          </div>
          <p className="text-xs text-[#8fa197]">
            Clips, reprojects, or aligns a georeferenced GeoTIFF to a new processed copy. Source files are never overwritten.
          </p>
          <div>
            <label className="mb-1 block text-[11px] text-[#a6b4ac]">Source Georeferenced Raster</label>
            <select value={prepUploadId} onChange={(e) => setPrepUploadId(e.target.value)} className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 text-xs text-white">
              <option value="">Select upload...</option>
              {georefs.map((u) => (
                <option key={u.id} value={u.id} className="bg-[#0e1512]">
                  {u.original_filename} ({u.metadata.crs}, {u.metadata.width}×{u.metadata.height})
                </option>
              ))}
            </select>
          </div>
          <label className="flex items-center gap-2 text-xs text-[#c7d4cc]">
            <input type="checkbox" checked={prepClip} onChange={(e) => setPrepClip(e.target.checked)} className="accent-[#36b5c9]" />
            <span>Clip to saved study area {project.study_area ? `(${project.study_area.name})` : "(none saved)"}</span>
          </label>
          <div>
            <label className="mb-1 block text-[11px] text-[#a6b4ac]">Target CRS (optional, e.g. EPSG:32610)</label>
            <input value={prepTargetCrs} onChange={(e) => setPrepTargetCrs(e.target.value)} placeholder="Keep native CRS" className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 text-xs text-white placeholder-[#708078]" />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-[#a6b4ac]">Align grid to reference upload (optional)</label>
            <select value={prepAlignTo} onChange={(e) => setPrepAlignTo(e.target.value)} className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 text-xs text-white">
              <option value="">None</option>
              {georefs.map((u) => (
                <option key={u.id} value={u.id} className="bg-[#0e1512]">{u.original_filename}</option>
              ))}
            </select>
          </div>
          <button
            type="button"
            disabled={!prepUploadId}
            onClick={() => void runPreprocess()}
            className="inline-flex h-9 w-full items-center justify-center gap-1.5 rounded-lg border border-[#36b5c9]/55 bg-[#36b5c9]/16 text-xs font-semibold text-[#bceef7] hover:bg-[#36b5c9]/25 disabled:opacity-40"
          >
            <Scissors className="h-3.5 w-3.5" aria-hidden="true" />
            Create Preprocessed Copy
          </button>
        </section>

        {/* Frozen Model Inference Panel */}
        <section className="pyro-card pyro-card-accent space-y-3 p-4 xl:col-span-7">
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-[#ff8e47]" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-white">2. Frozen Model Compatibility &amp; Inference</h2>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div className="sm:col-span-2">
              <label className="mb-1 block text-[11px] text-[#a6b4ac]">Research Architecture (Frozen)</label>
              <select value={modelId} onChange={(e) => { setModelId(e.target.value as typeof modelId); setCompat(null); }} className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 text-xs text-white">
                {models.map((m) => (
                  <option key={m.id} value={m.id} className="bg-[#0e1512]">{m.name}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-[#a6b4ac]">Checkpoint Seed</label>
              <select value={seed} onChange={(e) => { setSeed(Number(e.target.value) as typeof seed); setCompat(null); }} className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 text-xs text-white">
                {[42, 123, 2024].map((s) => <option key={s} value={s} className="bg-[#0e1512]">Seed {s}</option>)}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-[11px] text-[#a6b4ac]">Pre-Fire 9-Band GeoTIFF *</label>
              <select value={preId} onChange={(e) => setPreId(e.target.value)} className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 text-xs text-white">
                <option value="">Select...</option>
                {georefs.map((u) => <option key={u.id} value={u.id} className="bg-[#0e1512]">{u.original_filename}</option>)}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-[#a6b4ac]">Post-Fire 9-Band GeoTIFF *</label>
              <select value={postId} onChange={(e) => setPostId(e.target.value)} className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 text-xs text-white">
                <option value="">Select...</option>
                {georefs.map((u) => <option key={u.id} value={u.id} className="bg-[#0e1512]">{u.original_filename}</option>)}
              </select>
            </div>

            {spec?.requires_terrain && (
              <div>
                <label className="mb-1 block text-[11px] text-[#a6b4ac]">Terrain 5-Band GeoTIFF *</label>
                <select value={terId} onChange={(e) => setTerId(e.target.value)} className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 text-xs text-white">
                  <option value="">Select...</option>
                  {georefs.map((u) => <option key={u.id} value={u.id} className="bg-[#0e1512]">{u.original_filename}</option>)}
                </select>
              </div>
            )}
            {spec?.requires_watershed && (
              <div>
                <label className="mb-1 block text-[11px] text-[#a6b4ac]">HydroBASINS L12 IDs GeoTIFF *</label>
                <select value={hybId} onChange={(e) => setHybId(e.target.value)} className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 text-xs text-white">
                  <option value="">Select...</option>
                  {georefs.map((u) => <option key={u.id} value={u.id} className="bg-[#0e1512]">{u.original_filename}</option>)}
                </select>
              </div>
            )}

            <div>
              <label className="mb-1 block text-[11px] text-[#a6b4ac]">Reference Burn Mask (optional)</label>
              <select value={refId} onChange={(e) => setRefId(e.target.value)} className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 text-xs text-white">
                <option value="">None (no validation metrics)</option>
                {georefs.map((u) => <option key={u.id} value={u.id} className="bg-[#0e1512]">{u.original_filename}</option>)}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-[#a6b4ac]">Input Radiometric Encoding</label>
              <select value={reflMode} onChange={(e) => setReflMode(e.target.value as typeof reflMode)} className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2.5 text-xs text-white">
                <option value="auto_from_metadata" className="bg-[#0e1512]">Auto from verified dataset metadata (recommended)</option>
                <option value="float_reflectance" className="bg-[#0e1512]">Float surface reflectance (already harmonized)</option>
                <option value="floga_legacy_float_minus_0100" className="bg-[#0e1512]">Legacy Phase 5B FLOGA float (subtract 0.1000 ρ)</option>
                <option value="s2_uint16_pb0400_0500_offset" className="bg-[#0e1512]">S2 uint16 DN (PB 04.00/05.00: (DN−1000)/10⁴)</option>
                <option value="s2_uint16_no_offset" className="bg-[#0e1512]">S2 uint16 DN (pre-PB 04.00: DN/10⁴)</option>
              </select>
            </div>
          </div>

          <label className="flex items-center gap-2 text-[11px] text-[#a6b4ac]">
            <input type="checkbox" checked={allowFallback} onChange={(e) => setAllowFallback(e.target.checked)} className="accent-[#f5a623]" />
            <span>Confirm positional 9-band order (B02..B12) if GeoTIFF lacks header descriptions</span>
          </label>

          <div className="flex flex-wrap gap-2">
            <button type="button" onClick={() => void doCompatCheck()} className="h-9 rounded-lg border border-[#94ad9e]/32 bg-[#101714] px-4 text-xs font-medium text-[#e4ece7] hover:border-[#f5a623]/60">
              Check Compatibility
            </button>
            <button
              type="button"
              onClick={() => void startInference()}
              className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-[#ff6a1a]/65 bg-[#ff6a1a]/22 px-4 text-xs font-semibold text-[#ffe0cc] hover:bg-[#ff6a1a]/32"
            >
              <Play className="h-3.5 w-3.5" aria-hidden="true" />
              Run Frozen Inference
            </button>
          </div>

          {compat && (
            <div className={`rounded-xl border p-3 text-xs ${compat.compatible ? "border-[#3ea36b]/45 bg-[#3ea36b]/10 text-[#9cecc0]" : "border-[#e0483a]/45 bg-[#e0483a]/10 text-[#ffb0a8]"}`}>
              <div className="font-semibold">
                {compat.compatible ? `COMPATIBLE — Locked τ* = ${compat.locked_threshold}` : "INCOMPATIBLE — Resolve the exact issues below:"}
              </div>
              {compat.issues.length > 0 && (
                <ul className="mt-1.5 space-y-0.5 text-[11px]">
                  {compat.issues.map((x) => <li key={x}>• {x}</li>)}
                </ul>
              )}
              {compat.warnings.length > 0 && (
                <ul className="mt-1.5 space-y-0.5 text-[11px] text-[#ffd07a]">
                  {compat.warnings.map((x) => <li key={x}>⚠ {x}</li>)}
                </ul>
              )}
            </div>
          )}
        </section>
      </div>

      {/* Job History */}
      <section className="pyro-card p-4">
        <h2 className="mb-3 text-sm font-semibold text-white">Processing Job History</h2>
        {project.jobs.length === 0 ? (
          <p className="text-xs text-[#8fa197]">No processing or inference jobs run yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#94ad9e]/18 text-[11px] text-[#8fa197]">
                <tr>
                  <th className="py-2 pr-3">Job ID</th>
                  <th className="py-2 pr-3">Type</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2 pr-3">Message</th>
                  <th className="py-2 pr-3">Duration</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#94ad9e]/10 text-[#d5dfd9]">
                {project.jobs.map((j) => (
                  <tr key={j.id}>
                    <td className="py-2 pr-3 font-mono text-[11px]">{j.id}</td>
                    <td className="py-2 pr-3 capitalize">{j.job_type}</td>
                    <td className="py-2 pr-3">
                      <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                        j.status === "completed" ? "bg-[#3ea36b]/18 text-[#7ee0a8]" : j.status === "failed" ? "bg-[#e0483a]/18 text-[#ff9b91]" : "bg-[#f5a623]/18 text-[#ffd07a]"
                      }`}>{j.status}</span>
                    </td>
                    <td className="py-2 pr-3">{j.message}{j.error_detail ? ` (${j.error_detail.slice(0, 80)})` : ""}</td>
                    <td className="py-2 pr-3 font-mono">{j.duration_sec !== null ? `${j.duration_sec}s` : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
