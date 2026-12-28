import type {
  BenchmarkSummaryResponse,
  CompatibilityResponse,
  HealthResponse,
  ImageRole,
  JobRecord,
  ModelSpec,
  OverviewResponse,
  ProjectDetail,
  ProjectSummary,
  RefinementCohortSummary,
  RefinementParams,
  RefinementRecord,
  RefinementSource,
  ReferenceLabelAudit,
  ResultRecord,
  SeverityAnalysisRecord,
  SeverityCatalogDataset,
  SeverityClassSpec,
  SeverityCompareResponse,
  SeverityThresholdPreset,
  StudyArea,
  UploadRecord,
  VegAnalysisRecord,
  VegCatalogDataset,
} from "../types/pyroterra";

const API_BASE = (import.meta.env.VITE_PYROTERRA_API_URL ?? "").replace(/\/$/, "");

function url(path: string): string {
  return `${API_BASE}${path}`;
}

async function reqJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url(path), {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (typeof data?.detail === "string") msg = data.detail;
      else if (data?.detail?.message) msg = `${data.detail.message}: ${(data.detail.issues ?? []).join("; ")}`;
    } catch {
      // keep status message
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export const api = {
  assetUrl: (path: string) => url(path),
  health: () => reqJson<HealthResponse>("/api/v1/health"),
  overview: () => reqJson<OverviewResponse>("/api/v1/overview"),
  models: () => reqJson<{ models: ModelSpec[] }>("/api/v1/models"),
  listProjects: () => reqJson<{ projects: ProjectSummary[] }>("/api/v1/projects"),
  createProject: (name: string, description = "") =>
    reqJson<ProjectDetail>("/api/v1/projects", {
      method: "POST",
      body: JSON.stringify({ name, description }),
    }),
  getProject: (projectId: string) => reqJson<ProjectDetail>(`/api/v1/projects/${projectId}`),
  deleteProject: (projectId: string) =>
    reqJson<{ deleted: boolean }>(`/api/v1/projects/${projectId}`, { method: "DELETE" }),
  saveStudyArea: (
    projectId: string,
    payload: { name: string; geometry: Record<string, unknown>; source: "drawn" | "uploaded_geojson" | "preset" }
  ) =>
    reqJson<StudyArea>(`/api/v1/projects/${projectId}/study-area`, {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  deleteStudyArea: (projectId: string) =>
    reqJson<{ deleted: boolean }>(`/api/v1/projects/${projectId}/study-area`, { method: "DELETE" }),
  geocode: (q: string) =>
    reqJson<{ results: Array<{ display_name: string; lat: number; lon: number }>; online: boolean; note?: string }>(
      `/api/v1/geocode?q=${encodeURIComponent(q)}`
    ),
  uploadFileWithProgress: (
    projectId: string,
    file: File,
    role: ImageRole,
    onProgress: (pct: number) => void
  ): Promise<UploadRecord> =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", url(`/api/v1/projects/${projectId}/uploads`));
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable) onProgress(Math.round((ev.loaded / ev.total) * 100));
      };
      xhr.onload = () => {
        try {
          const data = JSON.parse(xhr.responseText || "{}");
          if (xhr.status >= 200 && xhr.status < 300) resolve(data as UploadRecord);
          else reject(new Error(data?.detail || `Upload failed (${xhr.status})`));
        } catch {
          reject(new Error(`Upload failed (${xhr.status})`));
        }
      };
      xhr.onerror = () => reject(new Error("Network error uploading file to PyroTerra backend."));
      const fd = new FormData();
      fd.append("file", file);
      fd.append("role", role);
      xhr.send(fd);
    }),
  updateUploadRole: (uploadId: string, role: ImageRole) =>
    reqJson<UploadRecord>(`/api/v1/uploads/${uploadId}`, {
      method: "PATCH",
      body: JSON.stringify({ role }),
    }),
  deleteUpload: (uploadId: string) =>
    reqJson<{ deleted: boolean }>(`/api/v1/uploads/${uploadId}`, { method: "DELETE" }),
  preprocess: (
    projectId: string,
    payload: {
      upload_id: string;
      clip_to_study_area: boolean;
      target_crs?: string | null;
      align_to_upload_id?: string | null;
    }
  ) =>
    reqJson<JobRecord>(`/api/v1/projects/${projectId}/preprocess`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  checkCompatibility: (
    projectId: string,
    payload: {
      model_id: "mtu_net" | "siamese_unet" | "wst_mtunet";
      seed: 42 | 123 | 2024;
      pre_fire_upload_id?: string | null;
      post_fire_upload_id?: string | null;
      terrain_upload_id?: string | null;
      hybas_upload_id?: string | null;
      watershed_valid_upload_id?: string | null;
      reference_mask_upload_id?: string | null;
      reflectance_mode:
        | "auto_from_metadata"
        | "float_reflectance"
        | "s2_uint16_no_offset"
        | "s2_uint16_pb0400_0500_offset"
        | "floga_legacy_float_minus_0100";
    },
    allowBandFallback = false
  ) =>
    reqJson<CompatibilityResponse>(
      `/api/v1/projects/${projectId}/check-compatibility?allow_band_order_fallback=${allowBandFallback}`,
      { method: "POST", body: JSON.stringify(payload) }
    ),
  runInference: (
    projectId: string,
    payload: {
      model_id: "mtu_net" | "siamese_unet" | "wst_mtunet";
      seed: 42 | 123 | 2024;
      pre_fire_upload_id?: string | null;
      post_fire_upload_id?: string | null;
      terrain_upload_id?: string | null;
      hybas_upload_id?: string | null;
      watershed_valid_upload_id?: string | null;
      reference_mask_upload_id?: string | null;
      reflectance_mode:
        | "auto_from_metadata"
        | "float_reflectance"
        | "s2_uint16_no_offset"
        | "s2_uint16_pb0400_0500_offset"
        | "floga_legacy_float_minus_0100";
      threshold_override?: number | null;
      allow_band_order_fallback: boolean;
      clip_to_study_area: boolean;
    }
  ) =>
    reqJson<JobRecord>(`/api/v1/projects/${projectId}/inference`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getJob: (jobId: string) => reqJson<JobRecord>(`/api/v1/jobs/${jobId}`),
  getResult: (resultId: string) => reqJson<ResultRecord>(`/api/v1/results/${resultId}`),
  getCabuarValBenchmark: () => reqJson<BenchmarkSummaryResponse>("/api/v1/benchmarks/cabuar-val"),
  benchmarkArtifactUrl: (name: string) => url(`/api/v1/benchmarks/cabuar-val/artifact/${encodeURIComponent(name)}`),
  listRefinementSources: () => reqJson<{ sources: RefinementSource[] }>("/api/v1/refinements/sources"),
  listRefinements: (sourceResultId?: string) =>
    reqJson<{ refinements: RefinementRecord[] }>(
      sourceResultId ? `/api/v1/refinements?source_result_id=${encodeURIComponent(sourceResultId)}` : "/api/v1/refinements"
    ),
  runRefinement: (payload: { source_result_id: string; params: RefinementParams; label?: string }) =>
    reqJson<RefinementRecord>("/api/v1/refinements/run", { method: "POST", body: JSON.stringify(payload) }),
  deleteRefinement: (refId: string) =>
    reqJson<{ deleted: boolean }>(`/api/v1/refinements/${refId}`, { method: "DELETE" }),
  getRefinementCohortExperiment: () =>
    reqJson<RefinementCohortSummary>("/api/v1/refinements/cohort-experiment"),
  refinementCohortArtifactUrl: (name: string) =>
    url(`/api/v1/refinements/cohort-experiment/artifact/${encodeURIComponent(name)}`),
  getVegSources: () => reqJson<{ datasets: VegCatalogDataset[]; sensors: Array<{ id: string; name: string; native_res_m: number; default_scale_note: string }>; change_classes: Array<{ code: number; label: string; rgba: number[] }> }>("/api/v1/vegetation/sources"),
  listVegAnalyses: () => reqJson<{ analyses: VegAnalysisRecord[] }>("/api/v1/vegetation/analyses"),
  runVegAnalysis: (payload: Record<string, unknown>) =>
    reqJson<VegAnalysisRecord>("/api/v1/vegetation/analyses", { method: "POST", body: JSON.stringify(payload) }),
  inspectVegPixel: (analysisId: string, lon: number, lat: number) =>
    reqJson<{ lon: number; lat: number; values: Record<string, number | null> }>(`/api/v1/vegetation/analyses/${analysisId}/pixel?lon=${lon}&lat=${lat}`),
  deleteVegAnalysis: (analysisId: string) =>
    reqJson<{ deleted: boolean }>(`/api/v1/vegetation/analyses/${analysisId}`, { method: "DELETE" }),
  getSeveritySources: () =>
    reqJson<{
      datasets: SeverityCatalogDataset[];
      sensors: Array<{ id: string; name: string; native_res_m: number; default_scale_note: string }>;
      severity_classes: SeverityClassSpec[];
      threshold_presets: Record<string, SeverityThresholdPreset>;
      reference_label_audit: ReferenceLabelAudit;
    }>("/api/v1/severity/sources"),
  getSeverityCompatibility: () =>
    reqJson<{ reference_label_audit: ReferenceLabelAudit; rows: Array<Record<string, string>> }>("/api/v1/severity/dataset-compatibility"),
  listSeverityAnalyses: (eventId?: string) =>
    reqJson<{ analyses: SeverityAnalysisRecord[] }>(
      eventId ? `/api/v1/severity/analyses?event_id=${encodeURIComponent(eventId)}` : "/api/v1/severity/analyses"
    ),
  runSeverityAnalysis: (payload: Record<string, unknown>) =>
    reqJson<SeverityAnalysisRecord>("/api/v1/severity/analyses", { method: "POST", body: JSON.stringify(payload) }),
  compareSeverityAnalyses: (analysisIds: string[]) =>
    reqJson<SeverityCompareResponse>("/api/v1/severity/analyses/compare", {
      method: "POST",
      body: JSON.stringify({ analysis_ids: analysisIds }),
    }),
  inspectSeverityPixel: (analysisId: string, lon: number, lat: number) =>
    reqJson<{ lon: number; lat: number; values: Record<string, number | null>; class_label: string | null }>(
      `/api/v1/severity/analyses/${analysisId}/pixel?lon=${lon}&lat=${lat}`
    ),
  deleteSeverityAnalysis: (analysisId: string) =>
    reqJson<{ deleted: boolean }>(`/api/v1/severity/analyses/${analysisId}`, { method: "DELETE" }),
  getSimilipalInventory: () => reqJson<Record<string, unknown>>("/api/v1/similipal/inventory"),
  listSimilipalWorkflows: (seasonId?: string) =>
    reqJson<{ workflows: Array<Record<string, unknown>> }>(
      seasonId ? `/api/v1/similipal/workflows?season_id=${encodeURIComponent(seasonId)}` : "/api/v1/similipal/workflows"
    ),
  runSimilipalWorkflow: (payload: Record<string, unknown>) =>
    reqJson<Record<string, unknown>>("/api/v1/similipal/workflows/run", { method: "POST", body: JSON.stringify(payload) }),
  deleteSimilipalWorkflow: (wfId: string) =>
    reqJson<{ deleted: boolean }>(`/api/v1/similipal/workflows/${wfId}`, { method: "DELETE" }),
};
