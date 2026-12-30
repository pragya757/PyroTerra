import { Activity, Cpu, Database, FolderKanban, MapPin, ShieldCheck, UploadCloud } from "lucide-react";
import { PyroTerraLogo } from "../components/PyroTerraLogo";
import type { OverviewResponse, PageId } from "../types/pyroterra";

interface OverviewPageProps {
  overview: OverviewResponse | null;
  backendOnline: boolean;
  error: string | null;
  onRetry: () => void;
  onNavigate: (page: PageId) => void;
}

export function OverviewPage({ overview, backendOnline, error, onRetry, onNavigate }: OverviewPageProps) {
  const s = overview?.stats;

  return (
    <div className="pyro-fade-in space-y-6">
      {/* Hero */}
      <section className="pyro-card pyro-card-accent relative overflow-hidden p-5 sm:p-6">
        <div aria-hidden="true" className="pointer-events-none absolute -right-12 -top-12 h-48 w-80 rounded-full bg-[#ff6a1a]/15 blur-3xl" />
        <div className="relative flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
          <div>
            <div className="mb-1.5 inline-flex items-center gap-1.5 rounded-full border border-[#3ea36b]/45 bg-[#3ea36b]/14 px-2.5 py-0.5 text-[10px] font-semibold tracking-wider text-[#8ce8b5] uppercase">
              <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
              No API Key Required · Local Full-Stack Backend
            </div>
            <div className="flex items-center gap-3">
              <PyroTerraLogo variant="icon" size="lg" decorative />
              <h1 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
                Pyro<span className="text-[#ff7a2f]">Terra</span> Geospatial Wildfire Platform
              </h1>
            </div>
            <p className="mt-1 max-w-3xl text-sm text-[#a6b4ac]">
              Select a geographical study area, upload georeferenced Sentinel-2 imagery, preprocess &amp; align rasters, run frozen PyTorch checkpoints (<strong className="text-[#e4ece7]">MTU-Net</strong>, <strong className="text-[#e4ece7]">Siamese U-Net</strong>, <strong className="text-[#e4ece7]">WST-MTUNet</strong>), inspect real map outputs, and export GeoTIFF/GeoJSON/CSV reports.
            </p>
          </div>
          <div className="flex shrink-0 flex-wrap gap-2">
            <button type="button" onClick={() => onNavigate("projects")} className="inline-flex items-center gap-1.5 rounded-lg border border-[#ff6a1a]/65 bg-[#ff6a1a]/22 px-4 py-2 text-xs font-semibold text-[#ffe0cc] hover:bg-[#ff6a1a]/32">
              <FolderKanban className="h-4 w-4" aria-hidden="true" /> Create / Open Project
            </button>
            <button type="button" onClick={() => onNavigate("upload")} className="inline-flex items-center gap-1.5 rounded-lg border border-[#94ad9e]/30 bg-[#101714] px-4 py-2 text-xs font-medium text-[#e4ece7] hover:border-[#36b5c9]">
              <UploadCloud className="h-4 w-4" aria-hidden="true" /> Upload GeoTIFF
            </button>
          </div>
        </div>
      </section>

      {error && (
        <div className="pyro-card flex items-center justify-between gap-3 border-[#e0483a]/45 p-4 text-xs text-[#ffb0a8]">
          <span>Backend unreachable: {error}. Start FastAPI on port 8000 (`uvicorn app.main:app --port 8000`).</span>
          <button type="button" onClick={onRetry} className="rounded border border-[#ff6a1a]/50 px-3 py-1 text-[#ffd2b5]">Retry</button>
        </div>
      )}

      {/* Live SQLite KPI row (zero demo fabrication!) */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {[
          { label: "Saved Projects", value: s ? String(s.projects) : "—", sub: "SQLite persistent", icon: FolderKanban, accent: "text-[#ff8e47]" },
          { label: "Uploaded Files", value: s ? `${s.uploads} (${s.georeferenced_uploads} georef)` : "—", sub: "Stored outside DB", icon: UploadCloud, accent: "text-[#7ce1f0]" },
          { label: "Completed Jobs", value: s ? `${s.completed_jobs} / ${s.jobs}` : "—", sub: "Preprocess + inference", icon: Activity, accent: "text-[#ffd07a]" },
          { label: "Predicted Burned Area", value: s ? `${s.total_predicted_burned_ha.toLocaleString()} ha` : "—", sub: `${s?.results ?? 0} stored outputs`, icon: MapPin, accent: "text-[#7ee0a8]" },
        ].map((k) => {
          const Icon = k.icon;
          return (
            <div key={k.label} className="pyro-card p-4">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium text-[#99a9a0]">{k.label}</span>
                <Icon className={`h-4 w-4 ${k.accent}`} aria-hidden="true" />
              </div>
              <div className="mt-1 font-mono text-2xl font-semibold text-white">{k.value}</div>
              <div className="text-[11px] text-[#7e8d85]">{k.sub}</div>
            </div>
          );
        })}
      </div>

      {/* Interactive Workflow Launchpad */}
      <section className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
        {[
          { step: "Step 1", title: "Create Project", desc: "Name a wildfire analysis project persisted in SQLite.", page: "projects" as PageId },
          { step: "Step 2", title: "Select Study Area", desc: "Draw rectangle/polygon on MapLibre or upload GeoJSON boundary.", page: "study-area" as PageId },
          { step: "Step 3", title: "Upload Imagery", desc: "Upload GeoTIFF (preferred) or JPG/PNG preview with metadata audit.", page: "upload" as PageId },
          { step: "Step 4", title: "Preprocess & Analyse", desc: "Clip/align rasters, check model compatibility, and run frozen inference.", page: "processing" as PageId },
        ].map((card) => (
          <button
            key={card.step}
            type="button"
            onClick={() => onNavigate(card.page)}
            className="pyro-card flex flex-col items-start gap-1.5 p-4 text-left transition-colors hover:border-[#ff6a1a]/55"
          >
            <span className="rounded bg-[#ff6a1a]/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-[#ff9f61] uppercase">{card.step}</span>
            <h2 className="text-sm font-semibold text-white">{card.title}</h2>
            <p className="text-xs text-[#94a69c]">{card.desc}</p>
          </button>
        ))}
      </section>

      {/* Models + Frozen Research Assets */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="pyro-card p-4">
          <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
            <Cpu className="h-4 w-4 text-[#ff8e47]" aria-hidden="true" />
            Frozen PyTorch Models ({backendOnline ? "Ready Read-Only" : "Offline"})
          </h2>
          <div className="space-y-2">
            {(overview?.models ?? []).map((m) => (
              <div key={m.id} className="rounded-lg border border-[#94ad9e]/16 bg-black/25 p-3 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-white">{m.name}</span>
                  <span className="font-mono text-[10px] text-[#7ee0a8]">
                    {m.checkpoints.filter((c) => c.exists).length}/3 ckpts
                  </span>
                </div>
                <p className="mt-0.5 text-[11px] text-[#8fa197]">{m.description}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="pyro-card p-4">
          <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
            <Database className="h-4 w-4 text-[#36b5c9]" aria-hidden="true" />
            Protected Research Assets (Read-Only)
          </h2>
          <div className="space-y-2 text-xs">
            {(overview?.frozen_research_assets ?? []).map((a) => (
              <div key={a.id} className="flex items-center justify-between rounded-lg border border-[#94ad9e]/16 bg-black/25 px-3 py-2.5">
                <div>
                  <div className="font-semibold text-white">{a.name}</div>
                  <div className="text-[11px] text-[#8fa197]">{a.role}</div>
                </div>
                <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${a.available ? "bg-[#3ea36b]/18 text-[#7ee0a8]" : "bg-white/10 text-[#a6b4ac]"}`}>
                  {a.available ? "Verified" : "Pending"}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
