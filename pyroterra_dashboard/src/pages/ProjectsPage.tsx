import { useState, type FormEvent } from "react";
import { FolderPlus, MapPin, Trash2, UploadCloud } from "lucide-react";
import type { PageId, ProjectSummary } from "../types/pyroterra";
import { api } from "../services/apiClient";

interface ProjectsPageProps {
  projects: ProjectSummary[];
  activeProjectId: string | null;
  onSelectProject: (id: string) => void;
  onRefresh: () => Promise<void>;
  onNavigate: (page: PageId) => void;
}

export function ProjectsPage({
  projects,
  activeProjectId,
  onSelectProject,
  onRefresh,
  onNavigate,
}: ProjectsPageProps) {
  const [name, setName] = useState("");
  const [desc, setDesc] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const handleCreate = async (e: FormEvent) => {
    e.preventDefault();
    if (name.trim().length < 2) return;
    setBusy(true);
    setError(null);
    try {
      const created = await api.createProject(name.trim(), desc.trim());
      setName("");
      setDesc("");
      await onRefresh();
      onSelectProject(created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create project.");
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (id: string) => {
    setBusy(true);
    setError(null);
    try {
      await api.deleteProject(id);
      setConfirmDeleteId(null);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete project.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="pyro-fade-in space-y-5">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-white">Wildfire Analysis Projects</h1>
        <p className="mt-1 text-sm text-[#a6b4ac]">
          Create and reopen persistent SQLite-backed projects. Large GeoTIFFs are stored safely on disk outside the database.
        </p>
      </div>

      {error && (
        <div className="rounded-xl border border-[#e0483a]/45 bg-[#e0483a]/12 px-4 py-3 text-xs text-[#ffb0a8]">
          {error}
        </div>
      )}

      <form onSubmit={handleCreate} className="pyro-card grid grid-cols-1 gap-3 p-4 md:grid-cols-12 md:items-end">
        <div className="md:col-span-4">
          <label className="mb-1 block text-[11px] font-medium text-[#b6c4bc]">Project Name</label>
          <input
            required
            minLength={2}
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g., Similipal 2023 Burn Assessment"
            className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-3 text-xs text-white placeholder-[#708078] focus:border-[#ff6a1a]"
          />
        </div>
        <div className="md:col-span-5">
          <label className="mb-1 block text-[11px] font-medium text-[#b6c4bc]">Description (optional)</label>
          <input
            value={desc}
            onChange={(e) => setDesc(e.target.value)}
            placeholder="Study notes, sensor pair, or fire period"
            className="h-9 w-full rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-3 text-xs text-white placeholder-[#708078] focus:border-[#ff6a1a]"
          />
        </div>
        <div className="md:col-span-3">
          <button
            type="submit"
            disabled={busy || name.trim().length < 2}
            className="inline-flex h-9 w-full items-center justify-center gap-1.5 rounded-lg border border-[#ff6a1a]/60 bg-[#ff6a1a]/20 px-4 text-xs font-semibold text-[#ffe0cc] hover:bg-[#ff6a1a]/30 disabled:opacity-50"
          >
            <FolderPlus className="h-4 w-4" aria-hidden="true" />
            Create Project
          </button>
        </div>
      </form>

      {projects.length === 0 ? (
        <div className="pyro-card flex flex-col items-center gap-2 p-10 text-center">
          <p className="text-sm font-semibold text-white">No projects yet</p>
          <p className="max-w-md text-xs text-[#8fa197]">
            Create a project above to define a study area, upload satellite GeoTIFF imagery, preprocess it, and run compatible frozen PyroTerra models.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {projects.map((p) => {
            const isActive = p.id === activeProjectId;
            return (
              <div
                key={p.id}
                className={`pyro-card flex flex-col justify-between gap-3 p-4 ${isActive ? "pyro-card-accent" : ""}`}
              >
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <h2 className="text-[15px] font-semibold text-white">{p.name}</h2>
                      <p className="font-mono text-[10px] text-[#7e8d85]">{p.id}</p>
                    </div>
                    {isActive && (
                      <span className="rounded-full border border-[#ff6a1a]/45 bg-[#ff6a1a]/16 px-2 py-0.5 text-[10px] font-semibold text-[#ffd2b5] uppercase">
                        Active
                      </span>
                    )}
                  </div>
                  {p.description && <p className="mt-2 text-xs text-[#a6b4ac]">{p.description}</p>}

                  <dl className="mt-3 grid grid-cols-3 gap-2 rounded-lg border border-white/8 bg-black/25 p-2.5 text-center text-[11px]">
                    <div>
                      <dt className="text-[#84958c]">Uploads</dt>
                      <dd className="font-mono font-semibold text-white">{p.upload_count}</dd>
                    </div>
                    <div>
                      <dt className="text-[#84958c]">Jobs</dt>
                      <dd className="font-mono font-semibold text-white">{p.job_count}</dd>
                    </div>
                    <div>
                      <dt className="text-[#84958c]">Results</dt>
                      <dd className="font-mono font-semibold text-[#7ee0a8]">{p.result_count}</dd>
                    </div>
                  </dl>
                  <div className="mt-2 text-[11px] text-[#8fa197]">
                    Study area:{" "}
                    {p.study_area_summary ? (
                      <span className="text-[#ffd07a]">
                        {p.study_area_summary.name} ({p.study_area_summary.area_ha.toLocaleString()} ha)
                      </span>
                    ) : (
                      <span>Not selected yet</span>
                    )}
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#94ad9e]/14 pt-3">
                  <div className="flex gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        onSelectProject(p.id);
                        onNavigate("study-area");
                      }}
                      className="inline-flex items-center gap-1 rounded-md border border-[#94ad9e]/25 bg-white/5 px-2 py-1 text-[11px] text-[#dce4df] hover:border-[#f5a623]/50"
                    >
                      <MapPin className="h-3 w-3" aria-hidden="true" />
                      Area
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        onSelectProject(p.id);
                        onNavigate("upload");
                      }}
                      className="inline-flex items-center gap-1 rounded-md border border-[#94ad9e]/25 bg-white/5 px-2 py-1 text-[11px] text-[#dce4df] hover:border-[#ff6a1a]/50"
                    >
                      <UploadCloud className="h-3 w-3" aria-hidden="true" />
                      Upload
                    </button>
                  </div>

                  {confirmDeleteId === p.id ? (
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleDelete(p.id)}
                        className="rounded-md bg-[#e0483a] px-2 py-1 text-[11px] font-semibold text-white"
                      >
                        Confirm Delete
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(null)}
                        className="rounded-md bg-white/10 px-2 py-1 text-[11px] text-[#c7d4cc]"
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setConfirmDeleteId(p.id)}
                      className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] text-[#ff9b91] hover:bg-[#e0483a]/15"
                    >
                      <Trash2 className="h-3 w-3" aria-hidden="true" />
                      Delete
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
