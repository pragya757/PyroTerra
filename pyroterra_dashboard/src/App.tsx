import { useCallback, useEffect, useState } from "react";
import { AppShell, WORKSPACE_NAV_ITEMS } from "./components/AppShell";
import { BenchmarkingPage } from "./pages/BenchmarkingPage";
import { BoundaryRefinementPage } from "./pages/BoundaryRefinementPage";
import { BurnSeverityPage } from "./pages/BurnSeverityPage";
import { OverviewPage } from "./pages/OverviewPage";
import { ProcessingPage } from "./pages/ProcessingPage";
import { ProjectsPage } from "./pages/ProjectsPage";
import { ResultsPage } from "./pages/ResultsPage";
import { SecondaryPage } from "./pages/SecondaryPages";
import { SimilipalPage } from "./pages/SimilipalPage";
import { StudyAreaPage } from "./pages/StudyAreaPage";
import { UploadPage } from "./pages/UploadPage";
import { VegetationChangePage } from "./pages/VegetationChangePage";
import { api } from "./services/apiClient";
import type { ModelSpec, OverviewResponse, PageId, ProjectDetail, ProjectSummary } from "./types/pyroterra";

const VALID_IDS = new Set<string>(WORKSPACE_NAV_ITEMS.map((n) => n.id));
const LS_ACTIVE_PROJECT = "pyroterra_active_project_id";

function readHashPage(): PageId {
  const raw = window.location.hash.replace(/^#\/?/, "").trim();
  if (raw === "vegetation-change") return "vegetation";
  return VALID_IDS.has(raw) ? (raw as PageId) : "overview";
}

export default function App() {
  const [activePage, setActivePage] = useState<PageId>(() => readHashPage());
  const [backendOnline, setBackendOnline] = useState(false);
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [models, setModels] = useState<ModelSpec[]>([]);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(() => localStorage.getItem(LS_ACTIVE_PROJECT));
  const [activeProject, setActiveProject] = useState<ProjectDetail | null>(null);
  const [selectedResultId, setSelectedResultId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refreshGlobal = useCallback(async () => {
    setError(null);
    try {
      await api.health();
      const [ov, pr, md] = await Promise.all([api.overview(), api.listProjects(), api.models()]);
      setBackendOnline(true);
      setOverview(ov);
      setProjects(pr.projects);
      setModels(md.models);
      setActiveProjectId((prev) => {
        if (prev && pr.projects.some((p) => p.id === prev)) return prev;
        return pr.projects[0]?.id ?? null;
      });
    } catch (err) {
      setBackendOnline(false);
      setError(err instanceof Error ? err.message : "Failed to connect to local backend.");
    }
  }, []);

  const refreshActiveProject = useCallback(async () => {
    if (!activeProjectId) {
      setActiveProject(null);
      return;
    }
    try {
      const detail = await api.getProject(activeProjectId);
      setActiveProject(detail);
      localStorage.setItem(LS_ACTIVE_PROJECT, activeProjectId);
      await api.overview().then(setOverview).catch(() => {});
      await api.listProjects().then((r) => setProjects(r.projects)).catch(() => {});
    } catch {
      setActiveProject(null);
    }
  }, [activeProjectId]);

  useEffect(() => {
    void refreshGlobal();
  }, [refreshGlobal]);

  useEffect(() => {
    void refreshActiveProject();
  }, [refreshActiveProject]);

  useEffect(() => {
    const onHash = () => setActivePage(readHashPage());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const navigate = (page: PageId) => {
    setActivePage(page);
    window.location.hash = page === "overview" ? "" : `#/${page}`;
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const selectProject = (id: string) => {
    setActiveProjectId(id);
    setSelectedResultId(null);
    localStorage.setItem(LS_ACTIVE_PROJECT, id);
  };

  return (
    <AppShell
      activePage={activePage}
      onNavigate={navigate}
      projects={projects}
      activeProjectId={activeProjectId}
      onSelectProject={selectProject}
      backendOnline={backendOnline}
    >
      {activePage === "overview" && (
        <OverviewPage
          overview={overview}
          backendOnline={backendOnline}
          error={error}
          onRetry={() => void refreshGlobal()}
          onNavigate={navigate}
        />
      )}
      {activePage === "projects" && (
        <ProjectsPage
          projects={projects}
          activeProjectId={activeProjectId}
          onSelectProject={selectProject}
          onRefresh={refreshGlobal}
          onNavigate={navigate}
        />
      )}
      {activePage === "study-area" && (
        <StudyAreaPage project={activeProject} onRefreshProject={refreshActiveProject} onNavigate={navigate} />
      )}
      {activePage === "upload" && (
        <UploadPage project={activeProject} onRefreshProject={refreshActiveProject} onNavigate={navigate} />
      )}
      {activePage === "processing" && (
        <ProcessingPage
          project={activeProject}
          models={models}
          onRefreshProject={refreshActiveProject}
          onSelectResult={(rid) => {
            setSelectedResultId(rid);
          }}
          onNavigate={navigate}
        />
      )}
      {activePage === "results" && (
        <ResultsPage
          project={activeProject}
          selectedResultId={selectedResultId}
          onSelectResult={setSelectedResultId}
          onNavigate={navigate}
        />
      )}
      {activePage === "boundary-refinement" && <BoundaryRefinementPage />}
      {activePage === "vegetation" && <VegetationChangePage />}
      {activePage === "burn-severity" && <BurnSeverityPage />}
      {activePage === "similipal" && <SimilipalPage />}
      {activePage === "benchmarking" && <BenchmarkingPage />}
      {["satellites", "reports"].includes(activePage) && (
        <SecondaryPage
          pageId={activePage as "satellites" | "reports"}
          onBackOverview={() => navigate("overview")}
        />
      )}
    </AppShell>
  );
}
