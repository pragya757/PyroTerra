import { useState, type ReactNode } from "react";
import {
  ChevronDown,
  Flame,
  FolderKanban,
  Layers,
  Menu,
  ShieldCheck,
  X,
} from "lucide-react";
import type { NavItem, PageId, ProjectSummary } from "../types/pyroterra";

export const WORKSPACE_NAV_ITEMS: NavItem[] = [
  { id: "similipal", label: "Similipal Hub", shortLabel: "Similipal", group: "primary", description: "Unified 7-capability, 14-step Similipal Forest (Odisha) workflow & results" },
  { id: "overview", label: "Overview", group: "primary", description: "Live workspace status & quick-start workflow" },
  { id: "projects", label: "Projects", group: "primary", description: "Create, manage & reopen wildfire projects" },
  { id: "study-area", label: "Study Area", group: "primary", description: "Draw rectangle/polygon or upload GeoJSON boundary" },
  { id: "upload", label: "Satellite Image Upload", shortLabel: "Upload", group: "primary", description: "Upload GeoTIFF, JPEG, or PNG with metadata validation" },
  { id: "processing", label: "Processing & Inference", shortLabel: "Processing", group: "primary", description: "Preprocess, validate compatibility & run frozen models" },
  { id: "results", label: "Result Analysis", shortLabel: "Results", group: "primary", description: "Inspect georeferenced predictions, metrics & downloads" },
  { id: "boundary-refinement", label: "Boundary Refinement", shortLabel: "Refinement", group: "primary", description: "Module 1: Independent post-processing refinement & Boundary F1" },
  { id: "vegetation", label: "Vegetation Change", shortLabel: "Vegetation", group: "primary", description: "Module 2: Multi-temporal NDVI, NDMI, NBR & spectral recovery trends" },
  { id: "burn-severity", label: "Burn Severity", shortLabel: "Severity", group: "primary", description: "Module 3: Spectral dNBR/RdNBR/RBR burn severity assessment & multi-sensor comparison" },
  { id: "benchmarking", label: "Benchmarking", shortLabel: "Benchmarking", group: "primary", description: "Full CaBuAr Harmonized V1 validation-cohort comparison (A1/A3/A5/A7)" },
  { id: "satellites", label: "Satellite Explorer", group: "module", description: "Future module: scene catalog & PB baseline audit" },
  { id: "reports", label: "Reports & Exports", group: "module", description: "Download JSON/CSV reports from completed runs" },
];

interface AppShellProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  projects: ProjectSummary[];
  activeProjectId: string | null;
  onSelectProject: (id: string) => void;
  backendOnline: boolean;
  children: ReactNode;
}

export function AppShell({
  activePage,
  onNavigate,
  projects,
  activeProjectId,
  onSelectProject,
  backendOnline,
  children,
}: AppShellProps) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [modulesOpen, setModulesOpen] = useState(false);

  const primaryItems = WORKSPACE_NAV_ITEMS.filter((n) => n.group === "primary");
  const moduleItems = WORKSPACE_NAV_ITEMS.filter((n) => n.group === "module");
  const moduleActive = moduleItems.some((m) => m.id === activePage);

  const go = (id: PageId) => {
    onNavigate(id);
    setMobileOpen(false);
    setModulesOpen(false);
  };

  return (
    <div className="pyro-backdrop flex min-h-dvh flex-col">
      <header className="sticky top-0 z-40 border-b border-[#94ad9e]/20 bg-[#080c0a]/92 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-[1600px] items-center justify-between gap-3 px-4 lg:px-6">
          {/* Brand */}
          <button
            type="button"
            onClick={() => go("overview")}
            className="flex shrink-0 items-center gap-2.5 rounded-lg py-1 pr-2 text-left"
          >
            <span className="flex h-9 w-9 items-center justify-center rounded-lg border border-[#ff6a1a]/45 bg-[#ff6a1a]/15 text-[#ff8e47]">
              <Flame className="h-5 w-5" aria-hidden="true" />
            </span>
            <span className="flex flex-col leading-tight">
              <span className="text-[15px] font-bold tracking-tight text-white">
                Pyro<span className="text-[#ff7a2f]">Terra</span>
              </span>
              <span className="text-[10px] font-medium tracking-wider text-[#8fa197] uppercase">
                Full-Stack Geospatial
              </span>
            </span>
          </button>

          {/* Desktop nav */}
          <nav aria-label="Primary" className="hidden items-center gap-1 xl:flex">
            {primaryItems.map((item) => {
              const isActive = activePage === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => go(item.id)}
                  aria-current={isActive ? "page" : undefined}
                  className={`relative whitespace-nowrap rounded-md px-2.5 py-2 text-[13px] font-medium transition-colors ${
                    isActive
                      ? "bg-[#ff6a1a]/16 text-[#ffd2b5] ring-1 ring-[#ff6a1a]/45"
                      : "text-[#b6c4bc] hover:bg-white/5 hover:text-white"
                  }`}
                >
                  {item.shortLabel ?? item.label}
                  {isActive && (
                    <span
                      aria-hidden="true"
                      className="absolute inset-x-2 -bottom-[1px] h-[2px] rounded-full bg-[#ff6a1a]"
                    />
                  )}
                </button>
              );
            })}

            <div className="relative">
              <button
                type="button"
                aria-expanded={modulesOpen}
                onClick={() => setModulesOpen((o) => !o)}
                className={`inline-flex items-center gap-1 whitespace-nowrap rounded-md px-2.5 py-2 text-[13px] font-medium transition-colors ${
                  moduleActive
                    ? "bg-[#ff6a1a]/16 text-[#ffd2b5] ring-1 ring-[#ff6a1a]/45"
                    : "text-[#b6c4bc] hover:bg-white/5 hover:text-white"
                }`}
              >
                <Layers className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Modules</span>
                <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
              {modulesOpen && (
                <div className="absolute right-0 top-12 z-50 w-72 rounded-xl border border-[#94ad9e]/25 bg-[#0e1512] p-1.5 shadow-2xl">
                  {moduleItems.map((m) => (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => go(m.id)}
                      aria-current={activePage === m.id ? "page" : undefined}
                      className={`block w-full rounded-lg px-3 py-2 text-left transition-colors ${
                        activePage === m.id ? "bg-[#ff6a1a]/18 text-[#ffd2b5]" : "text-[#c4d1ca] hover:bg-white/5"
                      }`}
                    >
                      <div className="text-[13px] font-medium">{m.label}</div>
                      <div className="text-[11px] text-[#84958c]">{m.description}</div>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </nav>

          {/* Active project selector + local backend status (NO API KEY!) */}
          <div className="flex shrink-0 items-center gap-2">
            {projects.length > 0 && (
              <div className="hidden items-center gap-1.5 rounded-lg border border-[#94ad9e]/25 bg-[#101714] px-2 py-1 md:flex">
                <FolderKanban className="h-3.5 w-3.5 text-[#ff8e47]" aria-hidden="true" />
                <select
                  aria-label="Active project"
                  value={activeProjectId ?? ""}
                  onChange={(e) => onSelectProject(e.target.value)}
                  className="max-w-[160px] bg-transparent text-[12px] font-medium text-[#eef2ef] focus:outline-none"
                >
                  {projects.map((p) => (
                    <option key={p.id} value={p.id} className="bg-[#0e1512] text-white">
                      {p.name}
                    </option>
                  ))}
                </select>
              </div>
            )}

            <span
              className={`hidden items-center gap-1.5 rounded-full border px-2.5 py-1 text-[10px] font-semibold tracking-wider uppercase sm:inline-flex ${
                backendOnline
                  ? "border-[#3ea36b]/40 bg-[#3ea36b]/14 text-[#7ee0a8]"
                  : "border-[#e0483a]/40 bg-[#e0483a]/14 text-[#ff9b91]"
              }`}
            >
              <ShieldCheck className="h-3 w-3" aria-hidden="true" />
              {backendOnline ? "API Online · No Key" : "Backend Offline"}
            </span>

            <button
              type="button"
              aria-label={mobileOpen ? "Close menu" : "Open menu"}
              onClick={() => setMobileOpen((o) => !o)}
              className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-[#94ad9e]/25 bg-[#101714] text-white xl:hidden"
            >
              {mobileOpen ? <X className="h-4 w-4" aria-hidden="true" /> : <Menu className="h-4 w-4" aria-hidden="true" />}
            </button>
          </div>
        </div>

        {mobileOpen && (
          <nav aria-label="Mobile" className="border-t border-[#94ad9e]/15 bg-[#0b110e] px-4 py-3 xl:hidden">
            <div className="grid gap-1 sm:grid-cols-2">
              {WORKSPACE_NAV_ITEMS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => go(item.id)}
                  aria-current={activePage === item.id ? "page" : undefined}
                  className={`rounded-lg px-3 py-2 text-left text-[13px] font-medium ${
                    activePage === item.id
                      ? "bg-[#ff6a1a]/18 text-[#ffd2b5] ring-1 ring-[#ff6a1a]/45"
                      : "text-[#b6c4bc] hover:bg-white/5"
                  }`}
                >
                  <div>{item.label}</div>
                  <div className="text-[11px] font-normal text-[#809187]">{item.description}</div>
                </button>
              ))}
            </div>
          </nav>
        )}
      </header>

      <main className="mx-auto w-full max-w-[1600px] flex-1 px-4 py-5 lg:px-6">{children}</main>

      <footer className="mt-8 border-t border-[#94ad9e]/15 bg-[#080c0a]/85">
        <div className="mx-auto flex max-w-[1600px] flex-col items-start justify-between gap-2 px-4 py-3 text-[11px] text-[#7e8d85] sm:flex-row sm:items-center lg:px-6">
          <span>PyroTerra Milestone 2 — Local Full-Stack Geospatial Platform (No API Key Required)</span>
          <span>Frozen research code &amp; Stage 1 checkpoints remain read-only &amp; untouched</span>
        </div>
      </footer>
    </div>
  );
}
