import { ModulePlaceholder } from "../components/ModulePlaceholder";
import type { PageId } from "../types/pyroterra";

type FutureId = Exclude<PageId, "overview" | "projects" | "upload" | "study-area" | "processing" | "results" | "benchmarking" | "boundary-refinement" | "vegetation" | "similipal">;

interface SecondaryPageProps {
  pageId: FutureId;
  onBackOverview: () => void;
}

const PAGE_CONFIG: Record<FutureId, {
  title: string;
  phaseLabel: string;
  description: string;
  plannedInputs: string[];
  plannedOutputs: string[];
  integrationNote: string;
}> = {
  "burn-severity": {
    title: "Burn Severity Assessment",
    phaseLabel: "FUTURE RESEARCH MODULE",
    description: "Reserved for burn-severity mapping once independent ground-truth severity labels are supplied.",
    plannedInputs: ["Independent CBI / field severity reference labels", "Pre/post dNBR / RdNBR rasters", "Topographic context features"],
    plannedOutputs: ["Validated severity class maps & confusion matrices", "Uncertainty-aware summaries"],
    integrationNote: "dNBR alone must not be presented as validated severity accuracy without independent reference labels.",
  },
  satellites: {
    title: "Satellite Data Explorer",
    phaseLabel: "FUTURE RESEARCH MODULE",
    description: "Future scene catalog for Sentinel-2, Landsat 8/9, and MODIS provenance, ESA PB baselines, and cloud coverage.",
    plannedInputs: ["Verified scene provenance CSVs & GEE manifests", "PB N0400/N0500 offset flags"],
    plannedOutputs: ["Filterable scene table & footprint viewer", "Read-only manifest exports"],
    integrationNote: "No external API key is required for local dashboard features.",
  },
  reports: {
    title: "Reports & Exports",
    phaseLabel: "INTEGRATED ON RESULTS PAGE",
    description: "Download JSON and CSV reports, GeoTIFF masks, probability maps, and WGS84 GeoJSON polygons directly from any completed run on the Result Analysis page.",
    plannedInputs: ["Completed inference job outputs stored in SQLite/disk"],
    plannedOutputs: ["Per-result JSON & CSV reports", "GeoTIFF & GeoJSON downloads"],
    integrationNote: "Use the Result Analysis page to download artifacts from real completed inference runs.",
  },
};

export function SecondaryPage({ pageId, onBackOverview }: SecondaryPageProps) {
  const cfg = PAGE_CONFIG[pageId];
  return <ModulePlaceholder {...cfg} onBackOverview={onBackOverview} />;
}
