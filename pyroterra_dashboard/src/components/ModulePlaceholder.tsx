import { ArrowLeft, Wrench } from "lucide-react";
import { DemoBadge } from "./DemoBadge";

interface ModulePlaceholderProps {
  title: string;
  phaseLabel: string;
  description: string;
  plannedInputs: string[];
  plannedOutputs: string[];
  integrationNote: string;
  onBackOverview: () => void;
}

export function ModulePlaceholder({
  title,
  phaseLabel,
  description,
  plannedInputs,
  plannedOutputs,
  integrationNote,
  onBackOverview,
}: ModulePlaceholderProps) {
  return (
    <div className="pyro-fade-in space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="mb-1.5 flex items-center gap-2">
            <DemoBadge label={phaseLabel} variant="placeholder" />
            <DemoBadge label="UI SCAFFOLD ONLY" variant="demo" />
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-white">{title}</h1>
          <p className="mt-1 max-w-3xl text-sm text-[#a6b4ac]">{description}</p>
        </div>
        <button
          type="button"
          onClick={onBackOverview}
          className="inline-flex items-center gap-1.5 rounded-lg border border-[#94ad9e]/28 bg-[#101714] px-3 py-2 text-xs font-medium text-[#d5dfd9] hover:border-[#ff6a1a]/45 hover:text-white"
        >
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Back to Overview</span>
        </button>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="pyro-card p-5">
          <h2 className="text-sm font-semibold text-white">Planned Data &amp; Model Inputs</h2>
          <ul className="mt-3 space-y-2 text-sm text-[#b6c4bc]">
            {plannedInputs.map((item) => (
              <li key={item} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#ff6a1a]" aria-hidden="true" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="pyro-card p-5">
          <h2 className="text-sm font-semibold text-white">Planned Analytical Outputs</h2>
          <ul className="mt-3 space-y-2 text-sm text-[#b6c4bc]">
            {plannedOutputs.map((item) => (
              <li key={item} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#36b5c9]" aria-hidden="true" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      <div className="pyro-card pyro-card-accent flex items-start gap-3 p-4">
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-[#f5a623]/35 bg-[#f5a623]/14 text-[#ffd07a]">
          <Wrench className="h-4 w-4" aria-hidden="true" />
        </span>
        <div>
          <h3 className="text-sm font-semibold text-white">Integration Boundary (No Unvalidated Logic Active)</h3>
          <p className="mt-0.5 text-xs leading-relaxed text-[#a6b4ac]">{integrationNote}</p>
        </div>
      </div>
    </div>
  );
}
