import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  FlaskConical,
  Search,
  ShieldCheck,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { api } from "../services/apiClient";
import type { BenchmarkSummaryResponse } from "../types/pyroterra";

const METRIC_LABELS: Record<string, string> = {
  pr_auc: "PR-AUC",
  dice: "Dice / F1",
  iou: "IoU",
  precision: "Precision",
  recall: "Recall",
  fp_rate: "FPR",
};

const MODEL_IDS = ["A1", "A3", "A5", "A7"] as const;

export function BenchmarkingPage() {
  const [data, setData] = useState<BenchmarkSummaryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [mode, setMode] = useState<"pooled" | "macro_obs">("pooled");
  const [statMetric, setStatMetric] = useState<string>("pr_auc");
  const [eventQuery, setEventQuery] = useState("");
  const [eventMetric, setEventMetric] = useState<"pr_auc" | "dice" | "iou">("pr_auc");
  const [obsOnly, setObsOnly] = useState(true);

  useEffect(() => {
    api
      .getCabuarValBenchmark()
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load benchmark summary."));
  }, []);

  const barData = useMemo(() => {
    if (!data) return [];
    return data.models_summary.map((m) => ({
      name: `${m.id} ${m.name}`,
      "PR-AUC": Number((mode === "pooled" ? m.pooled_pr_auc_mean : m.macro_obs_pr_auc_mean).toFixed(4)),
      "Dice / F1": Number((mode === "pooled" ? m.pooled_dice_mean : m.macro_obs_dice_mean).toFixed(4)),
      IoU: Number((mode === "pooled" ? m.pooled_iou_mean : m.macro_obs_iou_mean).toFixed(4)),
      Precision: Number((mode === "pooled" ? m.pooled_precision_mean : m.macro_obs_precision_mean).toFixed(4)),
      Recall: Number((mode === "pooled" ? m.pooled_recall_mean : m.macro_obs_recall_mean).toFixed(4)),
    }));
  }, [data, mode]);

  const prScatter = useMemo(() => {
    if (!data) return [];
    return data.models_summary.map((m) => ({
      id: m.id,
      name: m.label,
      recall: Number((mode === "pooled" ? m.pooled_recall_mean : m.macro_obs_recall_mean).toFixed(4)),
      precision: Number((mode === "pooled" ? m.pooled_precision_mean : m.macro_obs_precision_mean).toFixed(4)),
      paramsM: Number((m.params / 1e6).toFixed(2)),
      color: m.color,
    }));
  }, [data, mode]);

  const filteredTests = useMemo(() => {
    if (!data) return [];
    return data.paired_tests.filter((t) => t.metric === statMetric);
  }, [data, statMetric]);

  const filteredEvents = useMemo(() => {
    if (!data) return [];
    const q = eventQuery.trim().toLowerCase();
    return data.per_event
      .filter((ev) => (!obsOnly || ev.observable) && (!q || ev.event_id.toLowerCase().includes(q)))
      .sort((a, b) => (b.valid_pos_px || 0) - (a.valid_pos_px || 0));
  }, [data, eventQuery, obsOnly]);

  if (error) {
    return (
      <div className="pyro-card space-y-2 p-8 text-center">
        <p className="text-base font-semibold text-white">Benchmark data unavailable</p>
        <p className="text-xs text-[#ffb0a8]">{error}</p>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="pyro-card flex items-center justify-center gap-3 p-12 text-sm text-[#b6c4bc]">
        <FlaskConical className="h-4 w-4 animate-pulse text-[#ff8e47]" /> Loading CaBuAr Harmonized V1 validation-cohort benchmark…
      </div>
    );
  }

  const c = data.dataset.cohort;

  return (
    <div className="pyro-fade-in space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="mb-2 flex flex-wrap items-center gap-2 text-[11px] font-semibold uppercase tracking-wider">
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/12 px-2.5 py-0.5 text-emerald-300">
              <ShieldCheck className="h-3.5 w-3.5" /> Validation Split Only
            </span>
            <span className="rounded-full border border-[#ff6a1a]/45 bg-[#ff6a1a]/14 px-2.5 py-0.5 text-[#ffd2b5]">
              Locked Test Untouched
            </span>
            <span className="rounded-full border border-[#94ad9e]/30 bg-white/5 px-2.5 py-0.5 text-[#b6c4bc]">
              {data.device.toUpperCase()} · {data.total_runtime_sec.toFixed(1)}s
            </span>
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-white">CaBuAr Harmonized V1 — Validation Cohort Benchmark</h1>
          <p className="mt-1 max-w-3xl text-sm text-[#a6b4ac]">
            Controlled evaluation of <strong>A1 (Siamese U-Net)</strong>, <strong>A3 (Terrain FiLM)</strong>,{" "}
            <strong>A5 (WST-MTUNet)</strong>, and <strong>A7 (WST-MTUNet Lite)</strong> across all 3 frozen seeds (42, 123, 2024)
            using exact frozen checkpoints, thresholds, normalization, and NB27 paired statistical protocol.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          {[
            { name: "model_ranking.csv", label: "Ranking CSV" },
            { name: "per_seed_metrics.csv", label: "Per-Seed CSV" },
            { name: "per_event_metrics.csv", label: "Per-Event CSV" },
            { name: "paired_statistical_tests.csv", label: "Stats CSV" },
            { name: "benchmark_summary.json", label: "Summary JSON" },
          ].map((f) => (
            <a
              key={f.name}
              href={api.benchmarkArtifactUrl(f.name)}
              download={f.name}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#94ad9e]/30 bg-[#0b110e] px-3 py-1.5 text-xs font-medium text-[#d5dfd9] hover:border-[#ff6a1a]/60 hover:text-white"
            >
              <FileSpreadsheet className="h-3.5 w-3.5 text-[#ff8e47]" /> {f.label}
            </a>
          ))}
        </div>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <div className="pyro-card p-4">
          <div className="text-[11px] text-[#8fa197]">Eligible Val Samples</div>
          <div className="mt-1 font-mono text-2xl font-bold text-white">{c.eligible_paired_terrain_samples}</div>
          <div className="text-[11px] text-[#a6b4ac]">{c.excluded_samples_count} excluded (missing pre-fire)</div>
        </div>
        <div className="pyro-card p-4">
          <div className="text-[11px] text-[#8fa197]">Unique Val Events</div>
          <div className="mt-1 font-mono text-2xl font-bold text-white">{c.eligible_events}</div>
          <div className="text-[11px] text-[#a6b4ac]">{data.dataset.observable_events} observable (paired stats)</div>
        </div>
        <div className="pyro-card p-4">
          <div className="text-[11px] text-[#8fa197]">Evaluated Valid Pixels</div>
          <div className="mt-1 font-mono text-2xl font-bold text-white">{(data.dataset.valid_pixels_total / 1e6).toFixed(2)}M</div>
          <div className="text-[11px] text-[#a6b4ac]">{data.dataset.burned_prevalence_pct.toFixed(2)}% burned prevalence</div>
        </div>
        <div className="pyro-card p-4">
          <div className="text-[11px] text-[#8fa197]">Frozen Checkpoints Run</div>
          <div className="mt-1 font-mono text-2xl font-bold text-emerald-300">{data.parity_checks.length} / 12</div>
          <div className="text-[11px] text-[#a6b4ac]">{data.failed_jobs.length} failed jobs</div>
        </div>
        <div className="pyro-card p-4">
          <div className="text-[11px] text-[#8fa197]">Parity vs Saved JSONs</div>
          <div className="mt-1 font-mono text-2xl font-bold text-emerald-300">
            {data.parity_checks.every((p) => p.status === "PASS") ? "PASS" : "CHECK"}
          </div>
          <div className="text-[11px] text-[#a6b4ac]">All |Δ| &lt; 5×10⁻⁴</div>
        </div>
      </div>

      {/* Scientific Note */}
      <div className="flex items-start gap-3 rounded-xl border border-amber-500/35 bg-amber-500/10 px-4 py-3 text-xs text-amber-100">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
        <div className="space-y-1">
          <p className="font-semibold text-amber-200">Statistical Interpretation &amp; Primary Metric Policy</p>
          <p>{data.scientific_conclusion.note}</p>
          <p className="text-amber-200/80">{data.scientific_conclusion.primary_metric_note}</p>
        </div>
      </div>

      {/* Model Ranking Table */}
      <div className="pyro-card overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#94ad9e]/20 px-4 py-3">
          <h2 className="text-sm font-semibold text-white">Model Ranking Table (3-Seed Mean ± Std · Frozen Validation τ*)</h2>
          <span className="text-[11px] text-[#8fa197]">Core-4 avg rank = mean(Pooled PR-AUC, Macro Obs PR-AUC, Pooled Dice, Pooled IoU)</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#94ad9e]/18 bg-white/[0.02] text-[11px] uppercase tracking-wider text-[#8fa197]">
              <tr>
                <th className="px-4 py-2.5">Model</th>
                <th className="px-3 py-2.5">Params</th>
                <th className="px-3 py-2.5">τ* (42/123/2024)</th>
                <th className="px-3 py-2.5">Pooled PR-AUC</th>
                <th className="px-3 py-2.5">Macro Obs PR-AUC (95% CI)</th>
                <th className="px-3 py-2.5">Pooled Dice/F1</th>
                <th className="px-3 py-2.5">Pooled IoU</th>
                <th className="px-3 py-2.5">Precision</th>
                <th className="px-3 py-2.5">Recall</th>
                <th className="px-3 py-2.5">FPR</th>
                <th className="px-3 py-2.5 text-right">Avg Rank</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#94ad9e]/12 font-mono">
              {data.model_ranking.map((r) => {
                const m = data.models_summary.find((x) => x.id === r.id)!;
                const taus = [m.thresholds["42"], m.thresholds["123"], m.thresholds["2024"]].map((v) => v?.toFixed(2)).join(", ");
                return (
                  <tr key={r.id} className="hover:bg-white/[0.03]">
                    <td className="px-4 py-2.5 font-sans">
                      <span className="inline-flex items-center gap-2 font-semibold text-white">
                        <span className="h-2.5 w-2.5 rounded-full" style={{ background: m.color }} />
                        {m.label}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 text-[#c6d3cb]">{(m.params / 1e6).toFixed(2)}M</td>
                    <td className="px-3 py-2.5 text-[#ffd2b5]">{taus}</td>
                    <td className="px-3 py-2.5 text-white">{m.pooled_pr_auc_mean.toFixed(4)} <span className="text-[#8fa197]">±{m.pooled_pr_auc_std.toFixed(4)}</span></td>
                    <td className="px-3 py-2.5 text-white">
                      {m.macro_obs_pr_auc_mean.toFixed(4)} <span className="text-[#8fa197]">[{m.macro_obs_pr_auc_ci_lo.toFixed(3)}, {m.macro_obs_pr_auc_ci_hi.toFixed(3)}]</span>
                    </td>
                    <td className="px-3 py-2.5 text-white">{m.pooled_dice_mean.toFixed(4)} <span className="text-[#8fa197]">±{m.pooled_dice_std.toFixed(4)}</span></td>
                    <td className="px-3 py-2.5 text-white">{m.pooled_iou_mean.toFixed(4)} <span className="text-[#8fa197]">±{m.pooled_iou_std.toFixed(4)}</span></td>
                    <td className="px-3 py-2.5 text-[#c6d3cb]">{m.pooled_precision_mean.toFixed(4)}</td>
                    <td className="px-3 py-2.5 text-[#c6d3cb]">{m.pooled_recall_mean.toFixed(4)}</td>
                    <td className="px-3 py-2.5 text-[#c6d3cb]">{(m.pooled_fp_rate_mean * 100).toFixed(3)}%</td>
                    <td className="px-3 py-2.5 text-right font-bold text-[#ffd07a]">{r.avg_rank_core4.toFixed(2)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Interactive Recharts Section */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="pyro-card space-y-3 p-4 xl:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="inline-flex items-center gap-1.5 text-sm font-semibold text-white">
              <BarChart3 className="h-4 w-4 text-[#ff8e47]" /> Comparative Metrics Chart
            </h2>
            <div className="flex rounded-lg border border-[#94ad9e]/25 bg-[#090d0b] p-0.5 text-xs">
              <button
                type="button"
                onClick={() => setMode("pooled")}
                className={`rounded-md px-2.5 py-1 ${mode === "pooled" ? "bg-[#ff6a1a]/25 text-[#ffd2b5]" : "text-[#8fa197]"}`}
              >
                Pooled (63 samples)
              </button>
              <button
                type="button"
                onClick={() => setMode("macro_obs")}
                className={`rounded-md px-2.5 py-1 ${mode === "macro_obs" ? "bg-[#ff6a1a]/25 text-[#ffd2b5]" : "text-[#8fa197]"}`}
              >
                Event-Macro (34 obs)
              </button>
            </div>
          </div>
          <div className="h-[320px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#24332a" />
                <XAxis dataKey="name" tick={{ fill: "#c6d3cb", fontSize: 11 }} />
                <YAxis domain={[0.62, 0.92]} tick={{ fill: "#c6d3cb", fontSize: 11 }} />
                <Tooltip contentStyle={{ background: "#0b110e", border: "1px solid #304137", borderRadius: 8, fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="PR-AUC" fill="#38bdf8" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Dice / F1" fill="#ff6a1a" radius={[3, 3, 0, 0]} />
                <Bar dataKey="IoU" fill="#22c55e" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Precision" fill="#a78bfa" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Recall" fill="#facc15" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="pyro-card space-y-3 p-4 xl:col-span-5">
          <h2 className="text-sm font-semibold text-white">Precision–Recall Trade-Off ({mode === "pooled" ? "Pooled" : "Event-Macro"})</h2>
          <p className="text-[11px] text-[#8fa197]">Bubble size reflects trainable parameters (8.90M – 15.37M).</p>
          <div className="h-[296px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 18, bottom: 16, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#24332a" />
                <XAxis type="number" dataKey="recall" name="Recall" domain={[mode === "pooled" ? 0.82 : 0.68, mode === "pooled" ? 0.88 : 0.82]} tick={{ fill: "#c6d3cb", fontSize: 11 }} label={{ value: "Recall", position: "bottom", fill: "#a6b4ac", fontSize: 11 }} />
                <YAxis type="number" dataKey="precision" name="Precision" domain={[mode === "pooled" ? 0.8 : 0.72, mode === "pooled" ? 0.865 : 0.86]} tick={{ fill: "#c6d3cb", fontSize: 11 }} />
                <ZAxis type="number" dataKey="paramsM" range={[120, 360]} name="Params (M)" />
                <Tooltip
                  cursor={{ strokeDasharray: "3 3" }}
                  contentStyle={{ background: "#0b110e", border: "1px solid #304137", borderRadius: 8, fontSize: 12 }}
                  formatter={(v, n) => [typeof v === "number" ? v.toFixed(4) : v, n]}
                />
                <Scatter name="Models" data={prScatter} fill="#ff6a1a" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <div className="flex flex-wrap gap-3 text-[11px] text-[#c6d3cb]">
            {prScatter.map((p) => (
              <span key={p.id} className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: p.color }} />
                {p.id}: P={p.precision.toFixed(3)}, R={p.recall.toFixed(3)} ({p.paramsM}M)
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* Paired Statistical Tests */}
      <div className="pyro-card overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#94ad9e]/20 px-4 py-3">
          <div>
            <h2 className="text-sm font-semibold text-white">Paired Event-Level Statistical Tests (34 Observable Val Events)</h2>
            <p className="text-[11px] text-[#8fa197]">{data.provenance.statistical_protocol}</p>
          </div>
          <div className="flex flex-wrap gap-1">
            {Object.entries(METRIC_LABELS).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setStatMetric(k)}
                className={`rounded-md border px-2.5 py-1 text-[11px] font-medium ${
                  statMetric === k
                    ? "border-[#ff6a1a]/55 bg-[#ff6a1a]/20 text-[#ffd2b5]"
                    : "border-[#94ad9e]/22 bg-[#090d0b] text-[#a6b4ac] hover:text-white"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#94ad9e]/18 bg-white/[0.02] text-[11px] uppercase tracking-wider text-[#8fa197]">
              <tr>
                <th className="px-4 py-2.5">Contrast</th>
                <th className="px-3 py-2.5">Mean Δ (LHS − RHS)</th>
                <th className="px-3 py-2.5">95% Boot CI</th>
                <th className="px-3 py-2.5">p_raw</th>
                <th className="px-3 py-2.5">p_holm</th>
                <th className="px-3 py-2.5">Effect r</th>
                <th className="px-3 py-2.5">W / L / T</th>
                <th className="px-3 py-2.5">Decision (α=0.05)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#94ad9e]/12 font-mono">
              {filteredTests.map((t) => (
                <tr key={`${t.contrast}-${t.metric}`} className="hover:bg-white/[0.03]">
                  <td className="px-4 py-2.5 font-sans">
                    <div className="font-semibold text-white">{t.contrast}</div>
                    <div className="text-[10px] text-[#8fa197]">{t.description}</div>
                  </td>
                  <td className="px-3 py-2.5 text-white">{t.mean_diff >= 0 ? "+" : ""}{t.mean_diff.toFixed(4)}</td>
                  <td className="px-3 py-2.5 text-[#c6d3cb]">[{t.ci_lo >= 0 ? "+" : ""}{t.ci_lo.toFixed(4)}, {t.ci_hi >= 0 ? "+" : ""}{t.ci_hi.toFixed(4)}]</td>
                  <td className="px-3 py-2.5 text-[#c6d3cb]">{t.p_raw.toFixed(4)}</td>
                  <td className="px-3 py-2.5 font-semibold text-white">{t.p_holm.toFixed(4)}</td>
                  <td className="px-3 py-2.5 text-[#c6d3cb]">{t.r_rb >= 0 ? "+" : ""}{t.r_rb.toFixed(3)}</td>
                  <td className="px-3 py-2.5 text-[#c6d3cb]">{t.w} / {t.l} / {t.t}</td>
                  <td className="px-3 py-2.5 font-sans">
                    {t.significant_holm_005 ? (
                      <span className="rounded-full border border-emerald-500/45 bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">SIG*</span>
                    ) : (
                      <span className="rounded-full border border-[#94ad9e]/25 bg-white/5 px-2 py-0.5 text-[10px] font-medium text-[#a6b4ac]">NS</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Per-Event Table */}
      <div className="pyro-card overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#94ad9e]/20 px-4 py-3">
          <h2 className="text-sm font-semibold text-white">Per-Event Validation Performance ({filteredEvents.length} events shown)</h2>
          <div className="flex flex-wrap items-center gap-2">
            <label className="inline-flex items-center gap-1.5 text-[11px] text-[#c6d3cb]">
              <input type="checkbox" checked={obsOnly} onChange={(e) => setObsOnly(e.target.checked)} className="accent-[#ff6a1a]" />
              Observable only ({data.dataset.observable_events})
            </label>
            <select
              value={eventMetric}
              onChange={(e) => setEventMetric(e.target.value as "pr_auc" | "dice" | "iou")}
              className="h-8 rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] px-2 text-xs text-white"
            >
              <option value="pr_auc">PR-AUC</option>
              <option value="dice">Dice / F1</option>
              <option value="iou">IoU</option>
            </select>
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-[#8fa197]" />
              <input
                value={eventQuery}
                onChange={(e) => setEventQuery(e.target.value)}
                placeholder="Filter event ID…"
                className="h-8 w-44 rounded-lg border border-[#94ad9e]/28 bg-[#090d0b] pl-8 pr-2 text-xs text-white placeholder:text-[#6f8177]"
              />
            </div>
          </div>
        </div>
        <div className="max-h-[420px] overflow-auto">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 border-b border-[#94ad9e]/18 bg-[#0b110e] text-[11px] uppercase tracking-wider text-[#8fa197]">
              <tr>
                <th className="px-4 py-2">Event ID</th>
                <th className="px-3 py-2">Tier</th>
                <th className="px-3 py-2">Burned px</th>
                <th className="px-3 py-2">dNBR d</th>
                {MODEL_IDS.map((m) => (
                  <th key={m} className="px-3 py-2 text-right">{m} {METRIC_LABELS[eventMetric]}</th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-[#94ad9e]/10 font-mono">
              {filteredEvents.map((ev) => (
                <tr key={ev.event_id} className="hover:bg-white/[0.03]">
                  <td className="px-4 py-2 text-[#d5dfd9]">{ev.event_id.slice(0, 13)}…</td>
                  <td className="px-3 py-2 font-sans">
                    {ev.observable ? (
                      <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-300">OBS</span>
                    ) : (
                      <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-300">LOW-SEP</span>
                    )}
                  </td>
                  <td className="px-3 py-2 text-[#c6d3cb]">{ev.valid_pos_px.toLocaleString()}</td>
                  <td className="px-3 py-2 text-[#c6d3cb]">{ev.dnbr_cohen_d !== null ? ev.dnbr_cohen_d.toFixed(3) : "—"}</td>
                  {MODEL_IDS.map((m) => {
                    const v = ev.models[m]?.[eventMetric];
                    return (
                      <td key={m} className="px-3 py-2 text-right text-white">
                        {v !== null && v !== undefined ? v.toFixed(4) : "—"}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Generated Static Figures Gallery */}
      <div className="space-y-3">
        <h2 className="text-sm font-semibold text-white">Generated Comparative Figures (High-DPI PNG)</h2>
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {Object.entries(data.figures).map(([key, fname]) => (
            <div key={key} className="pyro-card overflow-hidden p-3">
              <div className="mb-2 flex items-center justify-between text-xs">
                <span className="font-mono text-[#c6d3cb]">{fname}</span>
                <a
                  href={api.benchmarkArtifactUrl(fname)}
                  download={fname}
                  className="inline-flex items-center gap-1 text-[#ff9f66] hover:text-[#ffd2b5]"
                >
                  <Download className="h-3.5 w-3.5" /> PNG
                </a>
              </div>
              <img src={api.benchmarkArtifactUrl(fname)} alt={fname} className="w-full rounded-lg border border-white/10 bg-[#0a0f0c]" />
            </div>
          ))}
        </div>
      </div>

      {/* Verification Parity & Excluded Samples */}
      <div className="pyro-card space-y-3 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="inline-flex items-center gap-1.5 text-sm font-semibold text-white">
            <CheckCircle2 className="h-4 w-4 text-emerald-400" /> Checkpoint Provenance &amp; Independent Parity Audit (12 / 12)
          </h2>
          <a
            href={api.benchmarkArtifactUrl("excluded_samples.csv")}
            download="excluded_samples.csv"
            className="text-xs text-[#ff9f66] hover:text-[#ffd2b5]"
          >
            Download 31 excluded rows CSV
          </a>
        </div>
        <p className="text-xs text-[#a6b4ac]">{c.excluded_reason_summary} Failed inference jobs: <strong>{data.failed_jobs.length}</strong>.</p>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-[11px] font-mono">
            <thead className="border-b border-[#94ad9e]/18 text-[#8fa197]">
              <tr>
                <th className="px-2 py-1.5">Model / Seed</th>
                <th className="px-2 py-1.5">SHA-256</th>
                <th className="px-2 py-1.5">Saved pAP</th>
                <th className="px-2 py-1.5">Recomp pAP</th>
                <th className="px-2 py-1.5">|Δ pAP|</th>
                <th className="px-2 py-1.5">Saved Dice</th>
                <th className="px-2 py-1.5">Recomp Dice</th>
                <th className="px-2 py-1.5">NB27 Max |Δ|</th>
                <th className="px-2 py-1.5">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#94ad9e]/10 text-[#d5dfd9]">
              {data.parity_checks.map((p) => (
                <tr key={`${p.id}-${p.seed}`}>
                  <td className="px-2 py-1.5 font-sans font-medium text-white">{p.id} · Seed {p.seed}</td>
                  <td className="px-2 py-1.5">{p.checkpoint_sha256_prefix}…</td>
                  <td className="px-2 py-1.5">{p.saved_pooled_pr_auc.toFixed(6)}</td>
                  <td className="px-2 py-1.5">{p.recomp_pooled_pr_auc.toFixed(6)}</td>
                  <td className="px-2 py-1.5 text-emerald-300">{p.abs_diff_pooled_pr_auc.toExponential(1)}</td>
                  <td className="px-2 py-1.5">{p.saved_pooled_dice.toFixed(6)}</td>
                  <td className="px-2 py-1.5">{p.recomp_pooled_dice.toFixed(6)}</td>
                  <td className="px-2 py-1.5 text-emerald-300">{p.nb27_max_event_pr_auc_diff !== null ? p.nb27_max_event_pr_auc_diff.toExponential(1) : "—"}</td>
                  <td className="px-2 py-1.5 font-sans text-emerald-300">{p.status}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
