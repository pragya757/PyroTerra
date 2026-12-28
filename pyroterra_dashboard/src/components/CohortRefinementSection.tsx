import { useEffect, useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, Download, FileSpreadsheet, ShieldCheck } from "lucide-react";
import { api } from "../services/apiClient";
import type { RefinementCohortSummary } from "../types/pyroterra";

const METRIC_OPTIONS = [
  { key: "dice", label: "Dice / F1" },
  { key: "iou", label: "IoU" },
  { key: "precision", label: "Precision" },
  { key: "recall", label: "Recall" },
  { key: "bf1_t1", label: "BF1 (1 px)" },
  { key: "bf1_t2", label: "BF1 (2 px)" },
  { key: "bf1_t3", label: "BF1 (3 px)" },
  { key: "fp_rate", label: "FPR" },
];

export function CohortRefinementSection() {
  const [data, setData] = useState<RefinementCohortSummary | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [scope, setScope] = useState<string>("OVERALL_4MODEL");
  const [statMetric, setStatMetric] = useState<string>("dice");
  const [sizeTier, setSizeTier] = useState<"Small" | "Medium" | "Large">("Small");

  useEffect(() => {
    api
      .getRefinementCohortExperiment()
      .then(setData)
      .catch((e) => setErr(e instanceof Error ? e.message : "Failed to load cohort experiment."));
  }, []);

  const activeTests = useMemo(() => {
    if (!data) return [];
    const list = scope === "OVERALL_4MODEL" ? data.paired_tests_overall : data.paired_tests_by_model[scope] ?? [];
    return list.filter((t) => t.metric === statMetric);
  }, [data, scope, statMetric]);

  const activeSelection = useMemo(() => data?.selection_decisions.find((s) => s.scope === scope) ?? null, [data, scope]);
  const tierRows = useMemo(() => data?.small_burn_analysis.filter((r) => r.size_tier === sizeTier) ?? [], [data, sizeTier]);

  if (err) {
    return (
      <div className="pyro-card p-6 text-center text-xs text-[#ffb0a8]">
        Full-cohort refinement experiment unavailable: {err}
      </div>
    );
  }
  if (!data) {
    return <div className="pyro-card p-6 text-center text-xs text-[#a6b4ac]">Loading full-cohort validation experiment…</div>;
  }

  return (
    <section className="space-y-5 border-t border-[#94ad9e]/25 pt-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="mb-1.5 flex flex-wrap items-center gap-2 text-[10px] font-semibold uppercase tracking-wider">
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/12 px-2.5 py-0.5 text-emerald-300">
              <ShieldCheck className="h-3 w-3" /> Full-Cohort Validation Experiment (Val Only)
            </span>
            <span className="rounded-full border border-[#ff6a1a]/45 bg-[#ff6a1a]/14 px-2.5 py-0.5 text-[#ffd2b5]">
              {data.protocol.total_sample_config_evals.toLocaleString()} Evaluations
            </span>
            <span className="rounded-full border border-[#94ad9e]/30 bg-white/5 px-2.5 py-0.5 text-[#c6d3cb]">
              Separate from Single-Sample Demo Above
            </span>
          </div>
          <h2 className="text-xl font-bold text-white">Full-Cohort Boundary Refinement Study (A1, A3, A5, A7 × 3 Seeds)</h2>
          <p className="mt-1 max-w-3xl text-xs text-[#a6b4ac]">
            Evaluates <strong>12 predefined configurations</strong> across <strong>{data.dataset.eligible_samples} eligible paired validation patches</strong>{" "}
            from <strong>{data.dataset.eligible_events} eligible events</strong> (out of <strong>94 total CaBuAr validation patches</strong> / 52 events;{" "}
            <strong>{data.dataset.excluded_samples} excluded patches</strong> across 17 events lack <code>pre_fire</code> imagery; 0 overlap with eligible events).{" "}
            Of the 35 eligible events, <strong>{data.dataset.observable_events} are flagged observable</strong> (1 low-observability event:{" "}
            <span className="font-mono text-[#c6d3cb]">49f0aa55-5bcd-41c2-9acd-8d50ff884db7</span>).{" "}
            <strong>Statistical tests use all n = {data.dataset.eligible_events} eligible events</strong>, including that 1 low-observability event.
            Reference masks were never accessed during refinement.
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {[
            ["config_summary.csv", "Configs CSV"],
            ["paired_statistical_tests.csv", "Stats CSV"],
            ["small_burn_analysis.csv", "Small-Burn CSV"],
            ["selection_decisions.csv", "Selection CSV"],
            ["experiment_summary.json", "Summary JSON"],
          ].map(([fname, lbl]) => (
            <a
              key={fname}
              href={api.refinementCohortArtifactUrl(fname)}
              download={fname}
              className="inline-flex items-center gap-1 rounded-lg border border-[#94ad9e]/28 bg-[#0b110e] px-2.5 py-1.5 text-[11px] text-[#d5dfd9] hover:border-[#ff6a1a]/55 hover:text-white"
            >
              <FileSpreadsheet className="h-3 w-3 text-[#ff8e47]" /> {lbl}
            </a>
          ))}
        </div>
      </div>

      {/* KPIs */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <div className="pyro-card p-3">
          <div className="text-[10px] uppercase text-[#8fa197]">Eligible Cohort (Val Only)</div>
          <div className="mt-1 font-mono text-xl font-bold text-white">{data.dataset.eligible_samples} / 94 patches</div>
          <div className="text-[10px] text-[#a6b4ac]">{data.dataset.eligible_events} eligible events ({data.dataset.observable_events} observable) · {data.dataset.excluded_samples} excl. (no pre-fire)</div>
        </div>
        <div className="pyro-card p-3">
          <div className="text-[10px] uppercase text-[#8fa197]">Size Tiers (Events)</div>
          <div className="mt-1 font-mono text-base font-bold text-white">
            S:{data.dataset.size_tier_event_counts.Small} · M:{data.dataset.size_tier_event_counts.Medium} · L:{data.dataset.size_tier_event_counts.Large}
          </div>
          <div className="text-[10px] text-[#a6b4ac]">&lt;100 / 100–1k / ≥1k ha</div>
        </div>
        <div className="pyro-card p-3">
          <div className="text-[10px] uppercase text-[#8fa197]">Indep. Verification</div>
          <div className="mt-1 font-mono text-xl font-bold text-emerald-300">{data.independent_verification.status}</div>
          <div className="text-[10px] text-[#a6b4ac]">max |Δ Dice| = {data.independent_verification.max_event_dice_recomp_diff.toExponential(1)}</div>
        </div>
        <div className="pyro-card p-3">
          <div className="text-[10px] uppercase text-[#8fa197]">Dashboard Repro</div>
          <div className="mt-1 font-mono text-xl font-bold text-emerald-300">
            {data.dashboard_reproduction_check.every((c) => c.exact_match) ? "EXACT" : "CHECK"}
          </div>
          <div className="text-[10px] text-[#a6b4ac]">{data.dashboard_reproduction_check.length} runs matched</div>
        </div>
        <div className="pyro-card p-3">
          <div className="text-[10px] uppercase text-[#8fa197]">Selected Config (Overall)</div>
          <div className="mt-1 font-mono text-sm font-bold text-[#ffd07a]">
            {data.selection_decisions.find((s) => s.scope === "OVERALL_4MODEL")?.selected_config ?? "—"}
          </div>
          <div className="text-[10px] text-[#a6b4ac]">Pre-registered rule</div>
        </div>
      </div>

      {/* Selection Rationale Banner */}
      {activeSelection && (
        <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/35 bg-amber-500/10 px-4 py-3 text-xs text-amber-100">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <div>
            <strong>Selection Decision ({scope}): {activeSelection.selected_config}</strong> — {activeSelection.rationale}
          </div>
        </div>
      )}

      {/* Overall Configuration Comparison Table */}
      <div className="pyro-card overflow-hidden">
        <div className="border-b border-[#94ad9e]/20 px-4 py-3">
          <h3 className="text-sm font-semibold text-white">Configuration-Wise Event-Level Performance (4-Model × 3-Seed Avg, 35 Val Events)</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#94ad9e]/18 bg-white/[0.02] text-[10px] uppercase tracking-wider text-[#8fa197]">
              <tr>
                <th className="px-4 py-2">Configuration</th>
                <th className="px-2.5 py-2 text-right">Dice</th>
                <th className="px-2.5 py-2 text-right">Δ Dice</th>
                <th className="px-2.5 py-2 text-right">IoU</th>
                <th className="px-2.5 py-2 text-right">Δ IoU</th>
                <th className="px-2.5 py-2 text-right">BF1 (1px)</th>
                <th className="px-2.5 py-2 text-right">BF1 (2px)</th>
                <th className="px-2.5 py-2 text-right">BF1 (3px)</th>
                <th className="px-2.5 py-2 text-right">Δ BF1@2</th>
                <th className="px-2.5 py-2 text-right">TP Lost/run</th>
                <th className="px-2.5 py-2 text-right">Small Lost</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#94ad9e]/10 font-mono">
              {data.overall_config_summary.map((r) => (
                <tr key={r.config_id} className={r.config_id === "A_baseline" ? "bg-sky-500/[0.06]" : "hover:bg-white/[0.03]"}>
                  <td className="px-4 py-2 font-sans text-white">
                    <span className="font-mono text-[10px] text-[#8fa197] mr-1.5">{r.config_id}</span>
                    {r.label}
                  </td>
                  <td className="px-2.5 py-2 text-right text-white">{r.event_dice.toFixed(4)}</td>
                  <td className={`px-2.5 py-2 text-right ${r.delta_dice > 0 ? "text-emerald-300" : r.delta_dice < 0 ? "text-rose-300" : "text-[#a6b4ac]"}`}>
                    {r.delta_dice >= 0 ? "+" : ""}{r.delta_dice.toFixed(4)}
                  </td>
                  <td className="px-2.5 py-2 text-right text-white">{r.event_iou.toFixed(4)}</td>
                  <td className={`px-2.5 py-2 text-right ${r.delta_iou > 0 ? "text-emerald-300" : r.delta_iou < 0 ? "text-rose-300" : "text-[#a6b4ac]"}`}>
                    {r.delta_iou >= 0 ? "+" : ""}{r.delta_iou.toFixed(4)}
                  </td>
                  <td className="px-2.5 py-2 text-right text-[#c6d3cb]">{r.event_bf1_t1.toFixed(4)}</td>
                  <td className="px-2.5 py-2 text-right text-white">{r.event_bf1_t2.toFixed(4)}</td>
                  <td className="px-2.5 py-2 text-right text-[#c6d3cb]">{r.event_bf1_t3.toFixed(4)}</td>
                  <td className={`px-2.5 py-2 text-right ${r.delta_bf1_t2 > 0 ? "text-emerald-300" : r.delta_bf1_t2 < 0 ? "text-rose-300" : "text-[#a6b4ac]"}`}>
                    {r.delta_bf1_t2 >= 0 ? "+" : ""}{r.delta_bf1_t2.toFixed(4)}
                  </td>
                  <td className="px-2.5 py-2 text-right text-[#ffd2b5]">{r.total_tp_removed_avg_per_run.toFixed(1)}</td>
                  <td className="px-2.5 py-2 text-right text-[#c6d3cb]">{r.total_small_ref_comps_lost.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Paired Statistical Tests */}
      <div className="pyro-card overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#94ad9e]/20 px-4 py-3">
          <div>
            <h3 className="text-sm font-semibold text-white">Paired Event-Level Wilcoxon + Holm-Bonferroni Tests (n = 35 eligible events)</h3>
            <p className="text-[11px] text-[#8fa197]">
              Uses all 35 eligible paired validation events (including 1 low-observability event, <span className="font-mono">49f0aa55-5bcd-41c2-9acd-8d50ff884db7</span>; 34 observable).{" "}
              {data.protocol.statistical_test}
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            <select value={scope} onChange={(e) => setScope(e.target.value)} className="h-7 rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 text-[11px] text-white">
              <option value="OVERALL_4MODEL">Overall (4 Models)</option>
              <option value="A1">A1 — Siamese U-Net</option>
              <option value="A3">A3 — Terrain FiLM</option>
              <option value="A5">A5 — WST-MTUNet</option>
              <option value="A7">A7 — WST-MTUNet Lite</option>
            </select>
            <select value={statMetric} onChange={(e) => setStatMetric(e.target.value)} className="h-7 rounded border border-[#94ad9e]/28 bg-[#090d0b] px-2 text-[11px] text-white">
              {METRIC_OPTIONS.map((m) => (
                <option key={m.key} value={m.key}>{m.label}</option>
              ))}
            </select>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="border-b border-[#94ad9e]/18 bg-white/[0.02] text-[10px] uppercase tracking-wider text-[#8fa197]">
              <tr>
                <th className="px-4 py-2">Config vs Baseline</th>
                <th className="px-2.5 py-2 text-right">Mean Δ</th>
                <th className="px-2.5 py-2 text-right">Median Δ</th>
                <th className="px-2.5 py-2 text-right">95% Boot CI</th>
                <th className="px-2.5 py-2 text-right">p_raw</th>
                <th className="px-2.5 py-2 text-right">p_holm</th>
                <th className="px-2.5 py-2 text-right">r_rb</th>
                <th className="px-2.5 py-2 text-right">W / L / T</th>
                <th className="px-3 py-2">Sig (0.05)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#94ad9e]/10">
              {activeTests.map((t) => (
                <tr key={`${t.scope}-${t.config_id}-${t.metric}`} className="hover:bg-white/[0.03]">
                  <td className="px-4 py-2 text-white">{t.config_id}</td>
                  <td className={`px-2.5 py-2 text-right ${t.mean_diff > 0 ? "text-emerald-300" : t.mean_diff < 0 ? "text-rose-300" : "text-[#a6b4ac]"}`}>
                    {t.mean_diff >= 0 ? "+" : ""}{t.mean_diff.toFixed(4)}
                  </td>
                  <td className="px-2.5 py-2 text-right text-[#c6d3cb]">{t.median_diff >= 0 ? "+" : ""}{t.median_diff.toFixed(4)}</td>
                  <td className="px-2.5 py-2 text-right text-[#c6d3cb]">[{t.ci_lo >= 0 ? "+" : ""}{t.ci_lo.toFixed(4)}, {t.ci_hi >= 0 ? "+" : ""}{t.ci_hi.toFixed(4)}]</td>
                  <td className="px-2.5 py-2 text-right text-[#c6d3cb]">{t.p_raw.toFixed(4)}</td>
                  <td className="px-2.5 py-2 text-right font-semibold text-white">{t.p_holm.toFixed(4)}</td>
                  <td className="px-2.5 py-2 text-right text-[#c6d3cb]">{t.r_rb >= 0 ? "+" : ""}{t.r_rb.toFixed(3)}</td>
                  <td className="px-2.5 py-2 text-right text-[#c6d3cb]">{t.w} / {t.l} / {t.t}</td>
                  <td className="px-3 py-2 font-sans">
                    {t.significant_holm_005 ? (
                      <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${t.mean_diff > 0 ? "bg-emerald-500/20 text-emerald-300" : "bg-rose-500/20 text-rose-300"}`}>
                        {t.mean_diff > 0 ? "SIG+ *" : "SIG− *"}
                      </span>
                    ) : (
                      <span className="rounded-full bg-white/5 px-2 py-0.5 text-[10px] text-[#a6b4ac]">NS</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Small / Medium / Large Safety Analysis */}
      <div className="pyro-card overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#94ad9e]/20 px-4 py-3">
          <div>
            <h3 className="text-sm font-semibold text-white">Small-Burn-Region Safety Audit ({sizeTier}: {data.dataset.size_tier_thresholds[sizeTier]})</h3>
            <p className="text-[11px] text-[#8fa197]">Thresholds locked before viewing results. Tracks genuine TP pixels removed &amp; small reference regions (&lt;{data.dataset.small_ref_comp_max_px} px) completely lost.</p>
          </div>
          <div className="flex gap-1 rounded-lg border border-[#94ad9e]/25 bg-[#090d0b] p-0.5 text-[11px]">
            {(["Small", "Medium", "Large"] as const).map((tier) => (
              <button
                key={tier}
                type="button"
                onClick={() => setSizeTier(tier)}
                className={`rounded px-2.5 py-1 ${sizeTier === tier ? "bg-[#ff6a1a]/25 text-[#ffd2b5]" : "text-[#8fa197]"}`}
              >
                {tier} ({data.dataset.size_tier_event_counts[tier]})
              </button>
            ))}
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="border-b border-[#94ad9e]/18 bg-white/[0.02] text-[10px] uppercase tracking-wider text-[#8fa197]">
              <tr>
                <th className="px-4 py-2">Config</th>
                <th className="px-2.5 py-2 text-right">Δ Dice</th>
                <th className="px-2.5 py-2 text-right">Δ IoU</th>
                <th className="px-2.5 py-2 text-right">Δ Prec</th>
                <th className="px-2.5 py-2 text-right">Δ Rec</th>
                <th className="px-2.5 py-2 text-right">Δ BF1@2</th>
                <th className="px-2.5 py-2 text-right">TP Lost (%)</th>
                <th className="px-2.5 py-2 text-right">FN Δ (px)</th>
                <th className="px-2.5 py-2 text-right">Small Reg. Lost</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#94ad9e]/10">
              {tierRows.map((r) => (
                <tr key={`${r.size_tier}-${r.config_id}`} className="hover:bg-white/[0.03]">
                  <td className="px-4 py-2 text-white">{r.config_id}</td>
                  <td className={`px-2.5 py-2 text-right ${r.mean_delta_dice > 0 ? "text-emerald-300" : r.mean_delta_dice < 0 ? "text-rose-300" : "text-[#a6b4ac]"}`}>{r.mean_delta_dice >= 0 ? "+" : ""}{r.mean_delta_dice.toFixed(4)}</td>
                  <td className={`px-2.5 py-2 text-right ${r.mean_delta_iou > 0 ? "text-emerald-300" : r.mean_delta_iou < 0 ? "text-rose-300" : "text-[#a6b4ac]"}`}>{r.mean_delta_iou >= 0 ? "+" : ""}{r.mean_delta_iou.toFixed(4)}</td>
                  <td className="px-2.5 py-2 text-right text-[#c6d3cb]">{r.mean_delta_precision >= 0 ? "+" : ""}{r.mean_delta_precision.toFixed(4)}</td>
                  <td className="px-2.5 py-2 text-right text-[#c6d3cb]">{r.mean_delta_recall >= 0 ? "+" : ""}{r.mean_delta_recall.toFixed(4)}</td>
                  <td className={`px-2.5 py-2 text-right ${r.mean_delta_bf1_t2 > 0 ? "text-emerald-300" : r.mean_delta_bf1_t2 < 0 ? "text-rose-300" : "text-[#a6b4ac]"}`}>{r.mean_delta_bf1_t2 >= 0 ? "+" : ""}{r.mean_delta_bf1_t2.toFixed(4)}</td>
                  <td className="px-2.5 py-2 text-right text-[#ffd2b5]">{r.tp_removed_pct_of_orig_tp.toFixed(3)}%</td>
                  <td className="px-2.5 py-2 text-right text-[#c6d3cb]">{r.fn_delta_px_total >= 0 ? "+" : ""}{r.fn_delta_px_total.toLocaleString()}</td>
                  <td className="px-2.5 py-2 text-right text-[#c6d3cb]">{r.small_ref_comps_lost_total} / {r.small_ref_comps_detected_total}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Figures */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {Object.entries(data.figures).map(([k, fname]) => (
          <div key={k} className="pyro-card overflow-hidden p-3">
            <div className="mb-2 flex items-center justify-between text-[11px]">
              <span className="font-mono text-[#c6d3cb]">{fname}</span>
              <a href={api.refinementCohortArtifactUrl(fname)} download={fname} className="inline-flex items-center gap-1 text-[#ff9f66] hover:text-[#ffd2b5]">
                <Download className="h-3 w-3" /> PNG
              </a>
            </div>
            <img src={api.refinementCohortArtifactUrl(fname)} alt={fname} className="w-full rounded-lg border border-white/10 bg-[#0a0f0c]" />
          </div>
        ))}
      </div>

      <div className="flex items-center gap-2 text-[11px] text-[#8fa197]">
        <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
        Verified from saved CSVs ({data.independent_verification.sample_rows_verified.toLocaleString()} sample rows, device={data.device}, runtime={data.total_runtime_sec}s).
      </div>
    </section>
  );
}
