import type { EvasionStrategy, HardeningAudit } from "@/lib/types";

const LABELS: Record<EvasionStrategy, string> = {
  structuring: "Structuring",
  identity_rotation: "Identity rotation",
  slow_ramp: "Slow ramp",
};

const pct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;
const heading = "text-xs font-medium uppercase tracking-wide mb-2";

type Interval = { ci95_low: number; ci95_high: number };

function rankingVerdict(roc: Interval, pr: Interval): string {
  const clear = (d: Interval) => d.ci95_low > 0 || d.ci95_high < 0;
  if (clear(roc) && clear(pr)) return "Both intervals exclude zero.";
  if (!clear(roc) && !clear(pr)) return "Neither is established to differ from zero.";
  return `Only the ${clear(roc) ? "ROC-AUC" : "PR-AUC"} interval excludes zero.`;
}

/**
 * What the headline chart leaves out. A recall bar going from red back to blue is a claim
 * with two open questions attached — what did it cost, and would it hold against an attack
 * it never trained on — plus a third about the decision layer's savings. This panel puts
 * the measured answers next to the claim instead of in a JSON file nobody opens.
 *
 * Deliberately neutral in colour: the point is the numbers, and tinting a worse figure
 * red or a better one green would editorialise a result the reader should judge.
 */
export function HardeningAuditPanel({ audit }: { audit: HardeningAudit }) {
  const { baseline, hardened } = audit.clean_traffic;
  const mismatched = audit.clean_traffic.hardened_at_baseline_thresholds;
  const rank = audit.ranking_diff_hardened_minus_baseline;
  const oos = audit.decision_layer_out_of_sample;
  const shipped = oos.bootstrap;
  const transfer = audit.leave_one_strategy_out?.mean;

  const rows: { label: string; b: string; h: string; note?: string }[] = [
    { label: "ROC-AUC", b: baseline.roc_auc.toFixed(4), h: hardened.roc_auc.toFixed(4), note: "ranking quality, threshold-free" },
    { label: "PR-AUC", b: baseline.pr_auc.toFixed(4), h: hardened.pr_auc.toFixed(4) },
    { label: "Legitimate blocked", b: pct(baseline.legit_blocked_rate, 2), h: pct(hardened.legit_blocked_rate, 2) },
    { label: "Legitimate flagged (review or block)", b: pct(baseline.legit_flagged_rate, 2), h: pct(hardened.legit_flagged_rate, 2) },
    { label: "Fraud blocked", b: pct(baseline.fraud_blocked_recall), h: pct(hardened.fraud_blocked_recall) },
    {
      label: "Analyst load per 1,000 transactions",
      b: baseline.analyst_load_per_1000.toFixed(0),
      h: hardened.analyst_load_per_1000.toFixed(0),
    },
    {
      label: "Total cost at its own thresholds",
      b: baseline.cost_at_block.toLocaleString("en-US", { maximumFractionDigits: 0 }),
      h: hardened.cost_at_block.toLocaleString("en-US", { maximumFractionDigits: 0 }),
    },
  ];

  return (
    <section className="px-6 py-5 flex flex-col gap-7 border-t" style={{ borderColor: "var(--border)" }}>
      <div>
        <h2 className="text-[15px] font-semibold tracking-tight">What the headline doesn&apos;t show</h2>
        <p className="text-sm mt-1 max-w-[72ch]" style={{ color: "var(--text-secondary)" }}>
          The chart above is a recall number. Three questions it leaves open, measured by{" "}
          <span className="mono-figure">scripts/audit_hardening.py</span>.
        </p>
      </div>

      <div>
        <h3 className={heading} style={{ color: "var(--text-tertiary)" }}>
          1 · What hardening costs on normal traffic
        </h3>
        <div className="overflow-x-auto rounded-lg border" style={{ borderColor: "var(--border)" }}>
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-[11px] uppercase tracking-wide" style={{ color: "var(--text-tertiary)", background: "var(--surface-raised)" }}>
                <th className="font-medium px-4 py-2">Clean held-out traffic</th>
                <th className="font-medium px-3 py-2 text-right">Baseline</th>
                <th className="font-medium px-3 py-2 text-right">Hardened</th>
              </tr>
            </thead>
            <tbody className="divide-y" style={{ borderColor: "var(--border)" }}>
              {rows.map((r) => (
                <tr key={r.label}>
                  <td className="px-4 py-2">
                    {r.label}
                    {r.note && (
                      <span className="text-xs ml-2" style={{ color: "var(--text-tertiary)" }}>
                        {r.note}
                      </span>
                    )}
                  </td>
                  <td className="px-3 py-2 text-right mono-figure">{r.b}</td>
                  <td className="px-3 py-2 text-right mono-figure">{r.h}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-xs mt-2 max-w-[80ch]" style={{ color: "var(--text-secondary)" }}>
          Each model is scored at per-segment thresholds fitted on the calibration split for{" "}
          <em>its own</em> score distribution, which is what the serving API applies.
          {rank && (
            <>
              {" "}Ranking difference, hardened minus baseline, over the same held-out rows: ROC-AUC{" "}
              <span className="mono-figure">
                {rank.roc_auc.diff >= 0 ? "+" : ""}{rank.roc_auc.diff.toFixed(4)} ({rank.roc_auc.ci95_low.toFixed(4)} to {rank.roc_auc.ci95_high.toFixed(4)})
              </span>
              , PR-AUC{" "}
              <span className="mono-figure">
                {rank.pr_auc.diff >= 0 ? "+" : ""}{rank.pr_auc.diff.toFixed(4)} ({rank.pr_auc.ci95_low.toFixed(4)} to {rank.pr_auc.ci95_high.toFixed(4)})
              </span>
              , 95% intervals. {rankingVerdict(rank.roc_auc, rank.pr_auc)}
            </>
          )}
          {mismatched && (
            <>
              {" "}Scored at the baseline&apos;s thresholds instead, the hardened model puts{" "}
              <span className="mono-figure">{mismatched.analyst_load_per_1000.toFixed(0)}</span> transactions
              per 1,000 in front of an analyst at a cost of{" "}
              <span className="mono-figure">{mismatched.cost_at_block.toLocaleString("en-US", { maximumFractionDigits: 0 })}</span>.
            </>
          )}{" "}
          No interval is computed for the load and cost differences; treat them as roughly equal.
        </p>
      </div>

      <div>
        <h3 className={heading} style={{ color: "var(--text-tertiary)" }}>
          2 · Does it hold against an attack the model never trained on?
        </h3>
        {transfer ? (
          <>
            <div className="overflow-x-auto rounded-lg border" style={{ borderColor: "var(--border)" }}>
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-left text-[11px] uppercase tracking-wide" style={{ color: "var(--text-tertiary)", background: "var(--surface-raised)" }}>
                    <th className="font-medium px-4 py-2">Per-transaction recall under attack</th>
                    <th className="font-medium px-3 py-2 text-right">Not hardened</th>
                    <th className="font-medium px-3 py-2 text-right">Hardened without this family</th>
                    <th className="font-medium px-3 py-2 text-right">Hardened with it (the headline)</th>
                  </tr>
                </thead>
                <tbody className="divide-y" style={{ borderColor: "var(--border)" }}>
                  {(Object.keys(transfer) as EvasionStrategy[]).map((s) => (
                    <tr key={s}>
                      <td className="px-4 py-2">
                        {LABELS[s]}
                        {transfer[s].training_rows_ratio < 0.5 && (
                          <span className="block text-xs" style={{ color: "var(--text-tertiary)" }}>
                            held-out model saw only {pct(transfer[s].training_rows_ratio, 0)} as many adversarial rows
                          </span>
                        )}
                      </td>
                      {(["baseline", "transfer", "seen"] as const).map((k) => {
                        const v = transfer[s][k].point_risk_caught;
                        return (
                          <td key={k} className="px-3 py-2 text-right mono-figure">
                            {pct(v.mean, 0)}
                            <span className="text-xs ml-1" style={{ color: "var(--text-tertiary)" }}>
                              {pct(v.min, 0)}–{pct(v.max, 0)}
                            </span>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-xs mt-2 max-w-[80ch]" style={{ color: "var(--text-secondary)" }}>
              Mean over {audit.n_seeds} independent attack searches, with the min–max spread. The
              gap between the last two columns is how much of the headline comes from having
              trained on the very attack family it is scored against — less any shortfall in
              training volume, flagged where it applies. Three related families from one
              generator is a small test of transfer, not a proof of it.
            </p>
          </>
        ) : (
          <p className="text-sm" style={{ color: "var(--text-secondary)" }}>
            Not run. <span className="mono-figure">python scripts/audit_hardening.py</span>
          </p>
        )}
      </div>

      <div>
        <h3 className={heading} style={{ color: "var(--text-tertiary)" }}>
          3 · Are the decision layer&apos;s savings real?
        </h3>
        <div className="grid grid-cols-3 gap-px rounded-lg border overflow-hidden" style={{ background: "var(--border)", borderColor: "var(--border)", maxWidth: 780 }}>
          {shipped && (
            <div className="px-4 py-3" style={{ background: "var(--surface)" }}>
              <p className="text-xs" style={{ color: "var(--text-tertiary)" }}>As shipped: fitted on the calibration split, scored on test</p>
              <p className="mono-figure text-2xl font-semibold mt-1">{shipped.point_pct.toFixed(1)}%</p>
              <p className="text-xs mt-1 mono-figure" style={{ color: "var(--text-tertiary)" }}>
                95% CI {shipped.ci95_low_pct.toFixed(1)} to {shipped.ci95_high_pct.toFixed(1)}
              </p>
            </div>
          )}
          <div className="px-4 py-3" style={{ background: "var(--surface)" }}>
            <p className="text-xs" style={{ color: "var(--text-tertiary)" }}>Thresholds chosen on the data they&apos;re scored on</p>
            <p className="mono-figure text-2xl font-semibold mt-1">{oos.in_sample_savings_pct.toFixed(1)}%</p>
          </div>
          <div className="px-4 py-3" style={{ background: "var(--surface)" }}>
            <p className="text-xs" style={{ color: "var(--text-tertiary)" }}>Chosen on one half, scored on the other</p>
            <p className="mono-figure text-2xl font-semibold mt-1">{oos.out_of_sample_savings_pct.toFixed(1)}%</p>
          </div>
        </div>
        <p className="text-xs mt-2 max-w-[80ch]" style={{ color: "var(--text-secondary)" }}>
          Segmented routing vs. one global threshold. The decision layer used to fit its thresholds on
          the rows it then scored; it now fits on a separate split, and the interval above comes from
          resampling the test rows with those thresholds held fixed. The other two columns are the
          audit&apos;s own two-fold check of the same rows: thresholds fitted to the rows they are scored on
          overstate the saving by{" "}
          <span className="mono-figure">{oos.optimism_pct_points.toFixed(1)}</span> points. Fraud positives per
          segment: {Object.entries(oos.fraud_positives_per_segment).map(([k, v]) => `${k.split("_")[0]} ${v}`).join(", ")} — few
          enough that even the out-of-sample figure is noisy.
          {shipped && shipped.ci95_low_pct <= 0 && (
            <> The shipped interval includes zero, so on this data the saving is not established.</>
          )}
        </p>
      </div>

      <ul className="text-xs flex flex-col gap-1 list-disc pl-5" style={{ color: "var(--text-tertiary)" }}>
        {audit.limitations.map((l) => (
          <li key={l}>{l}</li>
        ))}
      </ul>
    </section>
  );
}
