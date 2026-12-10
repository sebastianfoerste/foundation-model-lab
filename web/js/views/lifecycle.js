/* Stage 1 & Stage 2 View: Pretraining Ablation, SFT, DPO Alignment, & Checkpoint Registry */

import { escapeHtml } from "../api.js";
import { renderGroupedBarChart, renderLineChart } from "../charts.js";

export function renderLifecycle(root, ctx) {
  const { bundle } = ctx;
  const fullStage = bundle.stages["base-full"];
  const filtStage = bundle.stages["base-tdm-filtered"];
  const sftStage = bundle.stages.sft;
  const dpoStage = bundle.stages.dpo;
  const ablation = bundle.evals.tdmAblation;

  const pretrainChart = renderLineChart({
    title: "Held-out validation loss during Stage 1 pretraining",
    caption: "Both runs share identical initialization (seed 42), hyperparameters, and step budgets; base-tdm-filtered reaches lower retained validation loss after deduplication.",
    xKey: "step",
    xLabel: "Step",
    yLabel: "Val Loss",
    series: [
      {
        label: "base-full (retained val loss)",
        color: "var(--chart-amber)",
        dash: "5 4",
        points: fullStage.history.map((h) => ({ step: h.step, y: h.valRetainedLoss })),
      },
      {
        label: "base-tdm-filtered (retained val loss)",
        color: "var(--chart-blue)",
        points: filtStage.history.map((h) => ({ step: h.step, y: h.valRetainedLoss })),
      },
    ],
  });

  const tdmBarChart = renderGroupedBarChart({
    title: "TDM Governance Ablation: Retained vs Opted-Out Publisher Perplexity",
    caption: "Log10 scale highlights both the 1.12 vs 1.13 parity on retained domains and the 43.6k perplexity surge on excluded publisher_tdm_optout records.",
    categories: ["Retained Domains (Avg PPL)", "Opted-Out Publisher Domain (PPL)"],
    yLabel: "Held-Out PPL (log10)",
    scale: "log10",
    groups: [
      {
        label: "base-full (unfiltered)",
        color: "var(--chart-amber)",
        values: [ablation.baseFullRetainedPpl, ablation.baseFullOptOutPpl],
      },
      {
        label: "base-tdm-filtered (governed)",
        color: "var(--chart-blue)",
        values: [ablation.baseFilteredRetainedPpl, ablation.baseFilteredOptOutPpl],
      },
    ],
  });

  const dpoLast = dpoStage.history[dpoStage.history.length - 1] || {};
  const dpoChart = renderLineChart({
    title: "DPO Validation Win Rate vs Raw Log-Prob Win Rate over Frozen SFT Reference",
    caption: `DPO lifts held-out preference win rate from 0% to ${(dpoStage.finalVal.winRate * 100).toFixed(0)}% while keeping per-token KL drift bounded (${dpoLast.valTokenKlDrift ?? dpoStage.finalVal.meanTokenKlDrift} nats/tok, mean margin ${dpoStage.finalVal.meanRewardMargin}).`,
    xKey: "step",
    xLabel: "DPO Step",
    yLabel: "Win Rate (%)",
    yMinOverride: 0,
    yMaxOverride: 100,
    yTickFormatter: (v) => `${Math.round(v)}%`,
    series: [
      {
        label: "DPO Reference-Normalized Win Rate (%)",
        color: "var(--chart-blue)",
        points: dpoStage.history.map((h) => ({ step: h.step, y: Number((h.valWinRate * 100).toFixed(1)) })),
      },
      {
        label: "Raw Log-Prob Win Rate (%)",
        color: "var(--chart-violet)",
        dash: "4 3",
        points: dpoStage.history.map((h) => ({ step: h.step, y: Number(((h.valRawWinRate ?? h.valWinRate) * 100).toFixed(1)) })),
      },
    ],
  });

  const domainTableRows = Object.keys(bundle.evals.perplexity["base-full"].perDomain)
    .map((dom) => {
      const pf = bundle.evals.perplexity["base-full"].perDomain[dom]?.perplexity ?? "N/A";
      const pg = bundle.evals.perplexity["base-tdm-filtered"].perDomain[dom]?.perplexity ?? "N/A";
      return `
        <tr>
          <th scope="row"><code>${escapeHtml(dom)}</code></th>
          <td data-label="base-full PPL" class="num">${pf}</td>
          <td data-label="base-tdm-filtered PPL" class="num">${pg}</td>
          <td data-label="Role">${dom === "publisher_tdm_optout" ? "TDM Opted-Out Ablation Target" : "Retained Domain"}</td>
        </tr>
      `;
    })
    .join("");

  const ckptRows = bundle.checkpoints
    .map(
      (c) => `
      <tr>
        <th scope="row"><code>${escapeHtml(c.name)}</code></th>
        <td data-label="Stage">${escapeHtml(c.stage)}</td>
        <td data-label="Size" class="num">${(c.fileBytes / 1024).toFixed(1)} KiB</td>
        <td data-label="Parameters" class="num">${c.nParams.toLocaleString()}</td>
        <td data-label="SHA-256" class="num"><code>${escapeHtml(c.sha256.slice(0, 16))}…</code></td>
      </tr>
    `,
    )
    .join("");

  root.innerHTML = `
    <div class="view-stack">
      <section class="page-intro">
        <h1 id="main-heading" tabindex="-1">Pretraining Ablation, SFT &amp; DPO Alignment</h1>
        <p>
          Two base models trained from identical random seeds establish causal TDM exclusion, followed by assistant-masked SFT (${sftStage.durationSec}s on ${sftStage.device.toUpperCase()}) and frozen-reference DPO (${dpoStage.durationSec}s, beta=${dpoStage.beta}).
        </p>
      </section>

      <div class="two-col">
        <section class="card">
          <h2>Stage 1 Validation Loss Trajectory</h2>
          ${pretrainChart}
        </section>
        <section class="card">
          <h2>Causal TDM Exclusion Effect (Test Set)</h2>
          ${tdmBarChart}
        </section>
      </div>

      <div class="two-col">
        <section class="card">
          <h2>Stage 2B Direct Preference Optimization</h2>
          ${dpoChart}
          <div class="accordion">
            <details>
              <summary><span>Inspect DPO step telemetry table</span></summary>
              <div class="details-body">
                <div tabindex="0" role="region" aria-label="DPO step metrics" class="table-wrapper">
                  <table class="data-table">
                    <thead>
                      <tr>
                        <th scope="col">Step</th>
                        <th scope="col">Loss</th>
                        <th scope="col">Val Win Rate</th>
                        <th scope="col">Reward Margin</th>
                        <th scope="col">Token KL Drift</th>
                      </tr>
                    </thead>
                    <tbody>
                      ${dpoStage.history
                        .map(
                          (h) => `
                        <tr>
                          <th scope="row" class="num">${h.step}</th>
                          <td data-label="Loss" class="num">${h.dpoLoss}</td>
                          <td data-label="Val Win Rate" class="num">${(h.valWinRate * 100).toFixed(1)}%</td>
                          <td data-label="Reward Margin" class="num">${h.valRewardMargin}</td>
                          <td data-label="Token KL Drift" class="num">${h.valTokenKlDrift}</td>
                        </tr>
                      `,
                        )
                        .join("")}
                    </tbody>
                  </table>
                </div>
              </div>
            </details>
          </div>
        </section>

        <section class="card">
          <h2>Held-Out Per-Domain Test Perplexity</h2>
          <div tabindex="0" role="region" aria-labelledby="dom-ppl-cap" class="table-wrapper">
            <table class="data-table">
              <caption id="dom-ppl-cap">Base checkpoint comparison on unseen test split families</caption>
              <thead>
                <tr>
                  <th scope="col">Domain</th>
                  <th scope="col">base-full</th>
                  <th scope="col">base-tdm-filtered</th>
                  <th scope="col">Classification</th>
                </tr>
              </thead>
              <tbody>${domainTableRows}</tbody>
            </table>
          </div>
        </section>
      </div>

      <section class="card">
        <h2>Reproducible Checkpoint Registry (Safetensors)</h2>
        <div tabindex="0" role="region" aria-labelledby="ckpt-cap" class="table-wrapper">
          <table class="data-table">
            <caption id="ckpt-cap">SHA-256 digests and sizes of all five persisted checkpoints</caption>
            <thead>
              <tr>
                <th scope="col">Checkpoint</th>
                <th scope="col">Lifecycle Stage</th>
                <th scope="col">Disk Size</th>
                <th scope="col">Params</th>
                <th scope="col">SHA-256 Prefix</th>
              </tr>
            </thead>
            <tbody>${ckptRows}</tbody>
          </table>
        </div>
      </section>
    </div>
  `;
}
