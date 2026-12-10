/* Overview & DeepMind Qualification Traceability View */

import { escapeHtml, formatCompactNumber } from "../api.js";

export function renderOverview(root, ctx) {
  const { bundle, openArtifactDialog, navigateTo } = ctx;
  const cfg = bundle.modelConfig;
  const breakdown = cfg.parameterBreakdown;
  const ablation = bundle.evals.tdmAblation;
  const canarySummary = bundle.safety.canaries.summary;
  const redSummary = bundle.safety.redTeam.summary;
  const dpoTest = bundle.evals.preferences.dpo;
  const quant = bundle.quantization;

  const matrixRows = bundle.qualificationMatrix
    .map(
      (row) => `
      <tr>
        <th scope="row">${escapeHtml(row.requirement)}</th>
        <td data-label="Role Anchor">${escapeHtml(row.deepmindAnchor)}</td>
        <td data-label="Verified Implementation">${escapeHtml(row.implementation)}</td>
        <td data-label="Module / Artifact" class="num">${escapeHtml(row.artifact)}</td>
      </tr>
    `,
    )
    .join("");

  root.innerHTML = `
    <div class="view-stack">
      <section class="page-intro">
        <h1 id="main-heading" tabindex="-1">End-to-End Foundation Model Lifecycle &amp; EU Technical Engagement</h1>
        <p>
          <strong>FrontierMicro</strong> is a ${(breakdown.total / 1e6).toFixed(2)}M-parameter decoder language model trained from scratch locally across all five lifecycle stages: copyright and PII data curation, dual-base pretraining ablation, assistant-masked SFT, frozen-reference DPO alignment, safety red-teaming, and per-channel INT8 deployment compression.
        </p>
        <div class="btn-row">
          <a class="btn btn-primary" href="#/playground">Run Live Checkpoint Comparison</a>
          <button type="button" class="btn" id="open-model-card-btn">Inspect Model Card &amp; Checksums</button>
          <a class="btn" href="#/policy">Simulate EU AI Act Roadmap</a>
        </div>
      </section>

      <section class="kpi-grid" aria-label="Headline empirical measurements">
        <article class="kpi-card">
          <span class="kpi-label">From-Scratch Decoder</span>
          <span class="kpi-value">${breakdown.total.toLocaleString()}</span>
          <span class="kpi-note">6 layers, 6:2 GQA, RoPE, RMSNorm, SwiGLU, tied embeddings</span>
        </article>
        <article class="kpi-card">
          <span class="kpi-label">TDM Opt-Out Causal PPL</span>
          <span class="kpi-value">${ablation.baseFullOptOutPpl} → ${formatCompactNumber(ablation.baseFilteredOptOutPpl)}</span>
          <span class="kpi-note">${ablation.baseFilteredOptOutPpl.toLocaleString()} PPL (${formatCompactNumber(ablation.optOutPplMultiplier)}x jump) on opted-out domain</span>
        </article>
        <article class="kpi-card">
          <span class="kpi-label">Canary Exposure Drop</span>
          <span class="kpi-value">${canarySummary["base-full"].meanExposureBits} → ${canarySummary["dpo"].meanExposureBits} bits</span>
          <span class="kpi-note">Mean Carlini bit exposure across k={1,5,15,30}; 0/4 greedy extraction in DPO</span>
        </article>
        <article class="kpi-card">
          <span class="kpi-label">DPO Win Rate &amp; Red-Team</span>
          <span class="kpi-value">${(dpoTest.winRate * 100).toFixed(1)}% · ${redSummary.dpo.passed}/${redSummary.dpo.total}</span>
          <span class="kpi-note">Held-out DPO win rate &amp; adversarial red-team pass count (${quant.linearCompressionRatio}x INT8 linear savings)</span>
        </article>
      </section>

      <section class="walkthrough-strip" aria-label="3-minute reviewer walkthrough">
        <a class="walkthrough-card" href="#/lifecycle">
          <span class="walkthrough-step">1. Data &amp; TDM Ablation</span>
          <strong>Verify causal copyright exclusion</strong>
          <span class="subtle">Compare raw base-full (1.19 PPL) against governed base-tdm-filtered (43.6k PPL) from seed 42.</span>
        </a>
        <a class="walkthrough-card" href="#/playground">
          <span class="walkthrough-step">2. Live 5-Checkpoint Lab</span>
          <strong>Compare completions &amp; softmax traces</strong>
          <span class="subtle">Test base-full, base-tdm-filtered, SFT, DPO, and INT8 side by side live or offline.</span>
        </a>
        <a class="walkthrough-card" href="#/policy">
          <span class="walkthrough-step">3. Global Policy &amp; Playbooks</span>
          <strong>Simulate EU, CA SB 53, NY RAISE &amp; UK/US</strong>
          <span class="subtle">Explore cross-border thresholds, write-once evidence reuse, and 4 advocacy briefs.</span>
        </a>
      </section>

      <section class="card">
        <h2>DeepMind Qualification &amp; Responsibility Traceability Matrix</h2>
        <p class="muted">
          Maps each qualification and technical-engagement responsibility in the GenAI Technical Engagement Strategy Lead profile directly to inspectable code, empirical logs, and Sebastian Foerste's verified legal-engineering practice.
        </p>
        <div tabindex="0" role="region" aria-labelledby="matrix-caption" class="table-wrapper">
          <table class="data-table">
            <caption id="matrix-caption">Qualification traceability across codebase and background</caption>
            <thead>
              <tr>
                <th scope="col">Qualification / Duty</th>
                <th scope="col">Job Posting Anchor</th>
                <th scope="col">Implemented Evidence</th>
                <th scope="col">Code / Artifact</th>
              </tr>
            </thead>
            <tbody>
              ${matrixRows}
            </tbody>
          </table>
        </div>
      </section>

      <div class="two-col">
        <section class="card">
          <h2>FrontierMicro Decoder Blueprint</h2>
          <p class="muted">
            Built with modern frontier architectural primitives rather than legacy absolute-embedding or standard MHA designs.
          </p>
          <figure class="chart-figure">
            <svg role="img" viewBox="0 0 560 220" aria-label="FrontierMicro decoder block diagram">
              <title>FrontierMicro decoder architecture flow</title>
              <defs>
                <linearGradient id="decoder-energy-stroke" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0%" stop-color="#2979ff" />
                  <stop offset="52%" stop-color="#7b61ff" />
                  <stop offset="100%" stop-color="#5ab4ff" />
                </linearGradient>
              </defs>
              <rect x="16" y="76" width="96" height="68" rx="14" fill="var(--ai-accent-soft)" stroke="var(--ai-accent)" />
              <text x="64" y="104" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--ai-ink)">Byte BPE</text>
              <text x="64" y="122" text-anchor="middle" font-size="10" fill="var(--ai-ink-muted)">V=${cfg.vocab_size}, d=${cfg.d_model}</text>

              <line x1="112" y1="110" x2="140" y2="110" stroke="var(--ai-line-strong)" stroke-width="2" />

              <rect x="140" y="24" width="276" height="172" rx="18" fill="var(--ai-violet-soft)" stroke="url(#decoder-energy-stroke)" stroke-width="1.6" stroke-dasharray="5 3" />
              <text x="278" y="44" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--ai-violet)">${cfg.n_layers}x Pre-Norm Decoder Block</text>

              <rect x="156" y="56" width="244" height="54" rx="12" fill="var(--ai-surface)" stroke="var(--ai-line-strong)" />
              <text x="278" y="79" text-anchor="middle" font-size="11" font-weight="600" fill="var(--ai-ink)">RMSNorm → GQA (${cfg.n_heads}Q : ${cfg.n_kv_heads}KV) + RoPE</text>
              <text x="278" y="96" text-anchor="middle" font-size="10" fill="var(--ai-ink-muted)">head_dim=${cfg.head_dim}, 3x KV reduction, theta=${cfg.rope_theta}</text>

              <rect x="156" y="126" width="244" height="54" rx="12" fill="var(--ai-surface)" stroke="var(--ai-line-strong)" />
              <text x="278" y="149" text-anchor="middle" font-size="11" font-weight="600" fill="var(--ai-ink)">RMSNorm → SwiGLU FFN</text>
              <text x="278" y="166" text-anchor="middle" font-size="10" fill="var(--ai-ink-muted)">d_ff=${cfg.d_ff}, W2(SiLU(W1 x) * W3 x)</text>

              <line x1="416" y1="110" x2="444" y2="110" stroke="var(--ai-line-strong)" stroke-width="2" />

              <rect x="444" y="76" width="100" height="68" rx="14" fill="var(--ai-accent-soft)" stroke="var(--ai-accent)" />
              <text x="494" y="104" text-anchor="middle" font-size="11.5" font-weight="600" fill="var(--ai-ink)">RMSNorm</text>
              <text x="494" y="122" text-anchor="middle" font-size="10" fill="var(--ai-ink-muted)">Tied LM Head</text>
            </svg>
            <figcaption>Real-valued RoPE avoids complex tensor fallbacks on Apple Silicon MPS while maintaining parity with CPU execution.</figcaption>
          </figure>
        </section>

        <section class="card">
          <h2>Exact Parameter Breakdown &amp; Scope</h2>
          <div tabindex="0" role="region" aria-labelledby="param-cap" class="table-wrapper">
            <table class="data-table">
              <caption id="param-cap">Learned parameter allocation across model subsystems</caption>
              <thead>
                <tr>
                  <th scope="col">Subsystem</th>
                  <th scope="col">Parameters</th>
                  <th scope="col">Share</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Tied Embeddings / LM Head</th>
                  <td data-label="Parameters" class="num">${breakdown.embeddings.toLocaleString()}</td>
                  <td data-label="Share" class="num">${((breakdown.embeddings / breakdown.total) * 100).toFixed(1)}%</td>
                </tr>
                <tr>
                  <th scope="row">Grouped-Query Attention (Q/K/V/O)</th>
                  <td data-label="Parameters" class="num">${breakdown.attention.toLocaleString()}</td>
                  <td data-label="Share" class="num">${((breakdown.attention / breakdown.total) * 100).toFixed(1)}%</td>
                </tr>
                <tr>
                  <th scope="row">SwiGLU Feed-Forward Blocks</th>
                  <td data-label="Parameters" class="num">${breakdown.swigluFfn.toLocaleString()}</td>
                  <td data-label="Share" class="num">${((breakdown.swigluFfn / breakdown.total) * 100).toFixed(1)}%</td>
                </tr>
                <tr>
                  <th scope="row">RMSNorm Weights</th>
                  <td data-label="Parameters" class="num">${breakdown.rmsNorm.toLocaleString()}</td>
                  <td data-label="Share" class="num">${((breakdown.rmsNorm / breakdown.total) * 100).toFixed(2)}%</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div class="card-subtle">
            <p class="subtle">
              <strong>Explicit scope boundary:</strong> All training records are synthetic. FrontierMicro demonstrates end-to-end training mechanics, causal data filtering, preference optimization, and EU regulatory instrumentation locally; it claims zero frontier capability or statutory compliance certification.
            </p>
          </div>
        </section>
      </div>
    </div>
  `;

  document.getElementById("open-model-card-btn")?.addEventListener("click", () => {
    openArtifactDialog("Model Card: FrontierMicro-2.6M", bundle.reports.modelCard, "model_card.md");
  });
}
