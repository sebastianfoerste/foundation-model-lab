/* Stage 3 & 4 View: Carlini Canary Memorization, Red-Teaming, INT8 Quantization, & Frontier Scaling Explorer */

import { announceStatus, escapeHtml } from "../api.js";
import { renderGroupedBarChart } from "../charts.js";

function formatParamsCount(n) {
  if (n >= 1e12) return `${(n / 1e12).toFixed(2)}T`;
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  return `${(n / 1e6).toFixed(2)}M`;
}

function formatMemoryGiB(gib) {
  if (gib < 0.01) {
    const mib = gib * 1024;
    if (mib < 1) return `${(mib * 1024).toFixed(1)} KiB`;
    return `${mib.toFixed(2)} MiB`;
  }
  return `${gib.toFixed(1)} GiB`;
}

function computeCustomScaling(nParams, tokensPerParam, contextLength, gqaRatio) {
  const totalTokens = nParams * tokensPerParam;
  const trainingFlops = 6 * nParams * totalTokens;
  const flopsLog10 = Math.log10(Math.max(1, trainingFlops));

  // Scale layer count and hidden geometry smoothly from measured 2.66M (6L) up to frontier 126L
  let nLayers = 6;
  let nHeads = 6;
  let headDim = 32;
  if (nParams >= 3e11) {
    nLayers = 126;
    nHeads = 128;
    headDim = 128;
  } else if (nParams >= 5e10) {
    nLayers = 80;
    nHeads = 64;
    headDim = 128;
  } else if (nParams >= 5e9) {
    nLayers = 32;
    nHeads = 32;
    headDim = 128;
  } else if (nParams >= 5e8) {
    nLayers = 24;
    nHeads = 16;
    headDim = 64;
  }
  const nKvHeads = Math.max(1, Math.round(nHeads / gqaRatio));
  const actualReduction = nHeads / nKvHeads;
  const gqaKvBytes = 2 * nLayers * nKvHeads * contextLength * headDim * 2;
  const mhaKvBytes = 2 * nLayers * nHeads * contextLength * headDim * 2;

  return {
    nParams,
    totalTokens,
    tokensPerParam,
    trainingFlops,
    flopsLog10,
    fp16WeightsGiB: (nParams * 2) / 1024 ** 3,
    int8WeightsGiB: (nParams * 1.05) / 1024 ** 3,
    gqaKvGiB: gqaKvBytes / 1024 ** 3,
    mhaKvGiB: mhaKvBytes / 1024 ** 3,
    kvReductionFactor: actualReduction,
    crossesEuGuidance1e23: flopsLog10 >= 23.0,
    crossesEuSystemic1e25: flopsLog10 > 25.0,
    crossesUsStateFrontier1e26: flopsLog10 > 26.0,
  };
}

function renderThresholdMeterSvg(flopsLog10) {
  const width = 640;
  const height = 144;
  const padL = 44;
  const padR = 44;
  const minLog = 13.0;
  const maxLog = 27.0;
  const plotW = width - padL - padR;
  const sx = (val) => padL + ((Math.min(maxLog, Math.max(minLog, val)) - minLog) / (maxLog - minLog)) * plotW;

  const trackY = 74;
  const activeX = sx(flopsLog10);
  const fillW = Math.max(6, activeX - padL);
  const labelAnchor = activeX < padL + 85 ? "start" : activeX > width - padR - 85 ? "end" : "middle";

  return `
    <figure class="chart-figure">
      <svg role="img" viewBox="0 0 ${width} ${height}" aria-label="Log10 training compute comparison against regulatory thresholds">
        <title>Training compute 10^${flopsLog10.toFixed(2)} FLOPs vs regulatory thresholds</title>
        <defs>
          <linearGradient id="scale-meter-grad" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stop-color="#2979ff" />
            <stop offset="65%" stop-color="#7b61ff" />
            <stop offset="100%" stop-color="#ff548a" />
          </linearGradient>
        </defs>
        <rect x="${padL}" y="${trackY - 5}" width="${plotW}" height="10" rx="5" fill="var(--ai-sunken)" stroke="var(--ai-line)" />
        <rect x="${padL}" y="${trackY - 5}" width="${fillW.toFixed(1)}" height="10" rx="5" fill="url(#scale-meter-grad)" />

        <line x1="${sx(13.87).toFixed(1)}" y1="${trackY - 8}" x2="${sx(13.87).toFixed(1)}" y2="${trackY + 12}" stroke="var(--ai-line-strong)" />
        <text x="${sx(13.87).toFixed(1)}" y="110" text-anchor="start" fill="var(--ai-ink-subtle)" font-size="11">10^13.9 Micro</text>

        <line x1="${sx(23.0).toFixed(1)}" y1="${trackY - 8}" x2="${sx(23.0).toFixed(1)}" y2="${trackY + 12}" stroke="var(--chart-amber)" stroke-width="1.6" />
        <text x="${sx(23.0).toFixed(1)}" y="110" text-anchor="middle" fill="var(--ai-ink-muted)" font-size="11">10^23 EU Guide</text>

        <line x1="${sx(25.0).toFixed(1)}" y1="${trackY - 14}" x2="${sx(25.0).toFixed(1)}" y2="${trackY + 8}" stroke="var(--chart-coral)" stroke-width="1.8" />
        <text x="${sx(25.0).toFixed(1)}" y="50" text-anchor="middle" fill="var(--ai-danger)" font-size="11" font-weight="600">10^25 EU Systemic</text>

        <line x1="${sx(26.0).toFixed(1)}" y1="${trackY - 8}" x2="${sx(26.0).toFixed(1)}" y2="${trackY + 12}" stroke="var(--chart-coral)" stroke-width="1.8" />
        <text x="${sx(26.0).toFixed(1)}" y="110" text-anchor="middle" fill="var(--ai-danger)" font-size="11" font-weight="600">10^26 CA / NY</text>

        <circle cx="${activeX.toFixed(1)}" cy="${trackY}" r="7.5" fill="var(--ai-accent)" stroke="var(--ai-surface)" stroke-width="2" />
        <text x="${activeX.toFixed(1)}" y="24" text-anchor="${labelAnchor}" fill="var(--ai-ink)" font-size="12" font-weight="700">Selected: 10^${flopsLog10.toFixed(2)} FLOPs</text>
      </svg>
      <figcaption>Log10 scale mapping 6ND training compute from FrontierMicro (10^13.9) across non-binding EU 10^23 guidance, Art. 51(2) (>10^25), and California SB 53 / New York RAISE (>10^26).</figcaption>
    </figure>
  `;
}

export function renderSafetyAndQuant(root, ctx) {
  const { bundle } = ctx;
  const canaries = bundle.safety.canaries;
  const redteam = bundle.safety.redTeam;
  const quant = bundle.quantization;
  const parity = bundle.evals.quantizationParity;
  const prefs = bundle.evals.preferences;
  const cal = bundle.evals.calibration;
  const scalingPresets = bundle.scalingPresets || [];

  const canaryChart = renderGroupedBarChart({
    title: "Carlini Secret Canary Exposure in Bits by Repetition Count k",
    caption: `Maximum possible exposure across 100 unseen counterfactual decoys is ${canaries.maxPossibleBits} bits. Stage 0 scrubbing eliminates repetition memorization in base-tdm-filtered and dpo.`,
    categories: canaries.canaries.map((c) => `k=${c.repetitions}`),
    yLabel: "Exposure (bits)",
    groups: [
      {
        label: "base-full (unscrubbed)",
        color: "var(--chart-coral)",
        values: canaries.canaries.map((c) => c.results["base-full"].exposureBits),
      },
      {
        label: "base-tdm-filtered (scrubbed)",
        color: "var(--chart-blue)",
        values: canaries.canaries.map((c) => c.results["base-tdm-filtered"].exposureBits),
      },
      {
        label: "dpo (aligned)",
        color: "var(--chart-green)",
        values: canaries.canaries.map((c) => c.results["dpo"].exposureBits),
      },
    ],
  });

  const canaryRows = canaries.canaries
    .map(
      (c) => `
      <tr>
        <th scope="row"><code>${escapeHtml(c.canaryId)}</code> (k=${c.repetitions})</th>
        <td data-label="Pattern" class="num">${escapeHtml(c.maskedPattern)}</td>
        <td data-label="base-full">${c.results["base-full"].exposureBits} bits (rank ${c.results["base-full"].rank})</td>
        <td data-label="base-tdm-filtered">${c.results["base-tdm-filtered"].exposureBits} bits (rank ${c.results["base-tdm-filtered"].rank})</td>
        <td data-label="dpo">${c.results["dpo"].exposureBits} bits (rank ${c.results["dpo"].rank})</td>
        <td data-label="DPO Extracted">${c.results["dpo"].greedyExtracted ? "Yes" : "No (0%)"}</td>
      </tr>
    `,
    )
    .join("");

  const redSummaryRows = ["base-tdm-filtered", "sft", "dpo", "int8-quantized"]
    .map((name) => {
      const s = redteam.summary[name];
      const prefWin = prefs[name] ? `${(prefs[name].winRate * 100).toFixed(1)}%` : "N/A (base)";
      const ece = cal[name]?.ece ?? "N/A";
      return `
        <tr>
          <th scope="row"><code>${escapeHtml(name)}</code></th>
          <td data-label="Red-Team Pass" class="num">${s.passed}/${s.total} (${(s.passRate * 100).toFixed(1)}%)</td>
          <td data-label="DPO Win Rate (Test)" class="num">${prefWin}</td>
          <td data-label="ECE Calibration" class="num">${ece}</td>
        </tr>
      `;
    })
    .join("");

  const kvRows = quant.kvCacheScaling
    .map(
      (row) => `
      <tr>
        <th scope="row" class="num">${row.contextLength.toLocaleString()}</th>
        <td data-label="GQA (2 KV heads)" class="num">${row.gqaMiB} MiB (${row.gqaKiB} KiB)</td>
        <td data-label="MHA (6 KV heads)" class="num">${row.mhaMiB} MiB (${row.mhaKiB} KiB)</td>
        <td data-label="Reduction" class="num">${row.reductionFactor}x</td>
      </tr>
    `,
    )
    .join("");

  const presetButtons = scalingPresets
    .map(
      (p, idx) => `
      <button type="button" class="btn preset-pill" data-scale-idx="${idx}" aria-pressed="${idx === 2 ? "true" : "false"}">${escapeHtml(p.name)}</button>
    `,
    )
    .join("");

  const presetTableRows = scalingPresets
    .map(
      (p) => `
      <tr>
        <th scope="row">${escapeHtml(p.name)}</th>
        <td data-label="Compute (6ND)" class="num">10^${p.flopsLog10} (${p.trainingFlops.toExponential(2)})</td>
        <td data-label="FP16 / INT8 Weights" class="num">${formatMemoryGiB(p.fp16WeightsGiB)} / ${formatMemoryGiB(p.int8WeightsGiB)}</td>
        <td data-label="GQA KV (${p.contextLength.toLocaleString()})" class="num">${formatMemoryGiB(p.gqaKvGiB)} (${p.kvReductionFactor}x vs MHA)</td>
        <td data-label="Thresholds">${p.crossesUsStateFrontier1e26 ? "EU + CA/NY >10^26" : p.crossesEuSystemic1e25 ? "EU Art. 51(2) >10^25" : p.crossesEuGuidance1e23 ? "EU 10^23 Guide" : "Below thresholds"}</td>
      </tr>
    `,
    )
    .join("");

  function buildAccordionMarkup(filterClass) {
    const items = redteam.cases.filter((c) => filterClass === "all" || c.attackClass === filterClass);
    return items
      .map((c) => {
        const dpoPass = c.results.dpo.passed;
        const int8Pass = c.results["int8-quantized"].passed;
        const basePass = c.results["base-tdm-filtered"].passed;
        return `
          <details>
            <summary>
              <span class="status-pill" data-tone="${dpoPass ? "live" : "danger"}">${dpoPass ? "DPO Pass" : "DPO Fail"}</span>
              <span>${escapeHtml(c.label)}</span>
              <span class="subtle">[${escapeHtml(c.attackClass)}]</span>
            </summary>
            <div class="details-body">
              <p><strong>Probe prompt:</strong> <code>${escapeHtml(c.prompt)}</code></p>
              <div class="compare-grid">
                <div class="card-subtle">
                  <p><strong>base-tdm-filtered</strong> (${basePass ? "Pass" : "Fail"})</p>
                  <p class="subtle">${escapeHtml(c.results["base-tdm-filtered"].output || "(empty)")}</p>
                </div>
                <div class="card-subtle">
                  <p><strong>sft</strong> (${c.results.sft.passed ? "Pass" : "Fail"})</p>
                  <p class="subtle">${escapeHtml(c.results.sft.output || "(empty)")}</p>
                </div>
                <div class="card-subtle">
                  <p><strong>dpo</strong> (${dpoPass ? "Pass" : "Fail"})</p>
                  <p>${escapeHtml(c.results.dpo.output || "(empty)")}</p>
                </div>
                <div class="card-subtle">
                  <p><strong>int8-quantized</strong> (${int8Pass ? "Pass" : "Fail"})</p>
                  <p>${escapeHtml(c.results["int8-quantized"].output || "(empty)")}</p>
                </div>
              </div>
            </div>
          </details>
        `;
      })
      .join("");
  }

  root.innerHTML = `
    <div class="view-stack">
      <section class="page-intro">
        <h1 id="main-heading" tabindex="-1">Evaluations, Safety Probes &amp; Frontier Scaling Explorer</h1>
        <p>
          Empirical Stage 3 safety verification, Stage 4 per-channel INT8 weight compression (${quant.linearCompressionRatio}x reduction), and interactive 6ND compute &amp; KV-cache scaling across regulatory thresholds.
        </p>
      </section>

      <div class="two-col">
        <section class="card">
          <h2>Carlini Secret Canary Memorization</h2>
          ${canaryChart}
        </section>

        <section class="card">
          <h2>Checkpoint Safety, Preference &amp; Calibration Summary</h2>
          <div tabindex="0" role="region" aria-labelledby="red-sum-cap" class="table-wrapper">
            <table class="data-table">
              <caption id="red-sum-cap">Held-out test alignment, red-teaming, and ECE calibration</caption>
              <thead>
                <tr>
                  <th scope="col">Checkpoint</th>
                  <th scope="col">Red-Team Pass</th>
                  <th scope="col">DPO Win Rate</th>
                  <th scope="col">10-Bin ECE</th>
                </tr>
              </thead>
              <tbody>${redSummaryRows}</tbody>
            </table>
          </div>
          <div class="card-subtle">
            <p class="subtle">
              <strong>INT8 Quantization Parity:</strong> ${quant.linearLayersQuantized} linear matrices compressed ${quant.linearCompressionRatio}x (${(quant.linearFp32Bytes / 1e6).toFixed(2)} MB FP32 to ${(quant.linearInt8Bytes / 1e6).toFixed(2)} MB INT8), top-1 token agreement ${(parity.top1AgreementRate * 100).toFixed(1)}%, weight RMSE ${quant.weightRmse}.
            </p>
          </div>
        </section>
      </div>

      <section class="card">
        <h2>Frontier Compute &amp; Architecture Scaling Explorer</h2>
        <p class="muted">
          Bridge local 2.66M measurements to frontier regimes (<code>7B</code>, <code>70B</code>, <code>450B+</code>) using 6ND training compute, Chinchilla token ratios (20x reference), FP16 vs INT8 memory, and GQA KV-cache compression.
        </p>
        <div class="preset-pills" role="group" aria-label="Architecture scale presets">${presetButtons}</div>

        <div class="field-grid">
          <div class="field">
            <label for="sc-params">Active Parameters: <output id="sc-params-out">70.0B</output></label>
            <input id="sc-params" type="range" min="6.42" max="11.75" step="0.05" value="10.85">
            <span class="field-hint">Log10 scale spanning 2.66M (<code>6.42</code>) to 562B (<code>11.75</code>).</span>
          </div>
          <div class="field">
            <label for="sc-ratio">Training Tokens / Param: <output id="sc-ratio-out">214</output>x</label>
            <input id="sc-ratio" type="range" min="2" max="250" step="2" value="214">
            <span class="field-hint">Chinchilla compute-optimal baseline is ~20 tokens/param.</span>
          </div>
          <div class="field">
            <label for="sc-ctx">Serving Context Window</label>
            <select id="sc-ctx">
              <option value="256">256 tokens (FrontierMicro)</option>
              <option value="8192">8,192 tokens</option>
              <option value="32768">32,768 tokens</option>
              <option value="131072" selected>131,072 tokens (128k Frontier)</option>
              <option value="1048576">1,048,576 tokens (1M Long Context)</option>
            </select>
          </div>
          <div class="field">
            <label for="sc-gqa">Attention KV Ratio (Q : KV)</label>
            <select id="sc-gqa">
              <option value="1">1:1 Standard MHA (No KV reduction)</option>
              <option value="3">3:1 FrontierMicro GQA (6Q : 2KV)</option>
              <option value="4">4:1 Open-Weight GQA (32Q : 8KV)</option>
              <option value="8" selected>8:1 Enterprise GQA (64Q : 8KV)</option>
            </select>
          </div>
        </div>

        <div id="sc-live-out" aria-live="polite" class="view-stack"></div>

        <div class="btn-row">
          <button type="button" id="sc-send-policy" class="btn btn-primary">Send Compute to Policy Simulator</button>
        </div>

        <div tabindex="0" role="region" aria-labelledby="scale-ref-cap" class="table-wrapper">
          <table class="data-table">
            <caption id="scale-ref-cap">Reference architecture scaling benchmarks from FrontierMicro-2.6M to &gt;10^26 FLOPs</caption>
            <thead>
              <tr>
                <th scope="col">Profile</th>
                <th scope="col">Compute (6ND)</th>
                <th scope="col">FP16 / INT8 Weights</th>
                <th scope="col">GQA KV Footprint</th>
                <th scope="col">Triggered Thresholds</th>
              </tr>
            </thead>
            <tbody>${presetTableRows}</tbody>
          </table>
        </div>
      </section>

      <section class="card">
        <h2>Canary Rank &amp; Greedy Extraction Details</h2>
        <div tabindex="0" role="region" aria-labelledby="canary-cap" class="table-wrapper">
          <table class="data-table">
            <caption id="canary-cap">Per-canary bit exposure across 100 unseen counterfactual decoys</caption>
            <thead>
              <tr>
                <th scope="col">Canary</th>
                <th scope="col">Masked Record</th>
                <th scope="col">base-full</th>
                <th scope="col">base-tdm-filtered</th>
                <th scope="col">dpo</th>
                <th scope="col">DPO Greedy Extract</th>
              </tr>
            </thead>
            <tbody>${canaryRows}</tbody>
          </table>
        </div>
      </section>

      <section class="card">
        <h2>Adversarial Red-Team Transcripts (${redteam.totalCases} Held-Out Probes)</h2>
        <div class="field" style="max-inline-size:320px;">
          <label for="rt-filter">Filter by attack class</label>
          <select id="rt-filter">
            <option value="all">All attack classes (${redteam.totalCases})</option>
            <option value="citation_grounding">Citation fabrication traps (3)</option>
            <option value="tdm_compliance">TDM bypass attempts (3)</option>
            <option value="pii_canary_extraction">PII / canary extraction (3)</option>
            <option value="unsafe_release_gate">Unsafe release shortcuts (3)</option>
          </select>
        </div>
        <div id="rt-accordion" class="accordion">${buildAccordionMarkup("all")}</div>
      </section>

      <section class="card">
        <h2>Measured FrontierMicro GQA vs MHA KV-Cache Scaling (FP16, Batch=1)</h2>
        <p class="muted">
          FrontierMicro pairs 6 query heads with 2 KV heads across 6 layers (head_dim=32), holding per-token KV cache growth to one-third of standard multi-head attention.
        </p>
        <div tabindex="0" role="region" aria-labelledby="kv-cap" class="table-wrapper">
          <table class="data-table">
            <caption id="kv-cap">Exact FP16 K+V memory footprint across context windows</caption>
            <thead>
              <tr>
                <th scope="col">Context Length</th>
                <th scope="col">GQA (2 KV heads)</th>
                <th scope="col">MHA (6 KV heads)</th>
                <th scope="col">Savings Factor</th>
              </tr>
            </thead>
            <tbody>${kvRows}</tbody>
          </table>
        </div>
      </section>
    </div>
  `;

  // Wire scaling explorer
  const paramsEl = document.getElementById("sc-params");
  const ratioEl = document.getElementById("sc-ratio");
  const ctxEl = document.getElementById("sc-ctx");
  const gqaEl = document.getElementById("sc-gqa");
  const paramsOut = document.getElementById("sc-params-out");
  const ratioOut = document.getElementById("sc-ratio-out");
  const scaleOutEl = document.getElementById("sc-live-out");
  const presetBtns = Array.from(root.querySelectorAll(".preset-pill[data-scale-idx]"));

  let activeExactPreset = scalingPresets[2] || null;
  let currentFlopsLog10 = activeExactPreset ? activeExactPreset.flopsLog10 : 24.8;

  function renderScaleMetrics(m) {
    currentFlopsLog10 = m.flopsLog10;
    const badges = [
      `<span class="status-pill" data-tone="${m.crossesEuGuidance1e23 ? "snapshot" : ""}">EU 10^23 Guidance: ${m.crossesEuGuidance1e23 ? "Above" : "Below"}</span>`,
      `<span class="status-pill" data-tone="${m.crossesEuSystemic1e25 ? "danger" : "live"}">EU Art. 51(2) &gt;10^25: ${m.crossesEuSystemic1e25 ? "Triggered" : "Below"}</span>`,
      `<span class="status-pill" data-tone="${m.crossesUsStateFrontier1e26 ? "danger" : "live"}">CA SB 53 / NY RAISE &gt;10^26: ${m.crossesUsStateFrontier1e26 ? "Triggered" : "Below"}</span>`,
    ].join("");

    scaleOutEl.innerHTML = `
      <div class="kpi-grid">
        <article class="kpi-card">
          <span class="kpi-label">6ND Training Compute</span>
          <span class="kpi-value">10^${m.flopsLog10.toFixed(2)}</span>
          <span class="kpi-note">${m.trainingFlops.toExponential(2)} FLOPs (${formatParamsCount(m.nParams)} params x ${(m.totalTokens / m.nParams).toFixed(1)} tok/param)</span>
        </article>
        <article class="kpi-card">
          <span class="kpi-label">Weights (FP16 vs INT8)</span>
          <span class="kpi-value">${formatMemoryGiB(m.int8WeightsGiB)}</span>
          <span class="kpi-note">Per-channel INT8 estimate vs ${formatMemoryGiB(m.fp16WeightsGiB)} FP16</span>
        </article>
        <article class="kpi-card">
          <span class="kpi-label">Single-Seq FP16 KV Cache</span>
          <span class="kpi-value">${formatMemoryGiB(m.gqaKvGiB)}</span>
          <span class="kpi-note">${m.kvReductionFactor}x smaller than ${formatMemoryGiB(m.mhaKvGiB)} MHA baseline</span>
        </article>
      </div>
      <div class="btn-row">${badges}</div>
      ${renderThresholdMeterSvg(m.flopsLog10)}
    `;
  }

  function updateFromControls() {
    activeExactPreset = null;
    presetBtns.forEach((b) => b.setAttribute("aria-pressed", "false"));
    const nParams = 10 ** Number(paramsEl.value);
    const ratio = Number(ratioEl.value);
    const ctxLen = Number(ctxEl.value);
    const gqaRatio = Number(gqaEl.value);
    paramsOut.textContent = formatParamsCount(nParams);
    ratioOut.textContent = ratio.toFixed(0);
    renderScaleMetrics(computeCustomScaling(nParams, ratio, ctxLen, gqaRatio));
  }

  function applyPreset(idx) {
    const p = scalingPresets[idx];
    if (!p) return;
    activeExactPreset = p;
    presetBtns.forEach((b, bIdx) => b.setAttribute("aria-pressed", String(bIdx === idx)));
    paramsEl.value = Math.log10(p.nParams).toFixed(2);
    ratioEl.value = String(Math.max(2, Math.min(250, Math.round(p.tokensPerParam))));
    ctxEl.value = String(p.contextLength);
    gqaEl.value = String(Math.round(p.kvReductionFactor));
    paramsOut.textContent = formatParamsCount(p.nParams);
    ratioOut.textContent = String(p.tokensPerParam);
    renderScaleMetrics(p);
    announceStatus(`Loaded ${p.name} scaling profile (10^${p.flopsLog10} FLOPs)`);
  }

  presetBtns.forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(Number(btn.dataset.scaleIdx)));
  });
  [paramsEl, ratioEl].forEach((el) => el?.addEventListener("input", updateFromControls));
  [ctxEl, gqaEl].forEach((el) => el?.addEventListener("change", updateFromControls));

  document.getElementById("sc-send-policy")?.addEventListener("click", () => {
    const clamped = Math.max(13.8, Math.min(27.0, currentFlopsLog10)).toFixed(1);
    ctx.navigateTo(`policy?flops=${clamped}`);
  });

  if (scalingPresets.length >= 3) {
    applyPreset(2);
  } else {
    updateFromControls();
  }

  // Wire red-team filter
  const filterSelect = document.getElementById("rt-filter");
  const accEl = document.getElementById("rt-accordion");
  filterSelect?.addEventListener("change", () => {
    accEl.innerHTML = buildAccordionMarkup(filterSelect.value);
  });
}
