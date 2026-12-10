/* Stage 3 & 4 View: Carlini Canary Memorization, Red-Teaming, INT8 Quantization, & Calibration */

import { escapeHtml } from "../api.js";
import { renderGroupedBarChart } from "../charts.js";

export function renderSafetyAndQuant(root, ctx) {
  const { bundle } = ctx;
  const canaries = bundle.safety.canaries;
  const redteam = bundle.safety.redTeam;
  const quant = bundle.quantization;
  const parity = bundle.evals.quantizationParity;
  const prefs = bundle.evals.preferences;
  const cal = bundle.evals.calibration;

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
        <h1 id="main-heading" tabindex="-1">Evaluations, Memorization Probes &amp; INT8 Serving Parity</h1>
        <p>
          Empirical verification across Stage 3 safety evaluations and Stage 4 per-channel INT8 weight compression (${quant.linearCompressionRatio}x linear layer storage reduction).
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
        <h2>GQA vs MHA KV-Cache Memory Scaling (FP16, Batch=1)</h2>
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

  const filterSelect = document.getElementById("rt-filter");
  const accEl = document.getElementById("rt-accordion");
  filterSelect?.addEventListener("change", () => {
    accEl.innerHTML = buildAccordionMarkup(filterSelect.value);
  });
}
