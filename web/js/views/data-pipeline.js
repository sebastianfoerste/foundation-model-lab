/* Stage 0 Training Data Architecture, Filtering Funnel, & Live BPE Tokenizer View */

import { announceStatus, escapeHtml, postJson } from "../api.js";

function renderTokenChips(tokData) {
  return tokData.tokens
    .map(
      (t) => `
      <span class="token-chip" data-special="${t.isSpecial}" title="Token #${t.index} · ID ${t.id} · ${t.bytes}B">
        <span>${escapeHtml(t.text === " " ? "·" : t.text)}</span>
        <small>#${t.id} (${t.bytes}B)</small>
      </span>
    `,
    )
    .join("");
}

export function renderDataPipeline(root, ctx) {
  const { bundle, live } = ctx;
  const pipe = bundle.dataPipeline;
  const funnelRows = pipe.funnel
    .map(
      (step) => `
      <tr>
        <th scope="row">${escapeHtml(step.stage)}</th>
        <td data-label="Remaining Docs" class="num">${step.docs.toLocaleString()}</td>
        <td data-label="Removed Docs" class="num">${step.dropped.toLocaleString()}</td>
      </tr>
    `,
    )
    .join("");

  const domainRows = pipe.domainSummary
    .map(
      (d) => `
      <tr>
        <th scope="row"><code>${escapeHtml(d.domain)}</code></th>
        <td data-label="Raw Train" class="num">${d.rawTrainDocs}</td>
        <td data-label="Filtered Train" class="num">${d.filteredTrainDocs}</td>
        <td data-label="Dropped" class="num">${d.droppedDocs}</td>
        <td data-label="Final Share" class="num">${d.filteredSharePct}%</td>
        <td data-label="TDM Status">${d.tdmOptOutDomain ? '<span class="status-pill" data-tone="danger">Excluded (Art. 4(3))</span>' : '<span class="status-pill" data-tone="live">Retained</span>'}</td>
      </tr>
    `,
    )
    .join("");

  const sampleTok = pipe.sampleTokenization;
  const tokPresets = pipe.tokenizerPresets || [];

  root.innerHTML = `
    <div class="view-stack">
      <section class="page-intro">
        <h1 id="main-heading" tabindex="-1">Training Data Architecture &amp; Live Byte-Level BPE Tokenizer</h1>
        <p>
          Stage 0 converts ${pipe.stats.rawTrainCount.toLocaleString()} raw synthetic records into ${pipe.stats.filteredTrainCount.toLocaleString()} clean pretraining documents through deterministic copyright opt-out enforcement, regex canary scrubbing, SHA-256 hashing, and 64-permutation MinHash LSH near-deduplication.
        </p>
      </section>

      <div class="two-col">
        <section class="card">
          <h2>Stage 0 Filtering Funnel</h2>
          <p class="muted">Validation (${pipe.stats.valCount}) and test (${pipe.stats.testCount}) splits remain stratified by template family so zero paraphrases cross partitions.</p>
          <div tabindex="0" role="region" aria-labelledby="funnel-cap" class="table-wrapper">
            <table class="data-table">
              <caption id="funnel-cap">Document counts across Stage 0 filtering gates</caption>
              <thead>
                <tr>
                  <th scope="col">Pipeline Gate</th>
                  <th scope="col">Remaining</th>
                  <th scope="col">Dropped</th>
                </tr>
              </thead>
              <tbody>${funnelRows}</tbody>
            </table>
          </div>
          <p class="subtle">
            Post-training splits: SFT (${pipe.sftCounts.train} train / ${pipe.sftCounts.val} val / ${pipe.sftCounts.test} test), DPO (${pipe.dpoCounts.train} train / ${pipe.dpoCounts.val} val / ${pipe.dpoCounts.test} test).
          </p>
        </section>

        <section class="card">
          <h2>Domain Mixture &amp; TDM Provenance Ledger</h2>
          <p class="muted">Every <code>publisher_tdm_optout</code> source is excluded prior to governed pretraining; mixture shares feed directly into the Art. 53(1)(d) summary.</p>
          <div tabindex="0" role="region" aria-labelledby="domain-cap" class="table-wrapper">
            <table class="data-table">
              <caption id="domain-cap">Corpus composition before and after governance filtering</caption>
              <thead>
                <tr>
                  <th scope="col">Domain</th>
                  <th scope="col">Raw</th>
                  <th scope="col">Filtered</th>
                  <th scope="col">Dropped</th>
                  <th scope="col">Share</th>
                  <th scope="col">Status</th>
                </tr>
              </thead>
              <tbody>${domainRows}</tbody>
            </table>
          </div>
        </section>
      </div>

      <section class="card">
        <h2>Live Byte-Level BPE Tokenizer Inspector</h2>
        <p class="muted">
          Trained from scratch with vocabulary size ${bundle.runtime.tokenizerVocabSize} and reserved chat/citation control tokens. ${live ? "Connected to live Python tokenizer endpoint." : "Precomputed BPE tokenizer snapshots available for all 3 regulatory/chat presets offline."}
        </p>
        <form id="tok-form" class="field">
          <label for="tok-input">Input text to tokenize</label>
          <textarea id="tok-input" name="text" ${live ? "" : "readonly"}>${escapeHtml(sampleTok.text)}</textarea>
          <div class="btn-row">
            <button type="submit" class="btn btn-primary" ${live ? "" : "disabled"}>Inspect Live Tokens</button>
            <button type="button" class="btn tok-preset-btn" data-preset-idx="0">Sample: Art. 53 TDM Governance</button>
            <button type="button" class="btn tok-preset-btn" data-preset-idx="1">Sample: Art. 55 Systemic Risk</button>
            <button type="button" class="btn tok-preset-btn" data-preset-idx="2">Sample: Chat Control Tokens</button>
          </div>
        </form>
        <div id="tok-metrics" class="btn-row">
          <span class="status-pill" data-tone="info">Tokens: ${sampleTok.tokenCount}</span>
          <span class="status-pill">Chars/token: ${sampleTok.charsPerToken}</span>
          <span class="status-pill">Bytes/token: ${sampleTok.bytesPerToken}</span>
        </div>
        <div id="tok-stream" class="token-stream" aria-label="Tokenized pieces">${renderTokenChips(sampleTok)}</div>
      </section>
    </div>
  `;

  const inputEl = document.getElementById("tok-input");
  const streamEl = document.getElementById("tok-stream");
  const metricsEl = document.getElementById("tok-metrics");

  function applyTokenResult(res) {
    streamEl.innerHTML = renderTokenChips(res);
    metricsEl.innerHTML = `
      <span class="status-pill" data-tone="info">Tokens: ${res.tokenCount}</span>
      <span class="status-pill">Chars/token: ${res.charsPerToken}</span>
      <span class="status-pill">Bytes/token: ${res.bytesPerToken}</span>
    `;
    announceStatus(`Tokenized ${res.tokenCount} BPE tokens`);
  }

  async function runInspect(text) {
    if (!live || !text.trim()) return;
    try {
      const res = await postJson("/api/tokenize", { text });
      applyTokenResult(res);
    } catch (err) {
      announceStatus(`Tokenization failed: ${err.message}`);
    }
  }

  document.getElementById("tok-form")?.addEventListener("submit", (e) => {
    e.preventDefault();
    runInspect(inputEl.value);
  });

  root.querySelectorAll(".tok-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = tokPresets[Number(btn.dataset.presetIdx)];
      if (!preset) return;
      inputEl.value = preset.text;
      if (live) {
        runInspect(preset.text);
      } else {
        applyTokenResult(preset);
      }
    });
  });
}
