/* Interactive Live PyTorch Checkpoint Playground & Next-Token Probability Inspector */

import { announceStatus, escapeHtml, postJson } from "../api.js";

function renderTraceInspector(trace, title) {
  if (!trace || !trace.length) {
    return `<p class="subtle">No next-token trace recorded.</p>`;
  }
  const items = trace
    .slice(0, 8)
    .map((step) => {
      const bars = step.topCandidates
        .map(
          (c) => `
          <div class="prob-bar-row">
            <span>${escapeHtml(c.piece === "\n" ? "\\n" : c.piece)}</span>
            <div class="prob-bar-track"><div class="prob-bar-fill" style="inline-size:${Math.round(c.prob * 100)}%"></div></div>
            <span>${(c.prob * 100).toFixed(1)}%</span>
          </div>
        `,
        )
        .join("");
      return `
        <details>
          <summary>
            <span>Step ${step.step + 1}:</span>
            <code>${escapeHtml(step.chosenPiece === "\n" ? "\\n" : step.chosenPiece)}</code>
            <span class="subtle">(${(step.chosenProb * 100).toFixed(1)}%)</span>
          </summary>
          <div class="details-body">${bars}</div>
        </details>
      `;
    })
    .join("");
  return `
    <h3>${escapeHtml(title)} · Top-5 Next-Token Probabilities</h3>
    <div class="accordion">${items}</div>
  `;
}

export function renderPlayground(root, ctx) {
  const { bundle, live } = ctx;
  const presets = bundle.playgroundPresets;
  const snapshots = bundle.playgroundSnapshots || {};
  const ckpts = bundle.checkpoints;

  const presetOptions = presets
    .map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.label)}</option>`)
    .join("");

  const ckptOptionsAll = (selected) =>
    ckpts
      .map((c) => `<option value="${escapeHtml(c.name)}" ${c.name === selected ? "selected" : ""}>${escapeHtml(c.name)} (${escapeHtml(c.stage)})</option>`)
      .join("");

  root.innerHTML = `
    <div class="view-stack">
      <section class="page-intro">
        <h1 id="main-heading" tabindex="-1">Live PyTorch Checkpoint Comparison Lab</h1>
        <p>
          Compare two checkpoints side-by-side on identical prompts and inspect exact softmax next-token distributions from the ${live ? `live PyTorch (${ctx.health?.device?.toUpperCase() || "CPU/MPS"}) engine` : "recorded PyTorch snapshot suite (start FastAPI server for free-form prompts)"}.
        </p>
      </section>

      <section class="card">
        <h2>Prompt &amp; Decoding Controls</h2>
        <form id="pg-form" class="view-stack">
          <div class="field-grid">
            <div class="field">
              <label for="pg-preset">Curated DeepMind / EU AI Act preset</label>
              <select id="pg-preset">${presetOptions}</select>
            </div>
            <div class="field">
              <label for="pg-ckpt-a">Checkpoint A (Left)</label>
              <select id="pg-ckpt-a" name="checkpoint_a">${ckptOptionsAll("base-tdm-filtered")}</select>
            </div>
            <div class="field">
              <label for="pg-ckpt-b">Checkpoint B (Right)</label>
              <select id="pg-ckpt-b" name="checkpoint_b">${ckptOptionsAll("dpo")}</select>
            </div>
            <div class="field">
              <label for="pg-format">Prompt formatting mode</label>
              <select id="pg-format" name="chat_format" ${live ? "" : "disabled"}>
                <option value="auto" selected>Auto (raw on base, chat tags on SFT/DPO/INT8)</option>
                <option value="chat">Force chat tags (&lt;system&gt;/&lt;user&gt;/&lt;assistant&gt;)</option>
                <option value="raw">Force raw continuation</option>
              </select>
            </div>
          </div>

          <div class="field">
            <label for="pg-prompt">Prompt text</label>
            <textarea id="pg-prompt" name="prompt" ${live ? "" : "readonly"}>${escapeHtml(presets[0].prompt)}</textarea>
            ${live ? "" : '<span class="field-hint">Static snapshot mode plays precomputed completions across all 6 presets and all 5 checkpoints (including base-full vs base-tdm-filtered).</span>'}
          </div>

          <div class="field-grid">
            <div class="field">
              <label for="pg-temp">Temperature: <output id="pg-temp-out">0.0</output></label>
              <input id="pg-temp" type="range" min="0" max="1.0" step="0.1" value="0.0" ${live ? "" : "disabled"}>
              <span class="field-hint">0.0 uses deterministic greedy decoding.</span>
            </div>
            <div class="field">
              <label for="pg-topp">Top-p nucleus: <output id="pg-topp-out">0.90</output></label>
              <input id="pg-topp" type="range" min="0.5" max="1.0" step="0.05" value="0.9" ${live ? "" : "disabled"}>
            </div>
            <div class="field">
              <label for="pg-max">Max new tokens: <output id="pg-max-out">120</output></label>
              <input id="pg-max" type="range" min="40" max="160" step="8" value="120" ${live ? "" : "disabled"}>
            </div>
          </div>

          <div class="btn-row">
            <button type="submit" id="pg-run-btn" class="btn btn-primary">
              ${live ? "Run Live PyTorch Comparison" : "View Recorded Snapshot Comparison"}
            </button>
          </div>
        </form>
      </section>

      <section id="pg-results" class="card" aria-live="polite">
        <h2>Side-by-Side Completions</h2>
        <div class="compare-grid">
          <div class="view-stack">
            <div class="btn-row">
              <strong>Left: <code id="left-title">Ready</code></strong>
              <span id="left-meta" class="status-pill">Pending</span>
            </div>
            <div id="left-output" class="completion-box">Loading comparison…</div>
            <div id="left-trace"></div>
          </div>

          <div class="view-stack">
            <div class="btn-row">
              <strong>Right: <code id="right-title">Ready</code></strong>
              <span id="right-meta" class="status-pill" data-tone="live">Pending</span>
            </div>
            <div id="right-output" class="completion-box">Loading comparison…</div>
            <div id="right-trace"></div>
          </div>
        </div>
      </section>
    </div>
  `;

  const presetEl = document.getElementById("pg-preset");
  const ckptAEl = document.getElementById("pg-ckpt-a");
  const ckptBEl = document.getElementById("pg-ckpt-b");
  const promptEl = document.getElementById("pg-prompt");
  const tempEl = document.getElementById("pg-temp");
  const toppEl = document.getElementById("pg-topp");
  const maxEl = document.getElementById("pg-max");

  tempEl?.addEventListener("input", () => {
    document.getElementById("pg-temp-out").textContent = Number(tempEl.value).toFixed(1);
  });
  toppEl?.addEventListener("input", () => {
    document.getElementById("pg-topp-out").textContent = Number(toppEl.value).toFixed(2);
  });
  maxEl?.addEventListener("input", () => {
    document.getElementById("pg-max-out").textContent = maxEl.value;
  });

  function applySideResult(side, item, labelSuffix) {
    document.getElementById(`${side}-title`).textContent = `${item.checkpoint} (${item.mode}${labelSuffix})`;
    document.getElementById(`${side}-meta`).textContent = `${item.generatedTokens} tok · ${item.latencyMs} ms · ${item.tokensPerSec} tok/s · ${(item.kvCacheBytesFp16 / 1024).toFixed(1)} KiB KV`;
    document.getElementById(`${side}-output`).textContent = item.output || "(empty output)";
    document.getElementById(`${side}-trace`).innerHTML = renderTraceInspector(item.trace, item.checkpoint);
  }

  function renderSnapshotSelection() {
    const presetSnapshots = snapshots[presetEl.value];
    if (!presetSnapshots) return;
    const left = presetSnapshots[ckptAEl.value] || presetSnapshots["base-tdm-filtered"];
    const right = presetSnapshots[ckptBEl.value] || presetSnapshots["dpo"];
    if (left) applySideResult("left", left, " · snapshot");
    if (right) applySideResult("right", right, " · snapshot");
    announceStatus(`Displayed recorded snapshot comparison for ${presetEl.value}.`);
  }

  presetEl?.addEventListener("change", () => {
    const found = presets.find((p) => p.id === presetEl.value);
    if (found) promptEl.value = found.prompt;
    if (!live) renderSnapshotSelection();
  });

  [ckptAEl, ckptBEl].forEach((el) => {
    el?.addEventListener("change", () => {
      if (!live) renderSnapshotSelection();
    });
  });

  async function runCompare() {
    if (!live) {
      renderSnapshotSelection();
      return;
    }
    const btn = document.getElementById("pg-run-btn");
    const resultsEl = document.getElementById("pg-results");
    btn.disabled = true;
    btn.textContent = "Generating…";
    if (resultsEl) resultsEl.dataset.generating = "true";
    try {
      const data = await postJson("/api/compare", {
        checkpoint_a: ckptAEl.value,
        checkpoint_b: ckptBEl.value,
        prompt: promptEl.value,
        max_new_tokens: Number(maxEl.value),
        temperature: Number(tempEl.value),
        top_p: Number(toppEl.value),
        chat_format: document.getElementById("pg-format").value,
      });

      applySideResult("left", data.left, "");
      applySideResult("right", data.right, "");
      announceStatus(`Generated ${data.left.generatedTokens} and ${data.right.generatedTokens} tokens for comparison.`);
    } catch (err) {
      announceStatus(`Comparison failed: ${err.message}`);
    } finally {
      if (resultsEl) delete resultsEl.dataset.generating;
      btn.disabled = false;
      btn.textContent = "Run Live PyTorch Comparison";
    }
  }

  document.getElementById("pg-form")?.addEventListener("submit", (e) => {
    e.preventDefault();
    runCompare();
  });

  if (live) {
    runCompare();
  } else {
    renderSnapshotSelection();
  }
}
