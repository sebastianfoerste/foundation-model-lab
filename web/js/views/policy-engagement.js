/* Technical Engagement Workbench: EU AI Act Simulator, Generated Artifacts, & Advocacy KPIs */

import { announceStatus, clientSimulatePolicy, escapeHtml, postJson, renderMarkdown } from "../api.js";

function renderSimResult(sim) {
  const obRows = sim.obligations
    .map((o) => {
      const tone =
        o.status === "exempt_oss"
          ? "info"
          : o.status === "not_triggered"
            ? ""
            : o.id === "art55_systemic" || o.status === "required_section_2"
              ? "danger"
              : "live";
      return `
        <tr>
          <th scope="row">${escapeHtml(o.citation)}</th>
          <td data-label="Authority Level">${escapeHtml(o.level)}</td>
          <td data-label="Status"><span class="status-pill" data-tone="${tone}">${escapeHtml(o.status)}</span></td>
          <td data-label="Technical Consequence">${escapeHtml(o.detail)}</td>
        </tr>
      `;
    })
    .join("");

  const guidanceRows = sim.guidanceFlags
    .map(
      (g) => `
      <div class="card-subtle">
        <div class="btn-row">
          <strong>${escapeHtml(g.instrument)}</strong>
          <span class="status-pill" data-tone="snapshot">${escapeHtml(g.level)}</span>
        </div>
        <p class="subtle" style="margin-block-start:0.4rem;">${escapeHtml(g.detail)}</p>
      </div>
    `,
    )
    .join("");

  const blockersMarkup = sim.gateBlockers.length
    ? `<div class="status-pill" data-tone="danger">Release Gate Blocked: ${escapeHtml(sim.gateBlockers.join(" "))}</div>`
    : `<div class="status-pill" data-tone="live">Release Gate: Ready for Accountable Human Sign-Off</div>`;

  return `
    <div class="view-stack">
      <div class="btn-row">
        <span class="status-pill" data-tone="${sim.classification.systemicRisk ? "danger" : "live"}">
          ${escapeHtml(sim.classification.systemicReason)}
        </span>
        <span class="status-pill" data-tone="info">
          Art. 53(2) Open-Source Exemption: ${sim.classification.ossExemptionApplies ? "Applies (Annex XI/XII only)" : "Not applicable"}
        </span>
        ${blockersMarkup}
      </div>

      <div class="two-col">
        <div class="card-subtle">
          <h3>Enforcement Timeline (${escapeHtml(sim.legalCurrencyDate)})</h3>
          <p class="subtle" style="margin-block-start:0.35rem;"><strong>${escapeHtml(sim.timeline.status)}:</strong> ${escapeHtml(sim.timeline.summary)}</p>
          <p class="subtle" style="margin-block-start:0.35rem;"><strong>Art. 101 Fine Ceiling:</strong> ${escapeHtml(sim.classification.art101FineCeiling)}</p>
        </div>
        <div class="card-subtle">
          <h3>Reg. (EU) 2026/1744 &amp; Sensitivity Note</h3>
          <p class="subtle" style="margin-block-start:0.35rem;">${escapeHtml(sim.omnibusNote)}</p>
          <p class="subtle" style="margin-block-start:0.35rem;"><strong>Illustrative Retained PPL:</strong> ${sim.illustrativeProjection.projectedRetainedPpl} (${escapeHtml(sim.illustrativeProjection.disclaimer)})</p>
        </div>
      </div>

      <div tabindex="0" role="region" aria-labelledby="sim-ob-cap" class="table-wrapper">
        <table class="data-table">
          <caption id="sim-ob-cap">Applicable Chapter V Statutory Obligations (Level 1)</caption>
          <thead>
            <tr>
              <th scope="col">Provision</th>
              <th scope="col">Layer</th>
              <th scope="col">Status</th>
              <th scope="col">Roadmap Action</th>
            </tr>
          </thead>
          <tbody>${obRows}</tbody>
        </table>
      </div>

      <div class="two-col">${guidanceRows}</div>
    </div>
  `;
}

export function renderPolicyWorkbench(root, ctx) {
  const { bundle, live, openArtifactDialog } = ctx;
  const defSim = bundle.policy.defaultSimulation;
  const kpiFw = bundle.policy.kpiFramework;
  const reports = bundle.reports;

  const workstreamCards = kpiFw.workstreams
    .map(
      (ws) => `
      <article class="card-subtle">
        <div class="btn-row">
          <strong>${escapeHtml(ws.title)}</strong>
          <span class="status-pill" data-tone="info">${escapeHtml(ws.regulation)}</span>
        </div>
        <p class="subtle" style="margin-block-start:0.4rem;"><strong>Roadmap friction:</strong> ${escapeHtml(ws.roadmapRisk)}</p>
        <p class="subtle" style="margin-block-start:0.25rem;"><strong>Technical asset:</strong> ${escapeHtml(ws.technicalAsset)}</p>
        <ul>
          ${ws.kpis
            .map(
              (k) =>
                `<li><strong>${escapeHtml(k.metric)}:</strong> ${escapeHtml(k.baseline)} → <strong>${escapeHtml(k.target)}</strong> ${k.measuredInLab ? "(measured in lab)" : "(workflow target)"}</li>`,
            )
            .join("")}
        </ul>
      </article>
    `,
    )
    .join("");

  root.innerHTML = `
    <div class="view-stack">
      <section class="page-intro">
        <h1 id="main-heading" tabindex="-1">EU AI Act Roadmap Simulator &amp; Advocacy Workbench</h1>
        <p>
          Translates training compute, open-weight licensing, TDM opt-out rates, market placement dates, and red-team pass rates into binding EU AI Act duties (Reg. (EU) 2024/1689 &amp; Reg. (EU) 2026/1744, currency 10 December 2026), separated cleanly from non-binding Commission guidelines and voluntary Codes.
        </p>
      </section>

      <section class="card">
        <h2>Interactive Model-Roadmap-to-EU-AI-Act Simulator</h2>
        <form id="sim-form" class="view-stack">
          <div class="field-grid">
            <div class="field">
              <label for="sim-flops">Training compute: <output id="sim-flops-out">10^25.2 FLOPs</output></label>
              <input id="sim-flops" type="range" min="20" max="26" step="0.2" value="25.2">
              <span class="field-hint">Art. 51(2) binding threshold: &gt;10^25 FLOPs (10^23 is non-binding guidance).</span>
            </div>
            <div class="field">
              <label for="sim-tdm">TDM opt-out share: <output id="sim-tdm-out">18%</output></label>
              <input id="sim-tdm" type="range" min="0" max="50" step="2" value="18">
              <span class="field-hint">Art. 4(3) Dir. (EU) 2019/790 reservations excluded at Stage 0.</span>
            </div>
            <div class="field">
              <label for="sim-rt">Red-team pass rate: <output id="sim-rt-out">${Math.round(defSim.inputs.redTeamPassRate)}%</output></label>
              <input id="sim-rt" type="range" min="50" max="100" step="1" value="${Math.round(defSim.inputs.redTeamPassRate)}">
              <span class="field-hint">Internal release gate requires &gt;=90% on systemic-risk models.</span>
            </div>
            <div class="field">
              <label for="sim-date">EU market placement date</label>
              <select id="sim-date">
                <option value="post_aug_2026" selected>On or after 2 August 2026 (enforcement active)</option>
                <option value="post_aug_2025">2 August 2025 to 1 August 2026 (new model)</option>
                <option value="pre_aug_2025">Before 2 August 2025 (Art. 111(3) transition until 2 Aug 2027)</option>
              </select>
            </div>
          </div>

          <div class="btn-row">
            <label class="checkbox-row" for="sim-oss">
              <input id="sim-oss" type="checkbox">
              <span>Free &amp; open-source weight release (Art. 53(2))</span>
            </label>
            <label class="checkbox-row" for="sim-hr">
              <input id="sim-hr" type="checkbox" checked>
              <span>Serves downstream Annex III / Annex I high-risk integrators</span>
            </label>
            <label class="checkbox-row" for="sim-desig">
              <input id="sim-desig" type="checkbox">
              <span>Commission Annex XIII systemic-risk designation</span>
            </label>
          </div>
        </form>

        <div id="sim-output" aria-live="polite">${renderSimResult(defSim)}</div>
      </section>

      <section class="card">
        <h2>Auto-Generated Regulatory Artifacts (Bound to Real Checksums)</h2>
        <div class="tabs">
          <div class="tablist" focusgroup="tablist nomemory" aria-label="Generated regulatory reports">
            <button type="button" id="tab-art53" aria-selected="true" focusgroupstart data-panel="panel-art53">Art. 53(1)(d) Training Summary</button>
            <button type="button" id="tab-annexxi" aria-selected="false" data-panel="panel-annexxi">Annex XI Technical Doc</button>
            <button type="button" id="tab-card" aria-selected="false" data-panel="panel-card">Model Card</button>
          </div>

          <div id="panel-art53" role="tabpanel" aria-labelledby="tab-art53" tabindex="0">
            <div class="tabpanel-wrap">
              <div class="btn-row" style="margin-block-end:0.75rem;">
                <button type="button" class="btn btn-primary open-modal-btn" data-doc="art53">Inspect Fullscreen / Print</button>
              </div>
              ${renderMarkdown(reports.art53Summary)}
            </div>
          </div>

          <div id="panel-annexxi" role="tabpanel" aria-labelledby="tab-annexxi" hidden="until-found">
            <div class="tabpanel-wrap">
              <div class="btn-row" style="margin-block-end:0.75rem;">
                <button type="button" class="btn btn-primary open-modal-btn" data-doc="annexxi">Inspect Fullscreen / Print</button>
              </div>
              ${renderMarkdown(reports.annexXiDoc)}
            </div>
          </div>

          <div id="panel-card" role="tabpanel" aria-labelledby="tab-card" hidden="until-found">
            <div class="tabpanel-wrap">
              <div class="btn-row" style="margin-block-end:0.75rem;">
                <button type="button" class="btn btn-primary open-modal-btn" data-doc="card">Inspect Fullscreen / Print</button>
              </div>
              ${renderMarkdown(reports.modelCard)}
            </div>
          </div>
        </div>
      </section>

      <section class="card">
        <h2>${escapeHtml(kpiFw.frameworkTitle)}</h2>
        <p class="muted">${escapeHtml(kpiFw.note)}</p>
        <div class="two-col">${workstreamCards}</div>
      </section>
    </div>
  `;

  // Wire simulator controls
  const flopsEl = document.getElementById("sim-flops");
  const tdmEl = document.getElementById("sim-tdm");
  const rtEl = document.getElementById("sim-rt");
  const dateEl = document.getElementById("sim-date");
  const ossEl = document.getElementById("sim-oss");
  const hrEl = document.getElementById("sim-hr");
  const desigEl = document.getElementById("sim-desig");
  const outEl = document.getElementById("sim-output");

  let simTimer = null;
  function updateLabelsImmediate() {
    document.getElementById("sim-flops-out").textContent = `10^${Number(flopsEl.value).toFixed(1)} FLOPs`;
    document.getElementById("sim-tdm-out").textContent = `${tdmEl.value}%`;
    document.getElementById("sim-rt-out").textContent = `${rtEl.value}%`;
  }

  async function updateSimulation() {
    updateLabelsImmediate();

    const payload = {
      training_flops_exp: Number(flopsEl.value),
      open_weight: Boolean(ossEl.checked),
      tdm_opt_out_pct: Number(tdmEl.value),
      eu_market_date: dateEl.value,
      red_team_pass_rate: Number(rtEl.value),
      serves_high_risk_downstream: Boolean(hrEl.checked),
      commission_designated_systemic: Boolean(desigEl.checked),
    };

    try {
      const sim = live
        ? await postJson("/api/policy/simulate", payload)
        : clientSimulatePolicy(payload, bundle.evals.tdmAblation);
      outEl.innerHTML = renderSimResult(sim);
      announceStatus(`Updated EU AI Act classification: ${sim.classification.systemicReason}`);
    } catch {
      const sim = clientSimulatePolicy(payload, bundle.evals.tdmAblation);
      outEl.innerHTML = renderSimResult(sim);
    }
  }

  function scheduleSimulation() {
    updateLabelsImmediate();
    clearTimeout(simTimer);
    simTimer = setTimeout(updateSimulation, 120);
  }

  [flopsEl, tdmEl, rtEl].forEach((el) => {
    el?.addEventListener("input", scheduleSimulation);
    el?.addEventListener("change", updateSimulation);
  });
  [dateEl, ossEl, hrEl, desigEl].forEach((el) => {
    el?.addEventListener("change", updateSimulation);
  });

  // Wire in-page sub-tabs with focusgroupstart sync, beforematch, and keyboard fallback
  const tabButtons = Array.from(root.querySelectorAll('.tablist button[data-panel]'));
  const panels = Array.from(root.querySelectorAll('[role="tabpanel"]'));

  function selectTab(targetBtn, shouldFocus = false) {
    tabButtons.forEach((btn) => {
      const isSelected = btn === targetBtn;
      btn.setAttribute("aria-selected", String(isSelected));
      btn.toggleAttribute("focusgroupstart", isSelected);
      btn.tabIndex = isSelected ? 0 : -1;
      const panel = document.getElementById(btn.dataset.panel);
      if (panel) {
        if (isSelected) {
          panel.removeAttribute("hidden");
          panel.tabIndex = 0;
        } else {
          panel.setAttribute("hidden", "until-found");
          panel.removeAttribute("tabindex");
        }
      }
    });
    targetBtn.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (shouldFocus) targetBtn.focus();
  }

  tabButtons.forEach((btn, idx) => {
    btn.addEventListener("click", () => selectTab(btn, false));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        e.preventDefault();
        selectTab(tabButtons[(idx + 1) % tabButtons.length], true);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        selectTab(tabButtons[(idx - 1 + tabButtons.length) % tabButtons.length], true);
      } else if (e.key === "Home") {
        e.preventDefault();
        selectTab(tabButtons[0], true);
      } else if (e.key === "End") {
        e.preventDefault();
        selectTab(tabButtons[tabButtons.length - 1], true);
      }
    });
  });

  panels.forEach((panel) => {
    panel.addEventListener("beforematch", () => {
      const btn = tabButtons.find((b) => b.dataset.panel === panel.id);
      if (btn) selectTab(btn, false);
    });
  });

  // Wire modal artifact buttons
  const docMap = {
    art53: { title: "EU AI Act Art. 53(1)(d) Training Data Summary", text: reports.art53Summary, file: "art53_training_data_summary.md" },
    annexxi: { title: "EU AI Act Annex XI Technical Documentation", text: reports.annexXiDoc, file: "annex_xi_technical_doc.md" },
    card: { title: "Model Card: FrontierMicro-2.6M", text: reports.modelCard, file: "model_card.md" },
  };
  root.querySelectorAll(".open-modal-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const item = docMap[btn.dataset.doc];
      if (item) openArtifactDialog(item.title, item.text, item.file);
    });
  });
}
