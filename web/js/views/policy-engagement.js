/* Global AI Policy Harmonization, Interactive Simulator, Write-Once Evidence Reuse, & Advocacy Playbooks */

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

  const matrix = sim.jurisdictionMatrix;
  const regimeRows = (matrix?.regimes || [])
    .map(
      (r) => `
      <tr>
        <th scope="row">${escapeHtml(r.jurisdiction)}</th>
        <td data-label="Authority Layer">${escapeHtml(r.layer)}</td>
        <td data-label="Live Status"><span class="status-pill" data-tone="${escapeHtml(r.tone)}">${escapeHtml(r.liveStatus)}</span></td>
        <td data-label="Threshold &amp; Effective Status">${escapeHtml(r.triggerRule)} · ${escapeHtml(r.effectiveStatus)}</td>
        <td data-label="Incident &amp; Enforcement">${escapeHtml(r.incidentWindow)} · ${escapeHtml(r.penaltyOrAuthority)}</td>
      </tr>
    `,
    )
    .join("");

  const reuseRows = (matrix?.evidenceReuse || [])
    .map(
      (item) => `
      <tr>
        <th scope="row">${escapeHtml(item.asset)}</th>
        <td data-label="EU AI Act">${escapeHtml(item.eu)}</td>
        <td data-label="US States (CA SB 53 / NY RAISE)">${escapeHtml(item.usStates)}</td>
        <td data-label="US CAISI · UK AISI · ISO 42001">${escapeHtml(item.voluntaryGlobal)}</td>
      </tr>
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

      <div tabindex="0" role="region" aria-labelledby="multi-juris-cap" class="table-wrapper">
        <table class="data-table">
          <caption id="multi-juris-cap">Multi-Jurisdiction Harmonization Matrix (6 Regimes · Currency ${escapeHtml(sim.legalCurrencyDate)})</caption>
          <thead>
            <tr>
              <th scope="col">Jurisdiction / Instrument</th>
              <th scope="col">Layer</th>
              <th scope="col">Live Model Status</th>
              <th scope="col">Triggers &amp; Effective Timeline</th>
              <th scope="col">Incident Reporting &amp; Remedies</th>
            </tr>
          </thead>
          <tbody>${regimeRows}</tbody>
        </table>
      </div>

      <div class="two-col">
        <div class="card-subtle">
          <h3>EU Enforcement Timeline (${escapeHtml(sim.legalCurrencyDate)})</h3>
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
          <caption id="sim-ob-cap">Applicable EU Chapter V Statutory Obligations (Level 1)</caption>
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

      <div tabindex="0" role="region" aria-labelledby="reuse-cap" class="table-wrapper">
        <table class="data-table">
          <caption id="reuse-cap">Write-Once, Comply-Many: Mapping One Engineering Pipeline Across 6 Regimes</caption>
          <thead>
            <tr>
              <th scope="col">FrontierMicro Engineering Asset</th>
              <th scope="col">EU AI Act</th>
              <th scope="col">CA SB 53 &amp; NY RAISE Act</th>
              <th scope="col">US CAISI · UK AISI · ISO 42001</th>
            </tr>
          </thead>
          <tbody>${reuseRows}</tbody>
        </table>
      </div>

      <div class="two-col">${guidanceRows}</div>
    </div>
  `;
}

function renderPlaybookPanel(pb) {
  const optsMarkup = (pb.options || [])
    .map(
      (opt) => `
      <div class="option-card" data-recommended="${opt.recommended ? "true" : "false"}">
        <div class="btn-row">
          <strong>${escapeHtml(opt.label)}</strong>
          ${opt.recommended ? '<span class="status-pill" data-tone="live">Recommended</span>' : ""}
        </div>
        <p class="subtle">${escapeHtml(opt.stance)}</p>
        <p class="subtle"><strong>Trade-off:</strong> ${escapeHtml(opt.tradeOff)}</p>
      </div>
    `,
    )
    .join("");

  const kpiList = (pb.kpis || []).map((k) => `<li>${escapeHtml(k)}</li>`).join("");

  return `
    <div class="tabpanel-wrap view-stack">
      <div class="btn-row">
        <strong>${escapeHtml(pb.title)}</strong>
        <span class="status-pill" data-tone="info">${escapeHtml(pb.jurisdictions)}</span>
      </div>
      <div class="two-col">
        <div class="card-subtle">
          <h3>Policy Tension &amp; Engineering Impact</h3>
          <p class="subtle" style="margin-block-start:0.35rem;">${escapeHtml(pb.tensionSummary)}</p>
          <p class="subtle" style="margin-block-start:0.35rem;"><strong>Roadmap Impact:</strong> ${escapeHtml(pb.engineeringImpact)}</p>
        </div>
        <div class="card-subtle">
          <h3>Measured Lab Anchor &amp; Engagement KPIs</h3>
          <p class="subtle" style="margin-block-start:0.35rem;">${escapeHtml(pb.labEvidence)}</p>
          <ul style="margin-block:0.45rem 0; padding-inline-start:1.2rem; font-size:0.84rem; color:var(--ai-ink-muted);">${kpiList}</ul>
        </div>
      </div>
      <div class="option-grid">${optsMarkup}</div>
      <div class="card-subtle">
        <p><strong>Recommended External Position:</strong> ${escapeHtml(pb.recommendedPosition)}</p>
        <div class="btn-row" style="margin-block-start:0.65rem;">
          <button type="button" class="btn btn-primary open-playbook-brief-btn" data-pb-id="${escapeHtml(pb.id)}">Inspect / Export Executive Brief</button>
        </div>
      </div>
    </div>
  `;
}

export function renderPolicyWorkbench(root, ctx) {
  const { bundle, live, openArtifactDialog, routeQuery } = ctx;
  const defSim = bundle.policy.defaultSimulation;
  const kpiFw = bundle.policy.kpiFramework;
  const playbooks = bundle.policy.advocacyPlaybooks || [];
  const reports = bundle.reports;

  const qFlopsRaw = routeQuery?.get("flops");
  const qFlopsParsed = qFlopsRaw !== null ? Number(qFlopsRaw) : NaN;
  const initialFlops = Number.isFinite(qFlopsParsed) ? Math.max(13.8, Math.min(27.0, Number(qFlopsParsed.toFixed(1)))) : 25.2;
  const initialSim =
    initialFlops !== 25.2
      ? clientSimulatePolicy(
          {
            training_flops_exp: initialFlops,
            open_weight: false,
            tdm_opt_out_pct: 18.0,
            eu_market_date: "post_aug_2026",
            red_team_pass_rate: defSim.inputs.redTeamPassRate,
            serves_high_risk_downstream: true,
            commission_designated_systemic: false,
            annual_revenue_over_500m: true,
          },
          bundle.evals.tdmAblation,
        )
      : defSim;

  const playbookTabs = playbooks
    .map(
      (pb, idx) => `
      <button type="button" role="tab" id="pb-tab-${escapeHtml(pb.id)}" aria-selected="${idx === 0 ? "true" : "false"}" ${idx === 0 ? "focusgroupstart" : ""} tabindex="${idx === 0 ? "0" : "-1"}" data-panel="pb-panel-${escapeHtml(pb.id)}">${escapeHtml(pb.shortTitle)}</button>
    `,
    )
    .join("");

  const playbookPanels = playbooks
    .map(
      (pb, idx) => `
      <div id="pb-panel-${escapeHtml(pb.id)}" role="tabpanel" aria-labelledby="pb-tab-${escapeHtml(pb.id)}" ${idx === 0 ? 'tabindex="0"' : 'hidden="until-found"'}>
        ${renderPlaybookPanel(pb)}
      </div>
    `,
    )
    .join("");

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
        <h1 id="main-heading" tabindex="-1">Global AI Policy Harmonization &amp; Technical Engagement Playbooks</h1>
        <p>
          Translates training compute, corporate scale, licensing, TDM opt-outs, market dates, and red-team pass rates across EU AI Act (Reg. (EU) 2024/1689 &amp; 2026/1744), California SB 53 (TFAIA), New York RAISE Act (Ch. 96 Laws of 2026), US Federal (EO 14179 / NIST CAISI), UK AISI, and ISO/IEC 42001 (verified 10 December 2026).
        </p>
      </section>

      <section class="card">
        <h2>Interactive Multi-Jurisdiction Model-Roadmap Simulator</h2>
        <form id="sim-form" class="view-stack">
          <div class="field-grid">
            <div class="field">
              <label for="sim-flops">Training compute: <output id="sim-flops-out">10^${initialFlops.toFixed(1)} FLOPs</output></label>
              <input id="sim-flops" type="range" min="13.8" max="27.0" step="0.1" value="${initialFlops.toFixed(1)}">
              <span class="field-hint">EU Art. 51(2) &gt;10^25 · CA SB 53 &amp; NY RAISE &gt;10^26 FLOPs.</span>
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
            <label class="checkbox-row" for="sim-rev">
              <input id="sim-rev" type="checkbox" checked>
              <span>Annual gross revenue &gt; $500M (CA SB 53 / NY RAISE large frontier tier)</span>
            </label>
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

        <div id="sim-output" aria-live="polite">${renderSimResult(initialSim)}</div>
      </section>

      <section class="card">
        <h2>Interactive Advocacy Position &amp; Policy Trade-Off Playbooks</h2>
        <p class="muted">
          Co-designed policy options and external advocacy stances balancing research engineering velocity against multi-jurisdiction statutory demands.
        </p>
        <div class="tabs" data-tabgroup="playbooks">
          <div class="tablist" role="tablist" focusgroup="tablist nomemory" aria-label="Advocacy trade-off playbooks">
            ${playbookTabs}
          </div>
          ${playbookPanels}
        </div>
      </section>

      <section class="card">
        <h2>Auto-Generated Regulatory Artifacts (Bound to Real Checksums)</h2>
        <div class="tabs" data-tabgroup="artifacts">
          <div class="tablist" role="tablist" focusgroup="tablist nomemory" aria-label="Generated regulatory reports">
            <button type="button" role="tab" id="tab-art53" aria-selected="true" focusgroupstart tabindex="0" data-panel="panel-art53">Art. 53(1)(d) Training Summary</button>
            <button type="button" role="tab" id="tab-annexxi" aria-selected="false" tabindex="-1" data-panel="panel-annexxi">Annex XI Technical Doc</button>
            <button type="button" role="tab" id="tab-card" aria-selected="false" tabindex="-1" data-panel="panel-card">Model Card</button>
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
  const revEl = document.getElementById("sim-rev");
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
      annual_revenue_over_500m: Boolean(revEl.checked),
    };

    try {
      const sim = live
        ? await postJson("/api/policy/simulate", payload)
        : clientSimulatePolicy(payload, bundle.evals.tdmAblation);
      outEl.innerHTML = renderSimResult(sim);
      announceStatus(`Updated global AI policy classification: ${sim.classification.systemicReason}`);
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
  [dateEl, revEl, ossEl, hrEl, desigEl].forEach((el) => {
    el?.addEventListener("change", updateSimulation);
  });

  if (initialFlops !== 25.2 && live) {
    updateSimulation();
  }

  // Wire independent WAI-ARIA tab groups (Playbooks + Artifacts)
  root.querySelectorAll(".tabs").forEach((tabContainer) => {
    const tabButtons = Array.from(tabContainer.querySelectorAll('.tablist button[data-panel]'));
    const panels = Array.from(tabContainer.querySelectorAll('[role="tabpanel"]'));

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
  });

  // Wire modal triggers (Executive Briefs + Regulatory Reports)
  root.querySelectorAll(".open-playbook-brief-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pb = playbooks.find((x) => x.id === btn.dataset.pbId);
      if (pb) openArtifactDialog(`Executive Brief: ${pb.title}`, pb.briefMarkdown, `${pb.id}_brief.md`);
    });
  });

  const docMap = {
    art53: { title: "EU AI Act Art. 53(1)(d) Training Data Summary", text: bundle.reports.art53Summary, file: "art53_training_data_summary.md" },
    annexxi: { title: "EU AI Act Annex XI Technical Documentation", text: bundle.reports.annexXiDoc, file: "annex_xi_technical_doc.md" },
    card: { title: "Model Card: FrontierMicro-2.6M", text: bundle.reports.modelCard, file: "model_card.md" },
  };
  root.querySelectorAll(".open-modal-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const item = docMap[btn.dataset.doc];
      if (item) openArtifactDialog(item.title, item.text, item.file);
    });
  });
}
