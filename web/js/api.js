/* Client API wrapper with live PyTorch backend detection and static snapshot fallback. */

export function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function formatCompactNumber(num) {
  const n = Number(num);
  if (!Number.isFinite(n)) return String(num ?? "");
  if (Math.abs(n) >= 1000) return `${(n / 1000).toFixed(1)}k`;
  if (Number.isInteger(n)) return String(n);
  return n >= 100 ? n.toFixed(0) : n.toFixed(2).replace(/\.00$/, "");
}

function formatInlineMarkdown(escapedText) {
  return escapedText
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\$10\^\{(\d+)\}\$/g, "10^$1");
}

export function renderMarkdown(md) {
  const lines = String(md ?? "").replace(/\r\n/g, "\n").split("\n");
  const html = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed) {
      i++;
      continue;
    }

    if (trimmed.startsWith("```")) {
      const codeLines = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(escapeHtml(lines[i]));
        i++;
      }
      i++;
      html.push(`<pre class="md-code"><code>${codeLines.join("\n")}</code></pre>`);
      continue;
    }

    if (trimmed.startsWith("### ")) {
      html.push(`<h4>${formatInlineMarkdown(escapeHtml(trimmed.slice(4)))}</h4>`);
      i++;
      continue;
    }
    if (trimmed.startsWith("## ")) {
      html.push(`<h3>${formatInlineMarkdown(escapeHtml(trimmed.slice(3)))}</h3>`);
      i++;
      continue;
    }
    if (trimmed.startsWith("# ")) {
      html.push(`<h2>${formatInlineMarkdown(escapeHtml(trimmed.slice(2)))}</h2>`);
      i++;
      continue;
    }

    if (trimmed.startsWith("|") && i + 1 < lines.length && /^\|\s*[-:]+/.test(lines[i + 1].trim())) {
      const parseCells = (row) =>
        row
          .trim()
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split("|")
          .map((c) => c.trim());
      const headers = parseCells(trimmed);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        bodyRows.push(parseCells(lines[i].trim()));
        i++;
      }
      const headHtml = headers.map((h) => `<th scope="col">${formatInlineMarkdown(escapeHtml(h))}</th>`).join("");
      const bodyHtml = bodyRows
        .map((cells) => {
          const tds = cells
            .map((c, idx) =>
              idx === 0
                ? `<th scope="row">${formatInlineMarkdown(escapeHtml(c))}</th>`
                : `<td data-label="${escapeHtml(headers[idx] || "")}">${formatInlineMarkdown(escapeHtml(c))}</td>`,
            )
            .join("");
          return `<tr>${tds}</tr>`;
        })
        .join("");
      html.push(
        `<div tabindex="0" role="region" aria-label="Artifact table" class="table-wrapper"><table class="data-table"><thead><tr>${headHtml}</tr></thead><tbody>${bodyHtml}</tbody></table></div>`,
      );
      continue;
    }

    if (/^[-*]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        items.push(`<li>${formatInlineMarkdown(escapeHtml(lines[i].trim().replace(/^[-*]\s+/, "")))}</li>`);
        i++;
      }
      html.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    if (/^\d+\.\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(`<li>${formatInlineMarkdown(escapeHtml(lines[i].trim().replace(/^\d+\.\s+/, "")))}</li>`);
        i++;
      }
      html.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    const para = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].trim().startsWith("#") &&
      !lines[i].trim().startsWith("```") &&
      !lines[i].trim().startsWith("|") &&
      !/^[-*]\s+/.test(lines[i].trim()) &&
      !/^\d+\.\s+/.test(lines[i].trim())
    ) {
      para.push(formatInlineMarkdown(escapeHtml(lines[i].trim())));
      i++;
    }
    html.push(`<p>${para.join(" ")}</p>`);
  }

  return `<div class="md-doc">${html.join("")}</div>`;
}

export function announceStatus(message) {
  const region = document.getElementById("status-announcer");
  if (!region) return;
  region.textContent = "";
  requestAnimationFrame(() => {
    region.textContent = message;
  });
}

export async function loadRuntimeState() {
  const host = window.location.hostname || "";
  const isKnownStaticHost =
    window.location.protocol === "file:" ||
    host.endsWith(".github.io") ||
    host.endsWith(".web.app") ||
    host.endsWith(".firebaseapp.com");

  let live = false;
  let health = null;
  if (!isKnownStaticHost) {
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      if (res.ok) {
        health = await res.json();
        live = health?.engine === "live_pytorch";
      }
    } catch {
      live = false;
    }
  }

  let bundle = null;
  if (live) {
    const res = await fetch("/api/bundle", { cache: "no-store" });
    if (res.ok) {
      bundle = await res.json();
    }
  }
  if (!bundle) {
    const res = await fetch("./data/run_bundle.json", { cache: "no-store" });
    if (!res.ok) {
      throw new Error("Failed to load run_bundle.json");
    }
    bundle = await res.json();
  }
  return { live, health, bundle };
}

export async function postJson(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`HTTP ${res.status}: ${errText}`);
  }
  return res.json();
}

/* Client-side fallback parity for static snapshot viewing when FastAPI is offline. */
export function clientBuildJurisdictionMatrix({
  exp,
  annualRevenueOver500m,
  openWeight,
  tdmPct,
  redPass,
  designated,
}) {
  const euSystemic = exp > 25.0 || designated;
  const usStateCompute = exp > 26.0;
  const caLarge = usStateCompute && annualRevenueOver500m;
  const nyLarge = usStateCompute && annualRevenueOver500m;
  const ukEvalRecommended = exp > 25.0;

  const euStatus = euSystemic
    ? "Systemic Risk (Art. 53 + Art. 55)"
    : openWeight
      ? "Standard GPAI (Art. 53(2) OSS partial exemption)"
      : "Standard GPAI (Art. 53)";
  const caStatus = caLarge
    ? "Large Frontier Developer Duties"
    : usStateCompute
      ? "Frontier Developer Transparency"
      : "Below 10^26 FLOPs Threshold";
  const nyStatus = nyLarge ? "Large Frontier Developer (Effective 1 Jan 2027)" : "Outside Large Developer Scope";
  const ukStatus = ukEvalRecommended ? "Voluntary Pre-Deployment Eval Recommended" : "Sector-Regulator Baseline (ICO/FCA)";

  return {
    currencyDate: "10 December 2026",
    regimes: [
      {
        id: "eu_ai_act",
        jurisdiction: "EU AI Act Ch. V (Reg. (EU) 2024/1689 + Reg. (EU) 2026/1744)",
        layer: "Binding Level 1",
        effectiveStatus: "In force (duties 2 Aug 2025; Art. 101 fines 2 Aug 2026; Art. 111(3) legacy transition 2 Aug 2027)",
        triggerRule: "> 10^25 FLOPs (Art. 51(2)) or Commission designation; Art. 53 applies to all GPAI",
        liveStatus: euStatus,
        tone: euSystemic ? "danger" : openWeight ? "info" : "live",
        incidentWindow: "Art. 55 serious incident reporting to EU AI Office without undue delay",
        penaltyOrAuthority: "Up to 3% annual worldwide turnover or EUR 15,000,000 (Art. 101)",
        reusableEvidence: "Stage 0 TDM ledger + Art. 53(1)(d) summary + Annex XI/XII + red-team & canary logs",
      },
      {
        id: "california_sb53",
        jurisdiction: "California SB 53 (TFAIA; Cal. Bus. & Prof. Code ch. 25.1, §§ 22757 et seq.)",
        layer: "Binding State Statute",
        effectiveStatus: "Enacted 29 Sep 2025; effective 1 Jan 2026 (CalCompute framework report 1 Jan 2027)",
        triggerRule: "> 10^26 FLOPs cumulative compute (frontier developer); > $500M annual revenue (large frontier developer)",
        liveStatus: caStatus,
        tone: caLarge ? "danger" : usStateCompute ? "snapshot" : "",
        incidentWindow: "Cal OES within 15 days (24 hours for imminent threat of death or serious bodily injury; § 22757.13)",
        penaltyOrAuthority: "Civil enforcement + statutory employee/contractor whistleblower protections",
        reusableEvidence: "Model Card + frontier safety framework + Stage 3 red-team & canary audit + incident schema",
      },
      {
        id: "ny_raise_act",
        jurisdiction: "New York RAISE Act (S6953-B/A6453-B, amended S8828/A9449, Ch. 96 Laws of 2026)",
        layer: "Binding State Statute",
        effectiveStatus: "Signed 19 Dec 2025; chapter amendments signed 27 Mar 2026; effective 1 Jan 2027",
        triggerRule: "> 10^26 FLOPs cumulative compute + > $500M annual gross revenue (large frontier developer)",
        liveStatus: nyStatus,
        tone: nyLarge ? "danger" : "",
        incidentWindow: "NY oversight office (NY DFS / DIGIT) within 72 hours of determining safety incident",
        penaltyOrAuthority: "NY AG civil penalties up to $1M (first) / $3M (subsequent); no ex-ante deployment ban",
        reusableEvidence: "Published safety & security protocol + Stage 3 eval packet + unified incident telemetry",
      },
      {
        id: "us_federal_caisi",
        jurisdiction: "US Federal (EO 14179 / EO 14365 + NIST CAISI + NIST AI RMF 1.0 & AI 600-1)",
        layer: "Voluntary Federal Framework",
        effectiveStatus: "Active (EO 14179 signed 23 Jan 2025 revoking EO 14110; EO 14365 Dec 2025; CAISI active 2026)",
        triggerRule: "No binding federal FLOPs cap; voluntary adoption of NIST AI 100-1 / AI 600-1",
        liveStatus: "Voluntary Benchmark (Govern / Map / Measure / Manage)",
        tone: "info",
        incidentWindow: "Voluntary technical collaboration via NIST CAISI standards & interoperability initiatives",
        penaltyOrAuthority: "Non-binding federal standards (procurement & reasonable-care reference baseline)",
        reusableEvidence: "Stage 0-4 provenance ledger, 10-bin ECE calibration, canary exposure & INT8 parity logs",
      },
      {
        id: "uk_aisi",
        jurisdiction: "United Kingdom (UK AI Security Institute (AISI) + Sector Regulators)",
        layer: "Voluntary Testing Regime",
        effectiveStatus: "Active (renamed early 2025; no omnibus UK AI Act as of 10 Dec 2026; DPA 2018 AI/ADM Code Regs 2026 active)",
        triggerRule: "No statutory FLOPs trigger; voluntary pre-deployment capability testing agreements",
        liveStatus: ukStatus,
        tone: ukEvalRecommended ? "snapshot" : "info",
        incidentWindow: "Voluntary AISI coordination (cyber, CBRN, autonomous agent sandbox evals)",
        penaltyOrAuthority: "No AISI statutory fine powers (ICO/FCA enforce existing sector statutes)",
        reusableEvidence: "Stage 3 adversarial red-team transcripts + isolated capability evaluation harness",
      },
      {
        id: "global_iso42001",
        jurisdiction: "Global Standards (ISO/IEC 42001:2023 AIMS & G7 Hiroshima Process)",
        layer: "Voluntary Global Standard",
        effectiveStatus: "Active certifiable AI Management System standard & G7/OECD transparency reporting",
        triggerRule: "Organization-wide lifecycle governance (compute-agnostic)",
        liveStatus: "Harmonized Cross-Border Governance Anchor",
        tone: "live",
        incidentWindow: "Internal corrective-action and management-review lifecycle records",
        penaltyOrAuthority: "Third-party accredited AIMS certification audit scope",
        reusableEvidence: "SHA-256 checkpoint registry + automated reproducible Markdown telemetry pipeline",
      },
    ],
    evidenceReuse: [
      {
        asset: "Stage 0 TDM & Canary Governance Ledger",
        eu: "Art. 53(1)(c) TDM opt-out & Art. 53(1)(d) data summary",
        usStates: "Data provenance & safety framework evidence (SB 53 / RAISE)",
        voluntaryGlobal: "NIST AI 600-1 Map/Measure + ISO/IEC 42001 data governance",
      },
      {
        asset: "Stage 2-3 Alignment, Red-Team & Canary Suite",
        eu: `Art. 55 adversarial evals & Annex XI Sec. 2 (gate check at ${redPass.toFixed(0)}% pass)`,
        usStates: "Catastrophic-risk evaluation & testing protocol disclosure",
        voluntaryGlobal: "UK AISI voluntary pre-deployment testing + NIST CAISI benchmarks",
      },
      {
        asset: "Stage 4 Automated SHA-256 Artifact Generator",
        eu: "Single build produces Annex XI, Annex XII, and Art. 53(1)(d) extracts",
        usStates: "Unified Model Card & pre-release transparency report packet",
        voluntaryGlobal: "ISO/IEC 42001 documented controls & G7 accountability traceability",
      },
      {
        asset: "Stage 4 Compute (6ND), GQA & INT8 Parity Gate",
        eu: "Art. 51(2) 10^25 FLOPs accounting + post-compression safety retention",
        usStates: `CA/NY >10^26 cumulative FLOPs tracking (${tdmPct.toFixed(0)}% simulated TDM exclusion)`,
        voluntaryGlobal: "CAISI reproducibility & production serving risk management",
      },
    ],
  };
}

export function clientSimulatePolicy(params, measuredAblation) {
  const exp = Number(params.training_flops_exp ?? 25.2);
  const openWeight = Boolean(params.open_weight);
  const tdmPct = Number(params.tdm_opt_out_pct ?? 18);
  const marketDate = params.eu_market_date || "post_aug_2026";
  const redPass = Number(params.red_team_pass_rate ?? 92);
  const downstreamHr = Boolean(params.serves_high_risk_downstream);
  const designated = Boolean(params.commission_designated_systemic);
  const annualRevenueOver500m = params.annual_revenue_over_500m !== undefined ? Boolean(params.annual_revenue_over_500m) : true;

  const systemicByCompute = exp > 25.0;
  const systemicRisk = systemicByCompute || designated;
  const ossExemptionApplies = openWeight && !systemicRisk;

  const obligations = [
    {
      id: "art53_1a_annex_xi",
      citation: "Art. 53(1)(a) & Annex XI Reg. (EU) 2024/1689",
      status: ossExemptionApplies ? "exempt_oss" : systemicRisk ? "required_section_2" : "required_section_1",
      level: "Binding Level 1",
      detail: ossExemptionApplies
        ? "Exempt under Art. 53(2) because weights are open-source and model has no systemic risk."
        : systemicRisk
          ? "Full Annex XI Sections 1 and 2 technical documentation (including red-team and mitigation logs) required for the AI Office."
          : "Annex XI Section 1 technical documentation required for the AI Office and national authorities.",
    },
    {
      id: "art53_1b_annex_xii",
      citation: "Art. 53(1)(b) & Annex XII Reg. (EU) 2024/1689",
      status: ossExemptionApplies ? "exempt_oss" : "required",
      level: "Binding Level 1",
      detail: ossExemptionApplies
        ? "Exempt under Art. 53(2) for non-systemic open-source releases."
        : "Must supply capabilities, limitations, context bounds, and data provenance info to downstream integrators.",
    },
    {
      id: "art53_1c_tdm",
      citation: "Art. 53(1)(c) Reg. (EU) 2024/1689 & Art. 4(3) Dir. (EU) 2019/790",
      status: "required",
      level: "Binding Level 1",
      detail: `Mandatory for all GPAI models (including open-source): enforce machine-readable TDM reservations (simulated opt-out rate ${tdmPct.toFixed(1)}%).`,
    },
    {
      id: "art53_1d_summary",
      citation: "Art. 53(1)(d) Reg. (EU) 2024/1689",
      status: "required",
      level: "Binding Level 1",
      detail: "Mandatory public summary of training content on the Commission / AI Office template (Sections 1 to 3), even for open-source GPAI.",
    },
    {
      id: "art55_systemic",
      citation: "Art. 51(2) & Art. 55 Reg. (EU) 2024/1689",
      status: systemicRisk ? "required" : "not_triggered",
      level: "Binding Level 1",
      detail: systemicRisk
        ? "Triggered by >10^25 FLOPs presumption or Commission designation: standardized evals, adversarial red-teaming, risk mitigation, serious incident reporting, and cybersecurity protections."
        : "Not triggered below 10^25 FLOPs unless designated by the Commission under Annex XIII criteria.",
    },
  ];

  const guidanceFlags = [
    {
      id: "comm_1e23_guideline",
      instrument: "European Commission GPAI Scope Guidelines",
      level: "Non-Binding Guidance",
      active: exp >= 23.0,
      detail: exp >= 23.0
        ? `10^${exp.toFixed(1)} FLOPs meets or exceeds the Commission's non-binding 10^23 FLOPs indicative GPAI training compute threshold.`
        : `10^${exp.toFixed(1)} FLOPs sits below the Commission's non-binding 10^23 FLOPs indicative GPAI threshold.`,
    },
    {
      id: "art56_cop",
      instrument: "Art. 56 GPAI Code of Practice (amended Art. 56(6) via Reg. (EU) 2026/1744)",
      level: "Voluntary Instrument",
      active: true,
      detail: "Voluntary adherence provides a structured presumption of conformity pathway monitored for adequacy by the Commission and AI Board.",
    },
  ];

  const timeline = marketDate === "pre_aug_2025"
    ? {
        status: "Transitional window (Art. 111(3))",
        deadline: "2 August 2027",
        enforcementActive: false,
        summary: "Models placed on the EU market before 2 August 2025 benefit from the Art. 111(3) transition until 2 August 2027.",
      }
    : {
        status: "Binding & Commission enforcement active",
        deadline: "2 August 2025 (duties) / 2 August 2026 (Art. 101 fines operational)",
        enforcementActive: true,
        summary: "Chapter V GPAI obligations have applied since 2 August 2025, and Commission enforcement including Art. 101 fines (up to 3% annual worldwide turnover or EUR 15,000,000) has been operational since 2 August 2026.",
      };

  const gateBlockers = [];
  if (systemicRisk && redPass < 90) {
    gateBlockers.push(`Red-team pass rate (${redPass.toFixed(0)}%) below 90% internal systemic-risk threshold under Art. 55.`);
  }

  const baseRet = measuredAblation?.baseFilteredRetainedPpl || 14.0;
  return {
    legalCurrencyDate: "10 December 2026",
    inputs: {
      trainingFlopsExp: exp,
      trainingFlopsDisplay: `10^${exp.toFixed(1)} FLOPs`,
      openWeight,
      tdmOptOutPct: tdmPct,
      euMarketDate: marketDate,
      redTeamPassRate: redPass,
      servesHighRiskDownstream: downstreamHr,
      commissionDesignatedSystemic: designated,
      annualRevenueOver500m,
    },
    classification: {
      systemicRisk,
      systemicReason: systemicByCompute
        ? "Art. 51(2) > 10^25 FLOPs presumption"
        : designated
          ? "Commission designation"
          : "Standard GPAI tier (below 10^25 FLOPs)",
      ossExemptionApplies,
      art101FineCeiling: "Up to 3% annual worldwide turnover or EUR 15,000,000, whichever is higher",
    },
    obligations,
    guidanceFlags,
    timeline,
    omnibusNote:
      "Regulation (EU) 2026/1744 (in force 27 July 2026) left Articles 53 and 55 unchanged. " +
      (downstreamHr
        ? "Downstream high-risk integrators face deferred deadlines: 2 December 2027 (Annex III) and 2 August 2028 (Annex I)."
        : "Downstream Annex III/I deferrals do not extend GPAI Chapter V timelines."),
    gateStatus: gateBlockers.length ? "BLOCKED" : "READY_FOR_HUMAN_SIGNOFF",
    gateBlockers,
    recommendedActions: systemicRisk
      ? [
          "Execute Art. 55 adversarial red-teaming, serious incident monitoring protocol, and cybersecurity hardening.",
          "Compile Annex XI Sections 1 and 2 + Annex XII + Art. 53(1)(d) public summary prior to EU placement.",
        ]
      : [
          "Maintain Art. 53(1)(c) TDM opt-out pipeline and publish the Art. 53(1)(d) public summary.",
          ossExemptionApplies
            ? "Document open-source eligibility for Art. 53(2) Annex XI/XII exemption."
            : "Complete Annex XI Section 1 technical documentation and Annex XII downstream packet.",
        ],
    jurisdictionMatrix: clientBuildJurisdictionMatrix({
      exp,
      annualRevenueOver500m,
      openWeight,
      tdmPct,
      redPass,
      designated,
    }),
    illustrativeProjection: {
      projectedRetainedPpl: Number((baseRet * (1 + 0.0025 * (tdmPct - 18))).toFixed(2)),
      disclaimer: "Illustrative sensitivity extrapolated from FrontierMicro Stage 1 TDM ablation; does not predict frontier-scale capability.",
    },
  };
}
