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
  let live = false;
  let health = null;
  try {
    const res = await fetch("/api/health", { cache: "no-store" });
    if (res.ok) {
      health = await res.json();
      live = health?.engine === "live_pytorch";
    }
  } catch {
    live = false;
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
export function clientSimulatePolicy(params, measuredAblation) {
  const exp = Number(params.training_flops_exp ?? 25.2);
  const openWeight = Boolean(params.open_weight);
  const tdmPct = Number(params.tdm_opt_out_pct ?? 18);
  const marketDate = params.eu_market_date || "post_aug_2026";
  const redPass = Number(params.red_team_pass_rate ?? 92);
  const downstreamHr = Boolean(params.serves_high_risk_downstream);
  const designated = Boolean(params.commission_designated_systemic);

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
    illustrativeProjection: {
      projectedRetainedPpl: Number((baseRet * (1 + 0.0025 * (tdmPct - 18))).toFixed(2)),
      disclaimer: "Illustrative sensitivity extrapolated from FrontierMicro Stage 1 TDM ablation; does not predict frontier-scale capability.",
    },
  };
}
