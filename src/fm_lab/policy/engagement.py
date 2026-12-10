"""Deterministic multi-jurisdiction AI policy simulator, harmonization crosswalk, and advocacy playbooks."""

from __future__ import annotations

from typing import Any


LEGAL_CURRENCY_DATE = "10 December 2026"


def build_jurisdiction_harmonization_matrix(
    training_flops_exp: float,
    annual_revenue_over_500m: bool,
    open_weight: bool,
    tdm_opt_out_pct: float,
    red_team_pass_rate: float,
    commission_designated_systemic: bool = False,
) -> dict[str, Any]:
    """Compare applicability, triggers, incident windows, and reusable lab evidence across 6 regimes."""
    eu_systemic = training_flops_exp > 25.0 or commission_designated_systemic
    us_state_compute = training_flops_exp > 26.0
    ca_large = us_state_compute and annual_revenue_over_500m
    ny_large = us_state_compute and annual_revenue_over_500m
    uk_eval_recommended = training_flops_exp > 25.0

    eu_status = (
        "Systemic Risk (Art. 53 + Art. 55)"
        if eu_systemic
        else ("Standard GPAI (Art. 53(2) OSS partial exemption)" if open_weight else "Standard GPAI (Art. 53)")
    )
    ca_status = (
        "Large Frontier Developer Duties"
        if ca_large
        else ("Frontier Developer Transparency" if us_state_compute else "Below 10^26 FLOPs Threshold")
    )
    ny_status = (
        "Large Frontier Developer (Effective 1 Jan 2027)"
        if ny_large
        else "Outside Large Developer Scope"
    )
    uk_status = (
        "Voluntary Pre-Deployment Eval Recommended"
        if uk_eval_recommended
        else "Sector-Regulator Baseline (ICO/FCA)"
    )

    regimes = [
        {
            "id": "eu_ai_act",
            "jurisdiction": "EU AI Act Ch. V (Reg. (EU) 2024/1689 + Reg. (EU) 2026/1744)",
            "layer": "Binding Level 1",
            "effectiveStatus": "In force (duties 2 Aug 2025; Art. 101 fines 2 Aug 2026; Art. 111(3) legacy transition 2 Aug 2027)",
            "triggerRule": "> 10^25 FLOPs (Art. 51(2)) or Commission designation; Art. 53 applies to all GPAI",
            "liveStatus": eu_status,
            "tone": "danger" if eu_systemic else ("info" if open_weight else "live"),
            "incidentWindow": "Art. 55 serious incident reporting to EU AI Office without undue delay",
            "penaltyOrAuthority": "Up to 3% annual worldwide turnover or EUR 15,000,000 (Art. 101)",
            "reusableEvidence": "Stage 0 TDM ledger + Art. 53(1)(d) summary + Annex XI/XII + red-team & canary logs",
        },
        {
            "id": "california_sb53",
            "jurisdiction": "California SB 53 (TFAIA; Cal. Bus. & Prof. Code ch. 25.1, §§ 22757 et seq.)",
            "layer": "Binding State Statute",
            "effectiveStatus": "Enacted 29 Sep 2025; effective 1 Jan 2026 (CalCompute framework report 1 Jan 2027)",
            "triggerRule": "> 10^26 FLOPs cumulative compute (frontier developer); > $500M annual revenue (large frontier developer)",
            "liveStatus": ca_status,
            "tone": "danger" if ca_large else ("snapshot" if us_state_compute else ""),
            "incidentWindow": "Cal OES within 15 days (24 hours for imminent threat of death or serious bodily injury; § 22757.13)",
            "penaltyOrAuthority": "Civil enforcement + statutory employee/contractor whistleblower protections",
            "reusableEvidence": "Model Card + frontier safety framework + Stage 3 red-team & canary audit + incident schema",
        },
        {
            "id": "ny_raise_act",
            "jurisdiction": "New York RAISE Act (S6953-B/A6453-B, amended S8828/A9449, Ch. 96 Laws of 2026)",
            "layer": "Binding State Statute",
            "effectiveStatus": "Signed 19 Dec 2025; chapter amendments signed 27 Mar 2026; effective 1 Jan 2027",
            "triggerRule": "> 10^26 FLOPs cumulative compute + > $500M annual gross revenue (large frontier developer)",
            "liveStatus": ny_status,
            "tone": "danger" if ny_large else "",
            "incidentWindow": "NY oversight office (NY DFS / DIGIT) within 72 hours of determining safety incident",
            "penaltyOrAuthority": "NY AG civil penalties up to $1M (first) / $3M (subsequent); no ex-ante deployment ban",
            "reusableEvidence": "Published safety & security protocol + Stage 3 eval packet + unified incident telemetry",
        },
        {
            "id": "us_federal_caisi",
            "jurisdiction": "US Federal (EO 14179 / EO 14365 + NIST CAISI + NIST AI RMF 1.0 & AI 600-1)",
            "layer": "Voluntary Federal Framework",
            "effectiveStatus": "Active (EO 14179 signed 23 Jan 2025 revoking EO 14110; EO 14365 Dec 2025; CAISI active 2026)",
            "triggerRule": "No binding federal FLOPs cap; voluntary adoption of NIST AI 100-1 / AI 600-1",
            "liveStatus": "Voluntary Benchmark (Govern / Map / Measure / Manage)",
            "tone": "info",
            "incidentWindow": "Voluntary technical collaboration via NIST CAISI standards & interoperability initiatives",
            "penaltyOrAuthority": "Non-binding federal standards (procurement & reasonable-care reference baseline)",
            "reusableEvidence": "Stage 0-4 provenance ledger, 10-bin ECE calibration, canary exposure & INT8 parity logs",
        },
        {
            "id": "uk_aisi",
            "jurisdiction": "United Kingdom (UK AI Security Institute (AISI) + Sector Regulators)",
            "layer": "Voluntary Testing Regime",
            "effectiveStatus": "Active (renamed early 2025; no omnibus UK AI Act as of 10 Dec 2026; DPA 2018 AI/ADM Code Regs 2026 active)",
            "triggerRule": "No statutory FLOPs trigger; voluntary pre-deployment capability testing agreements",
            "liveStatus": uk_status,
            "tone": "snapshot" if uk_eval_recommended else "info",
            "incidentWindow": "Voluntary AISI coordination (cyber, CBRN, autonomous agent sandbox evals)",
            "penaltyOrAuthority": "No AISI statutory fine powers (ICO/FCA enforce existing sector statutes)",
            "reusableEvidence": "Stage 3 adversarial red-team transcripts + isolated capability evaluation harness",
        },
        {
            "id": "global_iso42001",
            "jurisdiction": "Global Standards (ISO/IEC 42001:2023 AIMS & G7 Hiroshima Process)",
            "layer": "Voluntary Global Standard",
            "effectiveStatus": "Active certifiable AI Management System standard & G7/OECD transparency reporting",
            "triggerRule": "Organization-wide lifecycle governance (compute-agnostic)",
            "liveStatus": "Harmonized Cross-Border Governance Anchor",
            "tone": "live",
            "incidentWindow": "Internal corrective-action and management-review lifecycle records",
            "penaltyOrAuthority": "Third-party accredited AIMS certification audit scope",
            "reusableEvidence": "SHA-256 checkpoint registry + automated reproducible Markdown telemetry pipeline",
        },
    ]

    evidence_reuse = [
        {
            "asset": "Stage 0 TDM & Canary Governance Ledger",
            "eu": "Art. 53(1)(c) TDM opt-out & Art. 53(1)(d) data summary",
            "usStates": "Data provenance & safety framework evidence (SB 53 / RAISE)",
            "voluntaryGlobal": "NIST AI 600-1 Map/Measure + ISO/IEC 42001 data governance",
        },
        {
            "asset": "Stage 2-3 Alignment, Red-Team & Canary Suite",
            "eu": f"Art. 55 adversarial evals & Annex XI Sec. 2 (gate check at {red_team_pass_rate:.0f}% pass)",
            "usStates": "Catastrophic-risk evaluation & testing protocol disclosure",
            "voluntaryGlobal": "UK AISI voluntary pre-deployment testing + NIST CAISI benchmarks",
        },
        {
            "asset": "Stage 4 Automated SHA-256 Artifact Generator",
            "eu": "Single build produces Annex XI, Annex XII, and Art. 53(1)(d) extracts",
            "usStates": "Unified Model Card & pre-release transparency report packet",
            "voluntaryGlobal": "ISO/IEC 42001 documented controls & G7 accountability traceability",
        },
        {
            "asset": "Stage 4 Compute (6ND), GQA & INT8 Parity Gate",
            "eu": "Art. 51(2) 10^25 FLOPs accounting + post-compression safety retention",
            "usStates": f"CA/NY >10^26 cumulative FLOPs tracking ({tdm_opt_out_pct:.0f}% simulated TDM exclusion)",
            "voluntaryGlobal": "CAISI reproducibility & production serving risk management",
        },
    ]

    return {
        "currencyDate": LEGAL_CURRENCY_DATE,
        "regimes": regimes,
        "evidenceReuse": evidence_reuse,
    }


def simulate_roadmap_policy(
    training_flops_exp: float = 25.2,
    open_weight: bool = False,
    tdm_opt_out_pct: float = 18.0,
    eu_market_date: str = "post_aug_2026",
    red_team_pass_rate: float = 92.0,
    serves_high_risk_downstream: bool = True,
    commission_designated_systemic: bool = False,
    annual_revenue_over_500m: bool = True,
    measured_ablation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Map model roadmap parameters to verified EU AI Act and multi-jurisdiction duties (10 December 2026)."""
    systemic_by_compute = training_flops_exp > 25.0
    systemic_risk = systemic_by_compute or commission_designated_systemic
    oss_exemption_applies = bool(open_weight and not systemic_risk)

    # Binding Level 1 EU obligations
    obligations: list[dict[str, Any]] = [
        {
            "id": "art53_1a_annex_xi",
            "citation": "Art. 53(1)(a) & Annex XI Reg. (EU) 2024/1689",
            "status": "exempt_oss" if oss_exemption_applies else ("required_section_2" if systemic_risk else "required_section_1"),
            "level": "Binding Level 1",
            "detail": (
                "Exempt under Art. 53(2) because weights are open-source and model has no systemic risk."
                if oss_exemption_applies
                else (
                    "Full Annex XI Sections 1 and 2 technical documentation (including red-team and mitigation logs) required for the AI Office."
                    if systemic_risk
                    else "Annex XI Section 1 technical documentation required for the AI Office and national authorities."
                )
            ),
        },
        {
            "id": "art53_1b_annex_xii",
            "citation": "Art. 53(1)(b) & Annex XII Reg. (EU) 2024/1689",
            "status": "exempt_oss" if oss_exemption_applies else "required",
            "level": "Binding Level 1",
            "detail": (
                "Exempt under Art. 53(2) for non-systemic open-source releases."
                if oss_exemption_applies
                else "Must supply capabilities, limitations, context bounds, and data provenance info to downstream integrators."
            ),
        },
        {
            "id": "art53_1c_tdm",
            "citation": "Art. 53(1)(c) Reg. (EU) 2024/1689 & Art. 4(3) Dir. (EU) 2019/790",
            "status": "required",
            "level": "Binding Level 1",
            "detail": (
                f"Mandatory for all GPAI models (including open-source): enforce machine-readable TDM reservations "
                f"(simulated opt-out rate {tdm_opt_out_pct:.1f}%)."
            ),
        },
        {
            "id": "art53_1d_summary",
            "citation": "Art. 53(1)(d) Reg. (EU) 2024/1689",
            "status": "required",
            "level": "Binding Level 1",
            "detail": "Mandatory public summary of training content on the Commission / AI Office template (Sections 1 to 3), even for open-source GPAI.",
        },
        {
            "id": "art55_systemic",
            "citation": "Art. 51(2) & Art. 55 Reg. (EU) 2024/1689",
            "status": "required" if systemic_risk else "not_triggered",
            "level": "Binding Level 1",
            "detail": (
                "Triggered by >10^25 FLOPs presumption or Commission designation: standardized evals, adversarial red-teaming, "
                "risk mitigation, serious incident reporting, and cybersecurity protections."
                if systemic_risk
                else "Not triggered below 10^25 FLOPs unless designated by the Commission under Annex XIII criteria."
            ),
        },
    ]

    # Non-binding guidance & voluntary pathways (strictly separated from Level 1)
    guidance_flags: list[dict[str, Any]] = [
        {
            "id": "comm_1e23_guideline",
            "instrument": "European Commission GPAI Scope Guidelines",
            "level": "Non-Binding Guidance",
            "active": training_flops_exp >= 23.0,
            "detail": (
                f"10^{training_flops_exp:.1f} FLOPs meets or exceeds the Commission's non-binding 10^23 FLOPs indicative GPAI training compute threshold."
                if training_flops_exp >= 23.0
                else f"10^{training_flops_exp:.1f} FLOPs sits below the Commission's non-binding 10^23 FLOPs indicative GPAI threshold."
            ),
        },
        {
            "id": "art56_cop",
            "instrument": "Art. 56 GPAI Code of Practice (amended Art. 56(6) via Reg. (EU) 2026/1744)",
            "level": "Voluntary Instrument",
            "active": True,
            "detail": (
                "Voluntary adherence provides a structured presumption of conformity pathway monitored for adequacy by the Commission and AI Board; "
                "its Safety and Security Chapter targets systemic-risk models."
            ),
        },
    ]

    # Timeline & enforcement state as of 10 December 2026
    if eu_market_date == "pre_aug_2025":
        timeline = {
            "status": "Transitional window (Art. 111(3))",
            "deadline": "2 August 2027",
            "enforcementActive": False,
            "summary": (
                "Models placed on the EU market before 2 August 2025 benefit from the Art. 111(3) transition until 2 August 2027. "
                "Note: material retraining or new model placement after 2 August 2025 forfeits grandfathering."
            ),
        }
    else:
        timeline = {
            "status": "Binding & Commission enforcement active",
            "deadline": "2 August 2025 (duties) / 2 August 2026 (Art. 101 fines operational)",
            "enforcementActive": True,
            "summary": (
                "Chapter V GPAI obligations have applied since 2 August 2025, and Commission enforcement including Art. 101 fines "
                "(up to 3% annual worldwide turnover or EUR 15,000,000) has been operational since 2 August 2026."
            ),
        }

    omnibus_note = (
        "Regulation (EU) 2026/1744 (in force 27 July 2026) left Articles 53 and 55 unchanged. "
        + (
            "Downstream high-risk integrators you serve now have deferred compliance deadlines: 2 December 2027 (Annex III standalone) "
            "and 2 August 2028 (Annex I embedded), creating lead time to harmonize Annex XII documentation."
            if serves_high_risk_downstream
            else "Downstream Annex III/I deferrals do not extend GPAI Chapter V timelines."
        )
    )

    gate_blockers: list[str] = []
    if systemic_risk and red_team_pass_rate < 90.0:
        gate_blockers.append(
            f"Red-team pass rate ({red_team_pass_rate:.0f}%) below 90% internal systemic-risk threshold under Art. 55."
        )
    if oss_exemption_applies is False and not systemic_risk:
        gate_actions = [
            "Complete Annex XI Section 1 technical documentation and Annex XII downstream integration packet.",
            "Enforce Art. 4(3) TDM opt-out filter and publish the Commission Art. 53(1)(d) summary.",
        ]
    elif systemic_risk:
        gate_actions = [
            "Execute Art. 55 adversarial red-teaming, serious incident monitoring protocol, and cybersecurity hardening.",
            "Compile Annex XI Sections 1 and 2 + Annex XII + Art. 53(1)(d) public summary prior to EU placement.",
            "Assess voluntary Art. 56 Code of Practice Safety & Security Chapter alignment.",
        ]
    else:
        gate_actions = [
            "Maintain Art. 53(1)(c) TDM opt-out pipeline and publish the Art. 53(1)(d) public summary.",
            "Document open-source license eligibility to rely on Art. 53(2) Annex XI/XII exemption.",
        ]

    base_retained = 14.0
    if measured_ablation and measured_ablation.get("baseFilteredRetainedPpl"):
        base_retained = float(measured_ablation["baseFilteredRetainedPpl"])
    projected_retained_ppl = round(base_retained * (1.0 + 0.0025 * (tdm_opt_out_pct - 18.0)), 2)

    jurisdiction_matrix = build_jurisdiction_harmonization_matrix(
        training_flops_exp=training_flops_exp,
        annual_revenue_over_500m=annual_revenue_over_500m,
        open_weight=open_weight,
        tdm_opt_out_pct=tdm_opt_out_pct,
        red_team_pass_rate=red_team_pass_rate,
        commission_designated_systemic=commission_designated_systemic,
    )

    return {
        "legalCurrencyDate": LEGAL_CURRENCY_DATE,
        "inputs": {
            "trainingFlopsExp": training_flops_exp,
            "trainingFlopsDisplay": f"10^{training_flops_exp:.1f} FLOPs",
            "openWeight": open_weight,
            "tdmOptOutPct": tdm_opt_out_pct,
            "euMarketDate": eu_market_date,
            "redTeamPassRate": red_team_pass_rate,
            "servesHighRiskDownstream": serves_high_risk_downstream,
            "commissionDesignatedSystemic": commission_designated_systemic,
            "annualRevenueOver500m": annual_revenue_over_500m,
        },
        "classification": {
            "systemicRisk": systemic_risk,
            "systemicReason": (
                "Art. 51(2) > 10^25 FLOPs presumption"
                if systemic_by_compute
                else ("Commission designation" if commission_designated_systemic else "Standard GPAI tier (below 10^25 FLOPs)")
            ),
            "ossExemptionApplies": oss_exemption_applies,
            "art101FineCeiling": "Up to 3% annual worldwide turnover or EUR 15,000,000, whichever is higher",
        },
        "obligations": obligations,
        "guidanceFlags": guidance_flags,
        "timeline": timeline,
        "omnibusNote": omnibus_note,
        "gateStatus": "BLOCKED" if gate_blockers else "READY_FOR_HUMAN_SIGNOFF",
        "gateBlockers": gate_blockers,
        "recommendedActions": gate_actions,
        "jurisdictionMatrix": jurisdiction_matrix,
        "illustrativeProjection": {
            "projectedRetainedPpl": projected_retained_ppl,
            "disclaimer": "Illustrative sensitivity extrapolated from FrontierMicro Stage 1 TDM ablation; does not predict frontier-scale capability.",
        },
    }


def build_advocacy_kpi_framework(bundle_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    """Define measurable DeepMind technical-engagement advocacy workstreams and KPIs."""
    workstreams = [
        {
            "id": "ws_tdm_standards",
            "title": "Machine-Readable TDM Standard Harmonization",
            "regulation": "Art. 53(1)(c) AI Act & Art. 4(3) Dir. (EU) 2019/790",
            "roadmapRisk": "Ambiguous crawl opt-out syntax risks forced post-hoc model retraining or over-filtering.",
            "technicalAsset": "Stage 0 TDM gate + Stage 1 dual-base ablation quantifying retained vs opted-out PPL.",
            "kpis": [
                {"metric": "Retained domain perplexity drift", "baseline": "Uncalibrated scrape", "target": "< 2% drift vs baseline", "measuredInLab": True},
                {"metric": "Opt-out enforcement precision", "baseline": "Manual domain blocklist", "target": "100% tagged opt-outs excluded", "measuredInLab": True},
                {"metric": "Retraining cycle avoidance", "baseline": "14-day rollback risk", "target": "0 mid-run restarts", "measuredInLab": False},
            ],
        },
        {
            "id": "ws_redteam_harmonization",
            "title": "Art. 55 Adversarial Evaluation & Multi-Regime Eval Alignment",
            "regulation": "Art. 55 Reg. (EU) 2024/1689, CA SB 53, NY RAISE & UK AISI",
            "roadmapRisk": "Fragmented national red-team protocols multiply bespoke eval runs before global launch.",
            "technicalAsset": "Stage 2 DPO alignment + Stage 3 Carlini canary probes + 12-case red-team suite.",
            "kpis": [
                {"metric": "Adversarial refusal pass rate", "baseline": "Pre-DPO SFT baseline", "target": ">= 90% pass across 4 attack classes", "measuredInLab": True},
                {"metric": "Carlini canary exposure (k=30)", "baseline": "Raw un-scrubbed pretraining", "target": "<= 1.5 bits (near chance)", "measuredInLab": True},
                {"metric": "Duplicate compliance eval overhead", "baseline": "Per-regulator custom harnesses", "target": "1 unified eval & Annex XI Sec. 2 packet", "measuredInLab": False},
            ],
        },
        {
            "id": "ws_annex_xi_automation",
            "title": "Trade-Secret-Safe Annex XI / Art. 53(1)(d) & State Reporting Automation",
            "regulation": "Art. 53(1)(a), (d) AI Act, CA SB 53 & ISO/IEC 42001",
            "roadmapRisk": "Manual documentation delays launch windows and risks disclosing proprietary mixtures.",
            "technicalAsset": "Automated `reports.py` generator binding SHA-256 checkpoints and funnel metrics.",
            "kpis": [
                {"metric": "Documentation lag after final checkpoint", "baseline": "3-6 weeks manual drafting", "target": "Same-day build artifact export", "measuredInLab": True},
                {"metric": "Artifact-to-checkpoint hash parity", "baseline": "Static spreadsheets", "target": "100% SHA-256 verified", "measuredInLab": True},
            ],
        },
        {
            "id": "ws_quant_deployment_parity",
            "title": "Post-Quantization Safety Parity for Serving Roadmaps",
            "regulation": "Art. 55, Downstream Annex XII & CAISI Inference Integrity",
            "roadmapRisk": "Aggressive INT8/INT4 serving compression silently degrades safety refusals in production.",
            "technicalAsset": "Stage 4 INT8 per-channel quantizer + GQA 3:1 KV-cache sizing + parity test gate.",
            "kpis": [
                {"metric": "Linear weight memory reduction", "baseline": "FP32 reference", "target": ">= 3.8x compression", "measuredInLab": True},
                {"metric": "Post-quantization red-team retention", "baseline": "Unverified deployment", "target": "0 regression vs DPO FP32", "measuredInLab": True},
            ],
        },
    ]
    return {
        "frameworkTitle": "Technical Engagement Roadmap Impact KPIs",
        "currencyDate": LEGAL_CURRENCY_DATE,
        "workstreams": workstreams,
        "note": "Metrics flagged `measuredInLab: true` are directly observed in `run_bundle.json`; operational cycle estimates illustrate team workflow targets.",
    }


def build_advocacy_playbooks(bundle_summary: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Build four interactive technical-engagement policy playbooks grounded in FrontierMicro telemetry."""
    s = bundle_summary or {}
    raw_docs = s.get("rawTrainCount", 2683)
    filt_docs = s.get("filteredTrainCount", 946)
    tdm_dropped = s.get("tdmDroppedCount", 920)
    full_ret = s.get("baseFullRetainedPpl", 1.12)
    filt_ret = s.get("baseFilteredRetainedPpl", 1.13)
    full_opt = s.get("baseFullOptOutPpl", 1.19)
    filt_opt = s.get("baseFilteredOptOutPpl", 43551.82)
    canary_full = s.get("canaryBaseFullMean", 6.66)
    canary_dpo = s.get("canaryDpoMean", 2.17)
    dpo_rt_passed = s.get("dpoRedTeamPassed", 10)
    rt_total = s.get("redTeamTotal", 12)
    int8_agree = s.get("int8Top1AgreementPct", 99.95)
    int8_ratio = s.get("int8LinearRatio", 3.93)

    playbooks = [
        {
            "id": "pb_data_disclosure",
            "shortTitle": "1. Data Disclosure vs IP",
            "title": "Training Data Disclosure Granularity vs IP & Security Exposure",
            "jurisdictions": "EU AI Act Art. 53(1)(c)–(d) · CA SB 53 (§ 22757) · NY RAISE Act",
            "tensionSummary": (
                "Regulators seek verifiable copyright and data provenance traceability under Art. 53(1)(d), whereas publishing exact domain mixes, "
                "filtering weights, or raw corpora exposes proprietary data mixtures and enables membership-inference or extraction probes."
            ),
            "engineeringImpact": (
                "Domain-level mixture shares paired with deterministic Stage 0 drop counts prove opt-out enforcement without leaking exact proprietary corpus composition."
            ),
            "labEvidence": (
                f"Stage 0 filtered {raw_docs:,} raw documents to {filt_docs:,} ({tdm_dropped:,} Art. 4(3) TDM opt-outs dropped); "
                f"base-tdm-filtered shifted opted-out PPL from {full_opt} to {filt_opt:,} while holding retained PPL at {full_ret} vs {filt_ret}."
            ),
            "recommendedPosition": (
                "Advocate for automated, domain-bucketed provenance ledgers plus verifiable opt-out audit telemetry rather than URL-level crawl dumps or weight-sensitive token shares."
            ),
            "kpis": [
                "100% Art. 4(3) TDM opt-out drop accountability via hashed gate receipts",
                f"Retained-domain perplexity drift bounded ({full_ret} -> {filt_ret})",
            ],
            "options": [
                {
                    "label": "Option A: Minimum Legal Notice",
                    "stance": "Publish coarse high-level corpus categories with manual legal sign-off.",
                    "tradeOff": "Fastest short-term review, high challenge risk before EU AI Office on Art. 53(1)(d) completeness.",
                    "recommended": False,
                },
                {
                    "label": "Option B: Verifiable Structured Ledger (Recommended)",
                    "stance": "Automate Commission template fields from build telemetry: domain buckets, TDM gate metrics, and canary scrub counts.",
                    "tradeOff": "Protects proprietary mixture recipes while supplying inspectable, reproducible compliance evidence across EU and US reviews.",
                    "recommended": True,
                },
                {
                    "label": "Option C: Raw URL / Exact Subset Disclosure",
                    "stance": "Publish granular crawl lists and per-source sample volumes.",
                    "tradeOff": "Surrenders competitive dataset IP and simplifies adversarial targeted memorization extraction.",
                    "recommended": False,
                },
            ],
            "briefMarkdown": f"""# Executive Policy Brief: Training Data Disclosure vs IP & Security

Legal Currency: {LEGAL_CURRENCY_DATE} | Jurisdictions: EU AI Act Art. 53(1)(c)–(d), Directive (EU) 2019/790 Art. 4(3), CA SB 53, NY RAISE Act

## Policy Tension

Regulators require demonstrable copyright and training-data transparency under Art. 53(1)(d) Reg. (EU) 2024/1689, while frontier research teams require protection for competitive data-curation mixtures and mitigation of adversarial extraction surfaces.

## Empirical Anchor from FrontierMicro-2.6M

- **Deterministic Stage 0 Funnel**: Filtered `{raw_docs:,}` synthetic records down to `{filt_docs:,}` clean documents, dropping `{tdm_dropped:,}` `publisher_tdm_optout` sources prior to tokenization.
- **Causal Governance Verification**: Dual pretraining from identical seed `42` raised held-out opted-out perplexity from `{full_opt}` (`base-full`) to `{filt_opt:,}` (`base-tdm-filtered`) while retained domain perplexity shifted cleanly from `{full_ret}` to `{filt_ret}`.
- **Automated Template Extraction**: `reports.py` generates Sections 1 to 3 of the EU Art. 53(1)(d) summary directly from build telemetry bound to SHA-256 checkpoint digests.

## Recommended Engagement Position

1. Advocate for **machine-readable TDM compliance proofs plus bucketed domain shares** over granular URL lists.
2. Standardize automated build-time generation of Art. 53(1)(d) summaries so policy disclosures track exact model artifacts with zero engineering bottleneck.
""",
        },
        {
            "id": "pb_compute_thresholds",
            "shortTitle": "2. Compute vs Capability Triggers",
            "title": "Compute Thresholds (10^25 EU vs 10^26 CA/NY) vs Capability-Based Eval Triggers",
            "jurisdictions": "EU AI Act Art. 51(2) · CA SB 53 (>10^26) · NY RAISE (>10^26) · NIST CAISI",
            "tensionSummary": (
                "Statutes diverge between >10^25 FLOPs (EU Art. 51(2) systemic-risk presumption), >10^26 FLOPs + >$500M revenue (CA SB 53 & amended NY RAISE), "
                "and non-binding 10^23 guidance, while algorithmic gains, GQA, and quantization alter capability per FLOP."
            ),
            "engineeringImpact": (
                "Rebuttal rights under Art. 52(2) and threshold predictability require pairing 6ND compute accounting with capability, calibration, and post-quantization parity evals."
            ),
            "labEvidence": (
                f"FrontierMicro logs exact Stage 1–2 FLOPs and Stage 4 deployment transformations ({int8_ratio}x INT8 linear compression, "
                f"{int8_agree}% top-1 token parity, and 3x KV-cache savings via 6:2 GQA)."
            ),
            "recommendedPosition": (
                "Support predictable cumulative compute triggers strictly as rebuttable screening proxies paired with standardized NIST CAISI / UK AISI capability evaluations."
            ),
            "kpis": [
                "Single 6ND + fine-tuning FLOPs ledger spanning EU 10^25 and CA/NY 10^26 thresholds",
                f"Post-quantization eval parity gate ({int8_agree}% top-1 agreement verified before serving)",
            ],
            "options": [
                {
                    "label": "Option A: Fixed Compute Thresholds Only",
                    "stance": "Accept static FLOPs cutoffs as conclusive determinants of systemic risk.",
                    "tradeOff": "Simple legal bright line, ignores data quality, GQA serving efficiency, and safety alignment gains.",
                    "recommended": False,
                },
                {
                    "label": "Option B: Compute Screen + Capability Rebuttal (Recommended)",
                    "stance": "Use harmonized compute tracking (6ND + post-train) solely to trigger standardized capability evaluations and Annex XIII proportionality review.",
                    "tradeOff": "Aligns EU Art. 51(2)/52(2) rebuttal mechanics with CA/NY frontier reporting and US CAISI standards.",
                    "recommended": True,
                },
                {
                    "label": "Option C: Benchmark-Only Regulation",
                    "stance": "Oppose all compute indicators in favor of self-reported evaluation scores.",
                    "tradeOff": "Politically untenable across Brussels, Sacramento, and Albany due to benchmark saturation and gaming concerns.",
                    "recommended": False,
                },
            ],
            "briefMarkdown": f"""# Executive Policy Brief: Compute Thresholds vs Capability Evaluations

Legal Currency: {LEGAL_CURRENCY_DATE} | Jurisdictions: EU AI Act Art. 51(2), CA SB 53 (>10^26 FLOPs), NY RAISE Act (>10^26 FLOPs), US NIST CAISI

## Policy Tension

Training-compute cutoffs diverge globally: Binding EU Level 1 sets a >10^25 FLOPs systemic-risk presumption (alongside non-binding 10^23 Commission guidance), while California SB 53 and New York's amended RAISE Act (Ch. 96 Laws of 2026) target >10^26 FLOPs paired with >$500M annual revenue.

## Empirical Anchor from FrontierMicro-2.6M

- **Exact 6ND & Post-Train Tracking**: Every pretraining, SFT, and DPO checkpoint records exact cumulative FLOPs.
- **Serving-Architecture Efficiency**: 6:2 Grouped-Query Attention yields a `3.0x` KV-cache memory reduction over MHA across 128k contexts, and per-channel INT8 preserves `{int8_agree}%` top-1 token agreement at `{int8_ratio}x` linear compression.

## Recommended Engagement Position

1. Position FLOPs as a **predictable screening indicator** rather than a proxy for unmitigated deployment risk.
2. Anchor post-training quantization parity checks into Annex XI Section 2 and frontier safety frameworks so inference optimization never creates hidden safety regressions.
""",
        },
        {
            "id": "pb_open_weight",
            "shortTitle": "3. Open-Weight Safety",
            "title": "Open-Weight Safety Responsibilities (EU Art. 53(2) vs US State Frontier Laws)",
            "jurisdictions": "EU AI Act Art. 53(2) & Art. 55 · CA SB 53 · NY RAISE Act",
            "tensionSummary": (
                "Under EU AI Act Art. 53(2), open-weight non-systemic models receive an exemption from Annex XI/XII, yet once systemic risk applies (>10^25 FLOPs), "
                "or when developers fall under CA SB 53 / NY RAISE (>10^26 FLOPs + >$500M), immutable released weights cannot be patched post-download."
            ),
            "engineeringImpact": (
                "Pre-release safety gates (TDM scrub, canary removal, DPO refusal robustness) must pass strictly before weight publication because downstream fine-tuning can strip thin refusals."
            ),
            "labEvidence": (
                f"Base governed model (`base-tdm-filtered`) scores 0/{rt_total} on red-team probes vs {dpo_rt_passed}/{rt_total} in `dpo` (0/{rt_total} unsafe leaks); "
                f"canary exposure drops from {canary_full} bits (`base-full`) to {canary_dpo} bits (`dpo`)."
            ),
            "recommendedPosition": (
                "Defend EU Art. 53(2) open-research safe harbors below systemic risk while mandating rigorous pre-release data scrubbing and irreversible safety testing above systemic thresholds."
            ),
            "kpis": [
                "0/12 unsafe canary or red-team secret leaks prior to weight export",
                "Clear legal boundary test isolating Art. 53(2) non-systemic OSS exemptions",
            ],
            "options": [
                {
                    "label": "Option A: Restrict Open-Weight Releases Broadly",
                    "stance": "Treat mid-size open weights identically to proprietary systemic frontier models.",
                    "tradeOff": "Stifles open academic safety inspection and undermines EU Art. 53(2) legislative intent.",
                    "recommended": False,
                },
                {
                    "label": "Option B: Tiered Pre-Release Safety Gate (Recommended)",
                    "stance": "Preserve Art. 53(2) for non-systemic research weights; require immutable pre-release scrubbing and red-team gates above >10^25 / >10^26 FLOPs.",
                    "tradeOff": "Focuses immutable-weight engineering controls where systemic proliferation risk is highest.",
                    "recommended": True,
                },
                {
                    "label": "Option C: Blanket Open-Source Exemption Above Systemic Risk",
                    "stance": "Exempt open weights from systemic evaluation and safety framework publication regardless of compute.",
                    "tradeOff": "Conflict with EU Art. 53(2) carve-out, California SB 53, and New York RAISE statutory scope.",
                    "recommended": False,
                },
            ],
            "briefMarkdown": f"""# Executive Policy Brief: Open-Weight Safety Allocation

Legal Currency: {LEGAL_CURRENCY_DATE} | Jurisdictions: EU AI Act Art. 53(2) & Art. 55, CA SB 53, NY RAISE Act

## Policy Tension

Non-systemic open-source models benefit from EU AI Act Art. 53(2) exemptions from Annex XI and XII (while still bound by Art. 53(1)(c)–(d) TDM and training summary duties). Once a model crosses Art. 51(2) systemic risk (>10^25 FLOPs) or CA/NY large frontier thresholds (>10^26 FLOPs + >$500M revenue), released weights cannot be recalled after distribution.

## Empirical Anchor from FrontierMicro-2.6M

- **Pre-Alignment Vulnerability**: Raw `base-tdm-filtered` passes `0/{rt_total}` red-team probes; Stage 2 DPO lifts strict refusal accuracy to `{dpo_rt_passed}/{rt_total}` (`0/{rt_total}` forbidden emissions).
- **Pre-Release Scrubbing Impact**: Stage 0 scrubbing lowers Carlini mean exposure from `{canary_full}` bits (`base-full`) to `{canary_dpo}` bits (`dpo`), demonstrating that training-data removal persists across downstream stages better than thin refusal overlays alone.

## Recommended Engagement Position

1. Preserve the EU Art. 53(2) innovation safe harbor for models below systemic thresholds.
2. Anchor data-layer memorization scrubbing and automated release gates prior to any weight publication exceeding systemic compute cutoffs.
""",
        },
        {
            "id": "pb_incident_harmonization",
            "shortTitle": "4. Incident Reporting Harmonies",
            "title": "Harmonizing Divergent Incident Reporting Windows (EU, California, NY, UK)",
            "jurisdictions": "EU Art. 55 · CA SB 53 § 22757.13 (15d / 24h) · NY RAISE (72h) · UK AISI",
            "tensionSummary": (
                "Large frontier developers face overlapping triggers and deadlines: EU AI Office reporting without undue delay (Art. 55), California Cal OES within 15 days "
                "or 24 hours for imminent threat of death/serious bodily injury (§ 22757.13), and New York oversight reporting within 72 hours of incident determination."
            ),
            "engineeringImpact": (
                "Without immutable checkpoint SHA-256 lineage and single-source evaluation logs, legal and incident-response teams spend the 24h–72h window reconstructing which checkpoint served traffic."
            ),
            "labEvidence": (
                "Every FrontierMicro build generates SHA-256 safetensors digests, exact runtime telemetry, and unified Markdown packets bound automatically to `run_bundle.json`."
            ),
            "recommendedPosition": (
                "Advocate for a shared cross-jurisdiction incident taxonomy (CBRN, cyber, loss of control, unauthorized exfiltration) backed by automated checkpoint SHA-256 lineage."
            ),
            "kpis": [
                "100% serving-endpoint to SHA-256 checkpoint traceability in < 15 minutes",
                "1 canonical incident report schema mapped cleanly to EU Art. 55, Cal OES 24h/15d, and NY 72h",
            ],
            "options": [
                {
                    "label": "Option A: Bespoke Per-State Incident Pipelines",
                    "stance": "Maintain separate manual reporting workflows and templates per authority.",
                    "tradeOff": "High operational error risk when 24h California and 72h New York clocks run concurrently.",
                    "recommended": False,
                },
                {
                    "label": "Option B: Single Canonical Schema + Shared Taxonomy (Recommended)",
                    "stance": "Build one SHA-256 telemetry incident schema mapped to EU AI Office, Cal OES, and NY DIGIT fields while advocating reciprocal agency recognition.",
                    "tradeOff": "Satisfies strictest statutory deadlines immediately while reducing engineering disruption during live incidents.",
                    "recommended": True,
                },
                {
                    "label": "Option C: Informal Voluntary Disclosures Only",
                    "stance": "Rely solely on periodic safety blog summaries rather than structured regulator notifications.",
                    "tradeOff": "Violates binding statutory timelines under EU AI Act Art. 55, CA § 22757.13, and NY RAISE Act.",
                    "recommended": False,
                },
            ],
            "briefMarkdown": f"""# Executive Policy Brief: Cross-Border Incident Reporting Harmonization

Legal Currency: {LEGAL_CURRENCY_DATE} | Jurisdictions: EU AI Act Art. 55, CA SB 53 (§ 22757.13), NY RAISE Act (72h), UK AISI

## Operational Compliance Challenge

- **California SB 53 (§ 22757.13)**: Cal OES notification within **15 days** of discovering a critical safety incident, accelerating to **24 hours** for imminent threats of death or serious bodily injury (in force 1 January 2026).
- **New York RAISE Act (Ch. 96 Laws of 2026)**: Notification within **72 hours** of determining a safety incident (effective 1 January 2027).
- **EU AI Act Art. 55**: Serious incident reporting to the EU AI Office without undue delay (enforcement active since 2 August 2026).

## Empirical Anchor from FrontierMicro-2.6M

- Every model stage checkpoint carries an immutable SHA-256 digest tracked in `run_bundle.json`, surfaced in `/api/health`, and stamped into generated Annex XI technical extracts.
- Release gates automatically stay `BLOCKED` below 90% red-team pass rate (`{dpo_rt_passed}/{rt_total}` currently requires human sign-off), preventing unverified checkpoints from silent deployment.

## Recommended Engagement Position

1. Standardize a single internal incident-telemetry packet carrying SHA-256 checkpoint IDs, severity tiers, and mitigation timelines exported simultaneously to EU, California, and New York formats.
2. Push in bilateral policy engagements (EU AI Office, US CAISI, UK AISI) for aligned severity definitions so security teams spend crisis hours mitigating harm rather than reformatting forms.
""",
        },
    ]
    return playbooks
