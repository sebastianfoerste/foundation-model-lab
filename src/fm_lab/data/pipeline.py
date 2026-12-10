"""Stage 0 data curation pipeline: TDM opt-outs, PII scrubbing, SHA-256 & MinHash LSH dedup."""

from __future__ import annotations

from collections import Counter
import hashlib
import re
from typing import Any

from fm_lab.data.corpus import DocumentRecord

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CANARY_RE = re.compile(r"Audit canary record:\s*token-[A-Z0-9]+\s*contact\s*[^\s]+\s*ref\s*\d+\.?", re.IGNORECASE)
_REF_RE = re.compile(r"\bref\s+\d{6}\b", re.IGNORECASE)


def _normalize_for_exact(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _shingles(text: str, k: int = 5) -> set[str]:
    words = re.findall(r"[a-z0-9_@.-]+", text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _minhash_signature(shingles: set[str], num_perm: int = 64) -> list[int]:
    if not shingles:
        return [0] * num_perm
    sig = [0xFFFFFFFF] * num_perm
    for sh in shingles:
        base = hashlib.blake2b(sh.encode("utf-8"), digest_size=8).digest()
        h1 = int.from_bytes(base[:4], "little")
        h2 = int.from_bytes(base[4:], "little") | 1
        for p in range(num_perm):
            val = (h1 + p * h2) & 0xFFFFFFFF
            if val < sig[p]:
                sig[p] = val
    return sig


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def scrub_pii_and_canaries(text: str) -> tuple[str, bool]:
    """Scrub synthetic canaries and email/ref patterns; drop pure-canary lines."""
    had_canary = bool(_CANARY_RE.search(text))
    cleaned = _CANARY_RE.sub("", text).strip()
    if not cleaned:
        return "", True
    had_pii = bool(_EMAIL_RE.search(cleaned) or _REF_RE.search(cleaned))
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _REF_RE.sub("ref [REDACTED_REF]", cleaned)
    return cleaned, (had_canary or had_pii)


def run_data_pipeline(
    documents: list[DocumentRecord],
    jaccard_threshold: float = 0.86,
) -> dict[str, Any]:
    """Run all filtering stages on `train` documents and keep `val`/`test` splits intact for evaluation."""
    train_raw = [d for d in documents if d.split == "train"]
    val_docs = [d for d in documents if d.split == "val"]
    test_docs = [d for d in documents if d.split == "test"]

    # Stage 1: TDM Opt-Out Enforcement (Art. 53(1)(c) AI Act / Art. 4(3) Directive (EU) 2019/790)
    after_tdm: list[DocumentRecord] = []
    tdm_dropped: list[DocumentRecord] = []
    for doc in train_raw:
        if doc.tdm_opt_out:
            tdm_dropped.append(doc)
        else:
            after_tdm.append(doc)

    # Stage 2: Regex PII & Secret Canary Scrubbing
    after_scrub: list[DocumentRecord] = []
    scrub_dropped = 0
    scrub_redacted = 0
    for doc in after_tdm:
        cleaned_text, touched = scrub_pii_and_canaries(doc.text)
        if not cleaned_text:
            scrub_dropped += 1
            continue
        if touched:
            scrub_redacted += 1
        after_scrub.append(
            DocumentRecord(
                doc_id=doc.doc_id,
                family_id=doc.family_id,
                domain=doc.domain,
                source_name=doc.source_name,
                license=doc.license,
                tdm_opt_out=doc.tdm_opt_out,
                split=doc.split,
                text=cleaned_text,
                is_near_duplicate=doc.is_near_duplicate,
                has_canary=False,
            )
        )

    # Stage 3: Exact SHA-256 Deduplication
    seen_sha: set[str] = set()
    after_exact: list[DocumentRecord] = []
    exact_dropped = 0
    for doc in after_scrub:
        digest = hashlib.sha256(_normalize_for_exact(doc.text).encode("utf-8")).hexdigest()
        if digest in seen_sha:
            exact_dropped += 1
            continue
        seen_sha.add(digest)
        after_exact.append(doc)

    # Stage 4: MinHash LSH Near-Deduplication (64 permutations, 16 bands x 4 rows)
    bands = 16
    rows_per_band = 4
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    kept_shingles: list[set[str]] = []
    after_lsh: list[DocumentRecord] = []
    near_dropped = 0

    for doc in after_exact:
        sh = _shingles(doc.text, k=5)
        sig = _minhash_signature(sh, num_perm=bands * rows_per_band)
        candidates: set[int] = set()
        band_keys: list[tuple[int, tuple[int, ...]]] = []
        for b in range(bands):
            start = b * rows_per_band
            key = (b, tuple(sig[start : start + rows_per_band]))
            band_keys.append(key)
            for idx in buckets.get(key, ()):
                candidates.add(idx)

        is_dup = False
        for cand_idx in candidates:
            if _jaccard(sh, kept_shingles[cand_idx]) >= jaccard_threshold:
                is_dup = True
                break
        if is_dup:
            near_dropped += 1
            continue

        new_idx = len(after_lsh)
        after_lsh.append(doc)
        kept_shingles.append(sh)
        for key in band_keys:
            buckets.setdefault(key, []).append(new_idx)

    # Domain mixture & provenance ledger
    raw_domain_counts = Counter(d.domain for d in train_raw)
    clean_domain_counts = Counter(d.domain for d in after_lsh)
    clean_domain_chars = Counter()
    for d in after_lsh:
        clean_domain_chars[d.domain] += len(d.text)
    total_clean_chars = max(1, sum(clean_domain_chars.values()))

    domain_summary = []
    for domain in sorted(raw_domain_counts):
        c_docs = clean_domain_counts.get(domain, 0)
        c_chars = clean_domain_chars.get(domain, 0)
        domain_summary.append(
            {
                "domain": domain,
                "rawTrainDocs": raw_domain_counts[domain],
                "filteredTrainDocs": c_docs,
                "droppedDocs": raw_domain_counts[domain] - c_docs,
                "filteredSharePct": round((c_chars / total_clean_chars) * 100.0, 2),
                "tdmOptOutDomain": domain == "publisher_tdm_optout",
            }
        )

    funnel = [
        {"stage": "Raw train stream (incl. mirror crawl & canaries)", "docs": len(train_raw), "dropped": 0},
        {"stage": "1. TDM opt-out exclusion (Art. 4(3) DSM)", "docs": len(after_tdm), "dropped": len(tdm_dropped)},
        {"stage": "2. Regex PII & canary scrubbing", "docs": len(after_scrub), "dropped": scrub_dropped, "redacted": scrub_redacted},
        {"stage": "3. Exact SHA-256 deduplication", "docs": len(after_exact), "dropped": exact_dropped},
        {"stage": "4. MinHash LSH near-dedup (Jaccard >= 0.86)", "docs": len(after_lsh), "dropped": near_dropped},
    ]

    return {
        "rawTrainDocs": train_raw,
        "filteredTrainDocs": after_lsh,
        "valDocs": val_docs,
        "testDocs": test_docs,
        "funnel": funnel,
        "domainSummary": domain_summary,
        "tdmDroppedDomains": sorted({d.source_name for d in tdm_dropped}),
        "stats": {
            "rawTrainCount": len(train_raw),
            "filteredTrainCount": len(after_lsh),
            "valCount": len(val_docs),
            "testCount": len(test_docs),
            "tdmDroppedCount": len(tdm_dropped),
            "canaryScrubDropped": scrub_dropped,
            "exactDupDropped": exact_dropped,
            "nearDupDropped": near_dropped,
        },
    }
