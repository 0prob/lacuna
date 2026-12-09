"""Novelty screening: is this idea already documented, and how hard did we
look before answering?

The central design decision: novelty is never a boolean. `Novelty.score` is
this engine's best estimate of P(not already documented), `lo`/`hi` bracket
it, and every probe that produced that estimate is persisted alongside it
(`NoveltyProbe`, stored via `Store.put_idea`). A later run — with a better
query, a newly harvested source, or just more patience — can revisit the same
idea and strengthen or overturn the verdict without losing what was already
tried. "We did not find it" and "it does not exist" are different claims, and
collapsing them is the single most common way a discovery engine embarrasses
itself: declaring textbook material "novel" because the search was shallow.

Query formulation, not just retrieval, is where false novelty actually comes
from: the same idea named differently in two fields is invisible to a single
literal-text query. So every idea gets several queries — the raw statement,
extracted key terms, and (when a backend is available) a jargon-translation
pass that restates the claim in 2-3 other fields' vocabulary — fused with
reciprocal rank fusion so no single source or query dominates the verdict.
"""

from __future__ import annotations

import math

from .corpus import Corpus
from .llm import LLMUnavailable, cosine, get_embedder
from .store import Store
from .types import Idea, Novelty, NoveltyProbe, Verdict
from .util import get_logger, reciprocal_rank_fusion, tokens, truncate

log = get_logger("lacuna.novelty")

JARGON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["queries"],
    "properties": {
        "queries": {
            "type": "array", "minItems": 2, "maxItems": 5,
            "items": {"type": "string"},
            "description": "Short search-engine-style queries (5-10 words each) "
                           "that would find this same underlying claim if it exists "
                           "under DIFFERENT field-specific terminology than the "
                           "original statement.",
        },
    },
}
JARGON_SYSTEM = (
    "You translate a claim into the terminology of adjacent fields, because the "
    "single highest-yield source of false novelty is a claim that already exists "
    "under a different field's vocabulary. Do not just paraphrase — genuinely "
    "shift disciplinary framing (e.g. a biology mechanism restated in control-"
    "theory terms, or a CS technique restated in the applied-math field that "
    "invented it decades earlier)."
)


def _keyword_queries(idea: Idea, n: int) -> list[str]:
    words = tokens(idea.text(), min_chars=4)
    seen, uniq = set(), []
    for w in words:
        if w not in seen:
            seen.add(w)
            uniq.append(w)
    chunks = []
    step = max(3, len(uniq) // max(1, n))
    for i in range(0, len(uniq), step):
        chunk = uniq[i:i + 6]
        if len(chunk) >= 2:
            chunks.append(" ".join(chunk))
        if len(chunks) >= n:
            break
    return chunks or [idea.title or idea.statement[:80]]


def _subject_terms(idea: Idea) -> list[str]:
    """The phrases the claim is actually about. Operators that know them
    (a bridge's A and C) declare them in `structured.query_terms`; otherwise
    fall back to the claim's most distinctive tokens."""
    declared = (idea.structured or {}).get("query_terms") if isinstance(idea.structured, dict) else None
    if declared:
        return [str(t).lower() for t in declared if str(t).strip()]
    seen: list[str] = []
    for w in tokens(f"{idea.title} {idea.statement}", min_chars=4):
        if w not in seen:
            seen.append(w)
    return seen[:12]


def _formulate_queries(llm, idea: Idea, cfg) -> list[str]:
    n = cfg.novelty.queries_per_idea
    subject = _subject_terms(idea)
    declared = bool((idea.structured or {}).get("query_terms")) if isinstance(idea.structured, dict) else False
    # Template boilerplate ("connected through", "the literature links") in a
    # query only dilutes retrieval; query on the subject terms themselves.
    queries = [" ".join(subject)] if declared else [idea.statement[:200]]
    queries += _keyword_queries(idea, max(1, n // 2)) if not declared else \
        [f"{a} {b}" for i, a in enumerate(subject) for b in subject[i + 1:]]
    if llm.enabled and len(queries) < n:
        try:
            parsed, resp = llm.json(
                f"CLAIM: {idea.statement}\n\nGenerate cross-disciplinary search "
                f"queries for this claim.",
                JARGON_SCHEMA, system=JARGON_SYSTEM, effort="low",
            )
            idea.cost_usd += resp.cost_usd
            idea.tokens += resp.tokens
            queries += [q for q in (parsed or {}).get("queries", [])][: n - len(queries)]
        except LLMUnavailable as exc:
            log.info("jargon-translation queries skipped: %s", exc)
    # De-dup while preserving order; cap at n.
    out, seen = [], set()
    for q in queries:
        key = q.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(q.strip())
        if len(out) >= n:
            break
    return out


def _containment(subject: list[str], doc_text: str) -> float:
    """Fraction of the claim's subject terms present in a document.

    Jaccard between a claim and an abstract is dominated by the abstract's
    length and is near zero for every pair, so it cannot tell "already
    documented" from "unrelated". Containment asks the right question: does
    this document talk about everything the claim talks about? For a bridge
    (subject = [A, C]) a value of 1.0 means a paper already discusses A and C
    together — the exact definition of the bridge being known."""
    if not subject:
        return 0.0
    text = " " + " ".join(_stem(w) for w in tokens(doc_text, min_chars=2)) + " "
    hits = 0
    for term in subject:
        words = [_stem(w) for w in (tokens(term, min_chars=2) or [term])]
        if f" {' '.join(words)} " in text or all(f" {w} " in text for w in words):
            hits += 1
    return hits / len(subject)


def _window_containment(subject: list[str], doc_text: str, window_words: int = 25) -> float:
    """Best fraction of `subject` terms co-occurring within a local token window."""
    if not subject:
        return 0.0
    if len(subject) == 1:
        return _containment(subject, doc_text)
    stemmed = [_stem(w) for w in tokens(doc_text, min_chars=2)]
    if not stemmed:
        return 0.0
    if len(stemmed) <= window_words:
        return _containment(subject, doc_text)
    term_words = [[_stem(w) for w in (tokens(t, min_chars=2) or [t])] for t in subject]
    best = 0.0
    step = max(1, window_words // 3)
    for start in range(0, len(stemmed), step):
        win = " " + " ".join(stemmed[start : start + window_words]) + " "
        hits = sum(
            1 for words in term_words
            if f" {' '.join(words)} " in win or all(f" {w} " in win for w in words)
        )
        best = max(best, hits / len(subject))
        if best >= 1.0:
            return 1.0
    return best


def _proximity_sim(subject: list[str], doc_text: str, known_sim: float) -> float:
    """Full-text containment discounted when terms never appear near each other."""
    sim = _containment(subject, doc_text)
    if len(subject) >= 2 and sim >= known_sim:
        prox = _window_containment(subject, doc_text)
        if prox < known_sim:
            sim = min(sim, max(0.0, known_sim - 0.15))
    return sim


def _stem(word: str) -> str:
    """Plural folding only ("nitrates" -> "nitrate"). A miss here is a false
    novelty claim, which is the failure this module exists to prevent."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def screen(store: Store, corpus: Corpus, llm, idea: Idea, cfg) -> Novelty:
    """Run the full screening pipeline and return a Novelty verdict.

    Does not mutate `idea` beyond cost/token accounting; caller assigns
    `idea.novelty = screen(...)`.
    """
    queries = _formulate_queries(llm, idea, cfg)
    probes: list[NoveltyProbe] = []
    rankings: list[list[str]] = []
    hit_meta: dict[str, dict] = {}
    hits_per_query = cfg.novelty.hits_per_query

    subject = _subject_terms(idea)
    known_sim = cfg.novelty.known_sim
    unfound_sim = cfg.novelty.unfound_sim

    # 1. Local-corpus pre-screen: abort before spending network or LLM budget
    # if prior art is already sitting in the local ledger.
    local_best = 0.0
    local_top: list[dict] = []
    local_hits = store.search_docs(" ".join(subject), limit=5) if subject else []
    if local_hits:
        for doc_id, _ in local_hits:
            d = store.get_doc(doc_id)
            if not d:
                continue
            sim = _proximity_sim(subject, d.text(), known_sim)
            entry = {
                "id": d.id, "title": d.title, "year": d.year,
                "sim": round(sim, 3), "url": d.url, "source": d.source,
            }
            local_top.append(entry)
            if d.id not in hit_meta or hit_meta[d.id]["sim"] < sim:
                hit_meta[d.id] = entry
        local_top.sort(key=lambda h: -h["sim"])
        local_best = local_top[0]["sim"] if local_top else 0.0
        probes.append(NoveltyProbe(
            query=" ".join(subject), source="local_corpus",
            n_hits=len(local_top), top_sim=local_best, top_hits=local_top[:5],
        ))
        if local_best >= known_sim:
            return Novelty(
                score=max(0.02, 0.35 - (local_best - known_sim)),
                lo=0.0, hi=0.45,
                nearest=local_top[:8], probes=probes,
                sources_searched=["local_corpus"],
                verdict="known",
                note=(f"strong match (sim={local_best:.2f}) found in local corpus "
                      f"before external probing"),
            )

    embedder = get_embedder(cfg)
    idea_vec = embedder.embed_one(idea.text()) if embedder.is_semantic else []

    sources = list(cfg.corpus.sources)  # opt-in only; s2 is excluded unless configured
    for q in queries:
        results = corpus.search(q, sources=sources, limit=hits_per_query)
        for source_name, docs in results.items():
            ranking = []
            top_hits = []
            doc_vecs = (
                embedder.embed([d.text() for d in docs])
                if (embedder.is_semantic and docs) else []
            )
            for idx, d in enumerate(docs):
                sim = _proximity_sim(subject, d.text(), known_sim)
                if doc_vecs and idea_vec:
                    sem = cosine(idea_vec, doc_vecs[idx])
                    sim = max(sim, sem * 0.9)
                ranking.append(d.id)
                top_hits.append({
                    "id": d.id, "title": d.title, "year": d.year,
                    "sim": round(sim, 3), "url": d.url, "source": d.source,
                })
                if d.id not in hit_meta or hit_meta[d.id]["sim"] < sim:
                    hit_meta[d.id] = top_hits[-1]
            top_hits.sort(key=lambda h: -h["sim"])
            err = corpus.last_error(source_name) if hasattr(corpus, "last_error") else ""
            probes.append(NoveltyProbe(
                query=q, source=source_name, n_hits=len(docs),
                top_sim=top_hits[0]["sim"] if top_hits else 0.0,
                top_hits=top_hits[:5], error=err,
            ))
            if ranking:
                rankings.append(ranking)

    fused = reciprocal_rank_fusion(rankings, k=cfg.novelty.rrf_k)
    top_fused = sorted(fused.items(), key=lambda kv: -kv[1])[:10]
    nearest = [hit_meta[doc_id] for doc_id, _ in top_fused if doc_id in hit_meta]
    if not nearest and local_top:
        nearest = local_top[:8]

    lexical_best = max(local_best, max((h["sim"] for h in nearest), default=0.0))
    ext_probes = [p for p in probes if p.source != "local_corpus"]
    sources_searched = sorted({p.source for p in ext_probes if not p.error})
    n_real_probes = sum(1 for p in ext_probes if not p.error)

    novelty = Novelty(probes=probes, sources_searched=sources_searched,
                      nearest=nearest[:8])

    searched_well = len(sources_searched) >= cfg.novelty.min_sources_agree and \
        n_real_probes >= 4

    if lexical_best >= known_sim:
        novelty.score = max(0.02, 0.35 - (lexical_best - known_sim))
        novelty.verdict = "known"
        novelty.note = (f"strong textual overlap (sim={lexical_best:.2f}) with "
                        f"existing literature; likely already documented")
    elif lexical_best <= unfound_sim and searched_well:
        # No match after a real search across multiple sources: raise novelty,
        # but never to certainty — absence of evidence is weak evidence of
        # absence, and this corpus is a sample, not the literature.
        novelty.score = 0.72
        novelty.verdict = "no_prior_art_found"
        novelty.note = (f"no close match found (best sim={lexical_best:.2f}) after "
                        f"{len(probes)} probes across {len(sources_searched)} "
                        f"sources; absence of a match is evidence, not proof")
    else:
        novelty.score = 0.5 - 0.3 * (lexical_best - unfound_sim) / max(1e-6, known_sim - unfound_sim)
        novelty.score = max(0.15, min(0.85, novelty.score))
        novelty.verdict = "uncertain"
        novelty.note = (f"moderate overlap (sim={lexical_best:.2f}) or thin search "
                        f"coverage ({len(sources_searched)} sources); genuinely "
                        f"uncertain")

    # Confidence interval width shrinks with real search coverage — a verdict
    # from one probe on one source is not the same claim as one from twelve
    # probes across four sources, even at an identical point estimate.
    coverage = min(1.0, n_real_probes / max(1, cfg.novelty.queries_per_idea * 2))
    half_width = 0.35 * (1.0 - coverage) + 0.05
    novelty.lo = max(0.0, novelty.score - half_width)
    novelty.hi = min(1.0, novelty.score + half_width)
    return novelty
