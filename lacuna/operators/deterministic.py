"""LLM-free operators. These run the concept graph directly and are what make
Lacuna produce real, gradeable candidates with zero model access.

Statements are templated, not composed — deliberately. A templated sentence
is unglamorous but it is exactly as true as the graph evidence backing it,
which is the property every downstream verifier and the novelty screen both
rely on. `llm_assisted.refine` (see `llm_assisted.py`) is what turns these
into fluent, well-argued claims once a backend is available; nothing here
depends on that step happening.
"""

from __future__ import annotations

import re

from ..graph import Bridge, direct_cooc, domain_terms, find_bridges, gap_terms
from ..util import jload
from ..types import ClaimClass, Generation, Idea, Seed
from . import register


@register("abc_bridge", "deterministic")
def abc_bridge(store, cfg, llm, seed: Seed) -> Generation:
    """Swanson ABC bridging: propose that A and C are connected through their
    shared, well-documented relationship to B, when A and C themselves are
    rarely or never discussed together.

    This is the operator with an actual track record — Swanson's fish-oil/
    Raynaud's and magnesium/migraine results came from exactly this pattern,
    found by a human running the equivalent query by hand. Automating the
    search is the entire contribution; the claim itself still needs a real
    check (`verify/`) before it means anything.
    """
    seed_term_id = None
    if seed.concepts:
        ids = domain_terms(store, seed.concepts, limit=1)
        seed_term_id = ids[0] if ids else None
    bridges = find_bridges(
        store, seed_term=seed_term_id, min_leg_n=2, max_direct_ac=0,
        limit=cfg.generate.candidates_per_iteration * 3,
        exclude_pairs=_proposed_pairs(store),
    )
    ideas = []
    for br in bridges[: cfg.generate.candidates_per_iteration]:
        ideas.append(_bridge_to_idea(br, seed, operator="abc_bridge"))
    return Generation(ideas=ideas, note=f"{len(bridges)} bridges found")


def _proposed_pairs(store) -> set[tuple[int, int]]:
    """Pairs already proposed by any earlier run. Without this the operator
    re-derives the same top bridges every pull and every result after the
    first iteration is a duplicate the dedup gate has to throw away."""
    out: set[tuple[int, int]] = set()
    for (raw,) in store.conn.execute(
            "SELECT structured FROM idea WHERE operator IN ('abc_bridge', 'concept_bridge')"):
        br = (jload(raw, {}) or {}).get("bridge") or {}
        a, c = br.get("a_id"), br.get("c_id")
        if isinstance(a, int) and isinstance(c, int):
            out.add((min(a, c), max(a, c)))
    return out


def _bridge_to_idea(br: Bridge, seed: Seed, operator: str) -> Idea:
    statement = (
        f"{br.a_name.capitalize()} and {br.c_name} are connected through "
        f"{br.b_name}: the literature links {br.a_name} to {br.b_name}, and "
        f"separately links {br.b_name} to {br.c_name}, but rarely or never "
        f"states a direct relationship between {br.a_name} and {br.c_name}."
    )
    rationale = (
        f"'{br.a_name}'-'{br.b_name}' association NPMI={br.npmi_ab:.2f} "
        f"(first documented {br.ab_first_year or 'unknown'}, polarity={br.ab_polarity}); "
        f"'{br.b_name}'-'{br.c_name}' NPMI={br.npmi_bc:.2f} "
        f"(first documented {br.bc_first_year or 'unknown'}, polarity={br.bc_polarity}). "
        f"Direct co-occurrence of '{br.a_name}' and '{br.c_name}' in the harvested "
        f"corpus: {br.direct_ac} documents. Same-sentence leg hits: {br.sentence_coocs}. "
        f"Bridge score {br.strength:.2f}."
    )
    idea = Idea(
        title=f"{br.a_name} ↔ {br.c_name} via {br.b_name}",
        statement=statement,
        rationale=rationale,
        operator=operator,
        domain=seed.domain,
        seed=seed,
        claim_class=ClaimClass.EMPIRICAL_NEW,
        structured={
            "query_terms": [br.a_name, br.c_name],
            "bridge": {"a": br.a_name, "b": br.b_name, "c": br.c_name,
                       "a_id": br.a, "b_id": br.b, "c_id": br.c,
                       "npmi_ab": round(br.npmi_ab, 3), "npmi_bc": round(br.npmi_bc, 3),
                       "ab_polarity": br.ab_polarity, "bc_polarity": br.bc_polarity,
                       "sentence_coocs": br.sentence_coocs,
                       "strength": br.strength, "direct_ac": br.direct_ac,
                       "ab_docs": br.ab_docs, "bc_docs": br.bc_docs},
        },
        tags=["abc_bridge", "graph"],
    )
    idea.valuation.falsifier = (
        f"A study directly testing {br.a_name} against {br.c_name} finds no "
        f"relationship, or the literature already contains such a study."
    )
    idea.valuation.next_action = (
        f"Search specifically for '{br.a_name} {br.c_name}' together; if absent, "
        f"this is a testable hypothesis worth a literature-review writeup or a "
        f"small pilot study."
    )
    return idea


@register("isolated_gap", "deterministic")
def isolated_gap(store, cfg, llm, seed: Seed) -> Generation:
    """Surface concepts with substantial literature but an unusually sparse
    connection to the rest of the graph.

    This is not itself a claim — it is a *question*: "why hasn't X been
    connected to anything?" Sometimes the answer is boring (it's a dead end);
    sometimes it is the field genuinely hasn't looked. The operator can't tell
    the difference, which is exactly why the claim class is CONCEPTUAL and the
    idea is framed as a research question, not an assertion.
    """
    gaps = gap_terms(store, min_df=4, limit=cfg.generate.candidates_per_iteration)
    ideas = []
    for tid, name, df in gaps:
        idea = Idea(
            title=f"Under-connected concept: {name}",
            statement=(
                f"'{name}' appears in {df} harvested documents but co-occurs "
                f"with very few distinct other concepts in the corpus — it may "
                f"be a genuinely isolated finding, or a connection to adjacent "
                f"work has simply not been made yet."
            ),
            rationale=(
                f"High document frequency ({df}) with low graph degree is the "
                f"anomaly signature: well-studied but poorly integrated."
            ),
            operator="isolated_gap",
            domain=seed.domain,
            seed=seed,
            claim_class=ClaimClass.CONCEPTUAL,
            structured={"term": name, "df": df, "query_terms": [name]},
            tags=["gap", "graph"],
        )
        idea.valuation.next_action = (
            f"Run a broader literature search on '{name}' outside this corpus's "
            f"source mix; if the isolation holds, propose why it should connect."
        )
        ideas.append(idea)
    return Generation(ideas=ideas, note=f"{len(gaps)} gap terms")


@register("morphological_combo", "deterministic")
def morphological_combo(store, cfg, llm, seed: Seed) -> Generation:
    """Zwicky morphological analysis: cross two term sets from different
    seed domains and keep only combinations that are graph-novel (near-zero
    direct co-occurrence) but each individually well-attested. This is
    exploratory-creativity in Boden's sense (recombination within a known
    space), not transformational — it will surface plenty of nonsense, which
    is why every output here is CONCEPTUAL and cheap to discard, not a claim
    presented as tested.
    """
    if len(seed.concepts) < 2:
        return Generation(note="needs >=2 seed concepts; skipped")
    ids = domain_terms(store, seed.concepts, limit=6)
    if len(ids) < 2:
        return Generation(note="seed concepts not resolvable in graph")
    names = store.term_names(ids)
    ideas = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            direct = direct_cooc(store.conn, a, b)
            if direct > 1:
                continue
            na, nb = names.get(a, ""), names.get(b, "")
            if not na or not nb:
                continue
            idea = Idea(
                title=f"Cross: {na} x {nb}",
                statement=(
                    f"Applying methods or findings from work on '{na}' to the "
                    f"problem of '{nb}' (or vice versa) has little to no direct "
                    f"precedent in the harvested literature."
                ),
                rationale=f"Direct co-occurrence of '{na}' and '{nb}': {direct} documents.",
                operator="morphological_combo",
                domain=seed.domain, seed=seed,
                claim_class=ClaimClass.CONCEPTUAL,
                structured={"a": na, "b": nb, "direct": direct, "query_terms": [na, nb]},
                tags=["morphological", "combinatorial"],
            )
            idea.valuation.next_action = (
                f"Read one strong paper on each side; assess whether the cross "
                f"is a real methodological transplant or a coincidence of "
                f"vocabulary."
            )
            ideas.append(idea)
            if len(ideas) >= cfg.generate.candidates_per_iteration:
                return Generation(ideas=ideas, note="capped")
    return Generation(ideas=ideas)


_CON_NEG = re.compile(
    r"\b(no evidence|does not|did not|failed to|no significant|null result|"
    r"contrary to|refute[sd]?|disprove[sd]?|inconsistent with|no effect)\b", re.I)
_CON_POS = re.compile(
    r"\b(confirm(?:s|ed)?|support[s]?|consistent with|demonstrate[sd]?|"
    r"validat(?:e|ed|es)|significant(?:ly)?\s+(?:improv|increas|reduc|decreas))\b", re.I)


@register("contradiction_mine", "deterministic")
def contradiction_mine(store, cfg, llm, seed: Seed) -> Generation:
    """Find pairs of harvested documents sharing strong terms/concepts where one
    reports positive/supporting evidence and the other reports null/negating
    evidence."""
    rows = store.conn.execute(
        "SELECT c.a, c.b, ta.name, tb.name, c.n "
        "FROM cooc c JOIN term ta ON ta.id=c.a JOIN term tb ON tb.id=c.b "
        "WHERE c.n >= 2 ORDER BY c.n DESC LIMIT 120"
    ).fetchall()
    if seed.concepts:
        keys = [k.lower() for k in seed.concepts]
        filtered = [r for r in rows if any(k in r[2] or k in r[3] for k in keys)]
        if filtered:
            rows = filtered

    ideas: list[Idea] = []
    seen_pairs: set[tuple[str, str]] = set()
    for a, b, na, nb, _ in rows:
        doc_rows = store.conn.execute(
            "SELECT d.id, d.title, d.abstract, d.year FROM doc d "
            "JOIN doc_term dt1 ON dt1.doc_id=d.id AND dt1.term_id=? "
            "JOIN doc_term dt2 ON dt2.doc_id=d.id AND dt2.term_id=? "
            "LIMIT 12", (a, b),
        ).fetchall()
        pos_doc = neg_doc = None
        for did, title, abstract, year in doc_rows:
            text = f"{title}. {abstract}"
            has_neg = bool(_CON_NEG.search(text))
            has_pos = bool(_CON_POS.search(text))
            if has_pos and not has_neg and pos_doc is None:
                pos_doc = (did, title, year)
            elif has_neg and not has_pos and neg_doc is None:
                neg_doc = (did, title, year)
            if pos_doc and neg_doc:
                break
        if not (pos_doc and neg_doc):
            continue
        pair_key = (min(pos_doc[0], neg_doc[0]), max(pos_doc[0], neg_doc[0]))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        idea = Idea(
            title=f"Contradiction on {na} + {nb}",
            statement=(
                f"Harvested studies disagree on the relationship between '{na}' and "
                f"'{nb}': [{pos_doc[0]}] ({pos_doc[2]}) reports supporting evidence "
                f"while [{neg_doc[0]}] ({neg_doc[2]}) reports a null or contradicting result."
            ),
            rationale=(
                f"Positive doc: {pos_doc[1]!r} ({pos_doc[0]}). "
                f"Contradicting doc: {neg_doc[1]!r} ({neg_doc[0]})."
            ),
            operator="contradiction_mine",
            domain=seed.domain,
            seed=seed,
            claim_class=ClaimClass.EMPIRICAL_PUBLIC,
            structured={"query_terms": [na, nb], "pos_doc": pos_doc[0], "neg_doc": neg_doc[0]},
            tags=["contradiction", "graph"],
        )
        idea.valuation.falsifier = (
            f"The apparent contradiction between {pos_doc[0]} and {neg_doc[0]} is "
            f"explained by different endpoints, populations, or experimental conditions."
        )
        idea.valuation.next_action = (
            f"Compare methods and sample sizes of {pos_doc[0]} vs {neg_doc[0]}."
        )
        ideas.append(idea)
        if len(ideas) >= cfg.generate.candidates_per_iteration:
            break
    return Generation(ideas=ideas, note=f"{len(ideas)} contradictions")


@register("concept_bridge", "deterministic")
def concept_bridge(store, cfg, llm, seed: Seed) -> Generation:
    """Bridge canonical `kind='concept'` terms (MeSH, OpenAlex topics, conditions)
    that have zero direct co-occurrence but share a bridging concept or term."""
    concept_ids = [
        r[0] for r in store.conn.execute(
            "SELECT id FROM term WHERE kind='concept' AND df>=2 ORDER BY df DESC LIMIT 20"
        ).fetchall()
    ]
    if not concept_ids:
        return Generation(note="no canonical concepts indexed yet")
    exclude = _proposed_pairs(store)
    ideas: list[Idea] = []
    for cid in concept_ids[:5]:
        bridges = find_bridges(
            store, seed_term=cid, min_leg_n=2, max_direct_ac=0,
            limit=cfg.generate.candidates_per_iteration, exclude_pairs=exclude,
        )
        for br in bridges:
            ideas.append(_bridge_to_idea(br, seed, operator="concept_bridge"))
            exclude.add((min(br.a, br.c), max(br.a, br.c)))
            if len(ideas) >= cfg.generate.candidates_per_iteration:
                return Generation(ideas=ideas, note=f"{len(ideas)} concept bridges")
    return Generation(ideas=ideas, note=f"{len(ideas)} concept bridges")
