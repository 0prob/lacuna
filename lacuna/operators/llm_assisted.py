"""LLM-assisted operators.

Each operator here is a structured prompt over a grounded seed — never a bare
"generate an idea" prompt, which is precisely the pattern the Stanford study
(Si/Yang/Hashimoto) found collapses into repetitive, low-diversity output at
scale. Grounding comes from the concept graph (a bridge, a gap term, a
domain's real vocabulary), so the model is elaborating on structure that
already exists in the literature rather than free-associating.

Every operator asks for a JSON object matching IDEA_SCHEMA, so the output
slots directly into `Idea` without a parsing step, and every operator sets
`Generation.error` instead of raising when the backend is unavailable — the
scheduler sees an empty, zero-reward pull, not a crash.
"""

from __future__ import annotations

from ..llm import LLMUnavailable
from ..types import ClaimClass, Generation, Idea, Seed
from ..util import get_logger
from . import register

log = get_logger("lacuna.operators.llm")

IDEA_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ideas"],
    "properties": {
        "ideas": {
            "type": "array",
            "maxItems": 6,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["title", "statement", "rationale", "claim_class",
                             "falsifier", "next_action"],
                "properties": {
                    "title": {"type": "string"},
                    "statement": {
                        "type": "string",
                        "description": "One falsifiable sentence. No hedging, no 'may' or 'could'.",
                    },
                    "rationale": {"type": "string"},
                    "claim_class": {
                        "type": "string",
                        "enum": ["formal", "computational", "empirical_public",
                                 "empirical_new", "predictive", "conceptual"],
                    },
                    "falsifier": {
                        "type": "string",
                        "description": "The single concrete observation that would prove this wrong.",
                    },
                    "next_action": {
                        "type": "string",
                        "description": "What a person with a laptop does this week to test it.",
                    },
                },
            },
        },
    },
}

SYSTEM = (
    "You are the generation stage of an automated discovery engine. You are given "
    "a grounded seed drawn from real literature co-occurrence data, not a free "
    "prompt. Your job is to turn that structural signal into specific, falsifiable "
    "claims — not to write an essay about the topic.\n\n"
    "Rules:\n"
    "- Every statement must be a single sentence that could be shown false by a "
    "specific observation. Vague or unfalsifiable statements are worthless here.\n"
    "- Prefer the SPECIFIC and NARROW claim over the general and sweeping one. "
    "'Compound X reduces symptom Y in condition Z by mechanism W' beats "
    "'X might help with Y'.\n"
    "- Do not hedge with 'may', 'could', 'potentially' in the statement itself — "
    "state it as a testable claim; uncertainty belongs in the rationale.\n"
    "- If the seed data does not support a genuinely novel and specific claim, "
    "return fewer ideas rather than padding with generic ones. Zero good ideas is "
    "a better result than five weak ones.\n"
    "- You do not have web access. Do not claim something is novel — you are not "
    "the novelty judge; that is a separate pipeline stage. State the claim; let "
    "downstream stages check it against the literature."
)


def _to_ideas(parsed: dict | None, operator: str, seed: Seed, resp) -> list[Idea]:
    ideas = []
    for it in (parsed or {}).get("ideas", []) or []:
        try:
            cls = ClaimClass(it.get("claim_class", "unknown"))
        except ValueError:
            cls = ClaimClass.UNKNOWN
        idea = Idea(
            title=str(it.get("title", ""))[:200],
            statement=str(it.get("statement", "")),
            rationale=str(it.get("rationale", "")),
            claim_class=cls,
            operator=operator,
            domain=seed.domain,
            seed=seed,
            cost_usd=resp.cost_usd / max(1, len((parsed or {}).get("ideas", [1]))),
            tokens=resp.tokens // max(1, len((parsed or {}).get("ideas", [1]))),
            tags=[operator, "llm"],
        )
        idea.valuation.falsifier = str(it.get("falsifier", ""))
        idea.valuation.next_action = str(it.get("next_action", ""))
        if idea.statement:
            ideas.append(idea)
    return ideas


def _call(llm, prompt: str, operator: str, seed: Seed) -> Generation:
    if not llm.enabled:
        return Generation(error="no llm backend available")
    try:
        parsed, resp = llm.json(prompt, IDEA_SCHEMA, system=SYSTEM, effort="high",
                                cache_system=True)
    except LLMUnavailable as exc:
        return Generation(error=str(exc))
    ideas = _to_ideas(parsed, operator, seed, resp)
    return Generation(ideas=ideas, cost_usd=resp.cost_usd, tokens=resp.tokens,
                      llm_calls=1)


@register("triz_contradiction", "llm_assisted")
def triz_contradiction(store, cfg, llm, seed: Seed) -> Generation:
    """TRIZ-style contradiction resolution: find where improving one property
    of a system in the seed domain seems to force a tradeoff in another, then
    ask for a separation principle (in time, in space, in scale, in condition)
    that resolves it without compromise — the historically highest-yield TRIZ
    move, per the original 40,000-patent analysis it was mined from.
    """
    context = _domain_context(store, seed)
    prompt = f"""Seed domain: {seed.domain or seed.question or 'general'}
Grounded context from the literature (co-occurring concepts and terms actually
found in the harvested corpus):
{context}

Apply TRIZ contradiction analysis:
1. Identify a genuine engineering/scientific contradiction in this domain — where
   improving property X seems to force property Y to get worse, and every
   existing approach just picks a different point on that tradeoff curve.
2. Propose a specific separation principle that resolves it without the
   tradeoff: separate in time (different phases), in space (different parts of
   the system), in scale (different levels), in condition (different regimes),
   or via a phase transition / state change.
3. State the result as a falsifiable claim: "under conditions C, approach A
   achieves both X and Y where prior approaches achieved at most one."

Return up to 3 ideas. Each must name the specific contradiction being resolved."""
    return _call(llm, prompt, "triz_contradiction", seed)


@register("conceptual_blend", "llm_assisted")
def conceptual_blend(store, cfg, llm, seed: Seed) -> Generation:
    """Fauconnier-Turner conceptual blending over two grounded input spaces:
    take structure from domain A and domain B (drawn from real co-occurring
    terms, not arbitrary categories) and construct a blended space that
    inherits selected structure from both, then ask what that blend predicts
    that neither parent space does on its own — the actual test of whether a
    blend is generative rather than decorative.
    """
    context = _domain_context(store, seed)
    prompt = f"""Seed domain: {seed.domain or seed.question or 'general'}
Grounded context (real co-occurring concepts from the harvested literature):
{context}

Construct a conceptual blend:
1. Identify two distinct structured input spaces implied by this context (e.g.
   two mechanisms, two mathematical structures, two engineering paradigms).
2. Name the cross-space mapping: which elements of space A correspond to which
   elements of space B, and why that correspondence is principled rather than
   superficial wordplay.
3. Build the blended space: what structure does it inherit from each parent,
   and — critically — what NEW structure emerges in the blend that was present
   in neither parent alone (emergent structure is what separates a real blend
   from a mere analogy)?
4. State what the blend predicts, as a falsifiable claim.

A blend that just restates one parent space in the vocabulary of the other is
a failure — discard it rather than reporting it. Return up to 3 ideas."""
    return _call(llm, prompt, "conceptual_blend", seed)


@register("abduction", "llm_assisted")
def abduction(store, cfg, llm, seed: Seed) -> Generation:
    """Abductive inference to the best explanation: given an anomaly or an
    under-explained pattern in the seed context, generate candidate
    explanations and keep the ones that are simplest, most consistent with
    known mechanism, and — the part that makes this different from free
    speculation — generate a NEW prediction distinguishable from the leading
    existing explanation.
    """
    context = _domain_context(store, seed)
    prompt = f"""Seed domain: {seed.domain or seed.question or 'general'}
Grounded context (real co-occurring concepts from the harvested literature):
{context}

Apply abductive reasoning (inference to the best explanation):
1. Identify a specific pattern, anomaly, or under-explained observation implied
   by this context — something that keeps showing up in the literature without
   a fully satisfying mechanistic account.
2. Generate a candidate explanation. It should be the SIMPLEST mechanism that
   would account for the pattern, not the most elaborate one.
3. The explanation must yield at least one prediction that DIFFERS from what
   the currently accepted explanation (if any) would predict — an abductive
   hypothesis that predicts exactly what everyone already expects is not
   worth reporting.
4. State the differentiating prediction as the falsifiable claim.

Return up to 3 ideas. Reject explanations that don't yield a distinguishing
prediction rather than including them anyway."""
    return _call(llm, prompt, "abduction", seed)


REFINE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "statement", "rationale", "claim_class", "falsifier",
                "next_action", "worth_pursuing"],
    "properties": {
        "title": {"type": "string"},
        "statement": {"type": "string"},
        "rationale": {"type": "string"},
        "claim_class": {"type": "string",
                        "enum": ["formal", "computational", "empirical_public",
                                 "empirical_new", "predictive", "conceptual"]},
        "falsifier": {"type": "string"},
        "next_action": {"type": "string"},
        "worth_pursuing": {
            "type": "boolean",
            "description": "False if, on reflection, this is textbook-standard or too vague to be useful.",
        },
    },
}

REFINE_SYSTEM = (
    "You sharpen a graph-generated candidate into a precise, falsifiable claim. "
    "You do not invent new content — you make the existing structural signal "
    "maximally specific and checkable. If the signal is actually vacuous or "
    "textbook-standard once you look closely, say so honestly via worth_pursuing."
)


def refine(store, cfg, llm, idea: Idea) -> Idea | None:
    """Sharpen a deterministic idea (templated statement) into a fluent,
    specific, falsifiable claim. Called by the engine as an optional
    post-processing pass over the deterministic operators' output — never
    required for those operators to produce usable ideas on their own.
    """
    if not llm.enabled:
        return None
    prompt = (
        f"Graph-generated candidate:\nTitle: {idea.title}\n"
        f"Statement: {idea.statement}\nRationale: {idea.rationale}\n\n"
        "Sharpen this into the most specific, falsifiable version of the same "
        "underlying claim. Do not broaden it or add unrelated content."
    )
    try:
        parsed, resp = llm.json(prompt, REFINE_SCHEMA, system=REFINE_SYSTEM,
                                effort="medium")
    except LLMUnavailable as exc:
        log.info("refine skipped: %s", exc)
        return None
    if not parsed:
        return None
    if not parsed.get("worth_pursuing", True):
        idea.tags.append("judged_vacuous")
        idea.cost_usd += resp.cost_usd
        idea.tokens += resp.tokens
        return None
    try:
        cls = ClaimClass(parsed.get("claim_class", idea.claim_class.value))
    except ValueError:
        cls = idea.claim_class
    idea.title = parsed.get("title") or idea.title
    idea.statement = parsed.get("statement") or idea.statement
    idea.rationale = parsed.get("rationale") or idea.rationale
    idea.claim_class = cls
    idea.valuation.falsifier = parsed.get("falsifier") or idea.valuation.falsifier
    idea.valuation.next_action = parsed.get("next_action") or idea.valuation.next_action
    idea.cost_usd += resp.cost_usd
    idea.tokens += resp.tokens
    idea.tags.append("refined")
    return idea


def _domain_context(store, seed: Seed, limit: int = 12) -> str:
    from ..graph import domain_terms, neighbors
    lines = []
    if seed.concepts:
        for name in seed.concepts[:3]:
            ids = domain_terms(store, [name], limit=1)
            if not ids:
                continue
            ns = neighbors(store, ids[0], min_n=2, limit=limit)
            if ns:
                lines.append(f"- {name}: co-occurs with " +
                             ", ".join(n.name for n in ns[:limit]))
    if seed.docs:
        for did in seed.docs[:3]:
            d = store.get_doc(did)
            if d:
                lines.append(f"- from {d.source} [{d.year}]: {d.title}")
    return "\n".join(lines) or "(no specific grounding available; reason generally "\
        "about the stated domain, but flag ideas as lower-confidence)"
