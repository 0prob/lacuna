"""LLM-panel verification: multiple independent lenses, forced to argue the
refutation first.

Absolute 1-10 "how good is this idea" scores from a single model call are
close to worthless — they compress, they're inconsistent across calls, and
they carry no information about *why*. What measurably helps, per the
research this design leans on (Google's AI co-scientist Elo-vs-ground-truth
validation; the general finding that adversarial framing catches more real
flaws than agreement-seeking framing): decompose into a small panel of
distinct lenses, force each lens to attempt refutation before conceding
support, and require a concrete falsifier or counterexample attempt rather
than a vibe.

This module is always a *supplement*. `verify/__init__.check` only calls it
when no deterministic check has already refuted the claim, and its Checks
always carry `needs_llm=True` so `Idea.verification_strength` discounts them
relative to a real counterexample search or code execution.
"""

from __future__ import annotations

from ..store import Store
from ..types import Check, Idea, Verdict
from ..util import get_logger

log = get_logger("lacuna.verify.llm")

VERDICT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "confidence", "reasoning", "counterexample_attempted"],
    "properties": {
        "verdict": {"type": "string",
                   "enum": ["supported", "refuted", "inconclusive"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "reasoning": {"type": "string"},
        "counterexample_attempted": {
            "type": "string",
            "description": "The specific counterexample or failure mode you tried "
                           "to construct, even if you didn't find one. Never empty.",
        },
    },
}

LENSES = [
    ("correctness",
     "You are a hostile domain expert. Your ONLY job right now is to try to break "
     "this claim. Construct the strongest counterexample or failure mode you can "
     "before considering whether it might be true. Default to 'refuted' unless you "
     "genuinely cannot construct a plausible failure mode after trying."),
    ("prior_art",
     "You are a literature-search skeptic. Assume this claim is probably already "
     "known and the generator just failed to find the reference. Try hard to recall "
     "any textbook result, well-known technique, or established finding this "
     "resembles. If you can name one, verdict is 'refuted' (not novel/not new "
     "information) regardless of whether the claim is technically true."),
    ("practicality",
     "You are a pragmatic reviewer. Even if the claim is technically defensible, "
     "check whether it is vacuous, unfalsifiable as stated, or so narrow/contrived "
     "that no result either way would be informative. Verdict 'refuted' for "
     "vacuous or unfalsifiable claims; 'inconclusive' if you genuinely cannot tell "
     "without new data; 'supported' only for claims that are both meaningful and "
     "you could not break."),
]


def check(store: Store, llm, idea: Idea, cfg) -> list[Check]:
    n = max(1, cfg.verify.judge_panel)
    lenses = LENSES[:n]
    checks: list[Check] = []
    for name, system in lenses:
        prompt = (
            f"CLAIM: {idea.statement}\n\nRATIONALE GIVEN: {idea.rationale}\n\n"
            f"STATED FALSIFIER: {idea.valuation.falsifier or '(none given)'}\n\n"
            "Evaluate this claim through your assigned lens. You must attempt a "
            "concrete counterexample or refutation before returning a verdict — "
            "state what you tried in counterexample_attempted even if it failed."
        )
        try:
            parsed, resp = llm.json(prompt, VERDICT_SCHEMA, system=system,
                                    effort="medium")
        except Exception as exc:
            log.info("llm judge lens %s failed: %s", name, exc)
            continue
        if not parsed:
            continue
        try:
            verdict = Verdict(parsed.get("verdict", "inconclusive"))
        except ValueError:
            verdict = Verdict.INCONCLUSIVE
        checks.append(Check(
            verifier=f"llm_judge.{name}", verdict=verdict,
            confidence=float(parsed.get("confidence", 0.5)),
            detail=parsed.get("reasoning", ""),
            counterexample=parsed.get("counterexample_attempted", ""),
            needs_llm=True,
            seconds=resp.seconds,
        ))
        idea.cost_usd += resp.cost_usd
        idea.tokens += resp.tokens
    return checks
