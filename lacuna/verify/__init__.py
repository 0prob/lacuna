"""Verification: route a claim to the cheapest check that can actually refute
it, run it, and record a Check with a real verdict.

Routing follows claim_class (see `types.ClaimClass`), cheapest-first:

  formal            -> sympy symbolic check, then random/adversarial
                       counterexample search, then small-case exhaustive
                       enumeration
  computational      -> sandboxed execution with an automatic scoring
                       contract (the FunSearch/AlphaEvolve pattern: run it,
                       get a number, compare to a baseline)
  empirical_public   -> check against documents already in the corpus
                       (does the claim already appear, or does the corpus
                       contain a direct contradiction)
  empirical_new       -> no automatic check exists; the best the harness can
                       do is confirm the claim IS a real, gradeable protocol
                       and flag it UNVERIFIABLE, honestly
  predictive         -> registered as a dated forecast; unverifiable now by
                       construction, resolves later (see `verify/predictive.py`)
  conceptual          -> coherence-only pass; UNVERIFIABLE stands unless an
                       LLM panel is available, in which case it becomes one
                       weak, clearly-labelled data point

Every path prefers REFUTATION over confirmation: a counterexample is cheap to
find and, if found, ends the check immediately. `Verdict.REFUTED` is not
treated as a bad outcome for the *engine* even though it is bad news for the
*idea* — a checker that successfully kills a false claim did its job.
"""

from __future__ import annotations

from ..types import Check, ClaimClass, Idea, Verdict
from ..util import get_logger

log = get_logger("lacuna.verify")


def verify(store, cfg, llm, idea: Idea) -> list[Check]:
    """Run every applicable verifier for this idea's claim class and return
    the resulting Check objects (not yet persisted — the caller decides when
    to save, so a dry run costs nothing)."""
    from . import code as code_v
    from . import corpus_check
    from . import llm_judge
    from . import symbolic

    checks: list[Check] = []
    cls = idea.claim_class

    if cls in (ClaimClass.FORMAL,):
        checks.extend(symbolic.check(idea, cfg))

    if cls in (ClaimClass.COMPUTATIONAL,):
        checks.extend(code_v.check(idea, cfg))

    if cls in (ClaimClass.EMPIRICAL_PUBLIC, ClaimClass.EMPIRICAL_NEW):
        checks.extend(corpus_check.check(store, idea, cfg))

    if not checks:
        checks.append(Check(
            verifier="router", verdict=Verdict.UNVERIFIABLE,
            detail=f"no deterministic checker applies to claim class "
                   f"{cls.value!r} in this environment",
        ))

    # An LLM panel is a *supplement*, applied to everything, never the sole
    # verdict-bearer when a deterministic check ran: correlated blind spots
    # in a single model must never outrank an actual counterexample.
    deterministic_refuted = any(c.verdict is Verdict.REFUTED and not c.needs_llm
                                for c in checks)
    if llm.enabled and not deterministic_refuted:
        checks.extend(llm_judge.check(store, llm, idea, cfg))

    return checks
