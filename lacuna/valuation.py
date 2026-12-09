"""Scoring value and actionability, and ranking survivors by pairwise
comparison rather than absolute scores.

Absolute 1-10 scores from an LLM are close to worthless in isolation — they
compress into a narrow band and don't reproduce across calls. What generalizes
better is pairwise comparison + Elo: ask "which of these two is more
worth a person's next hour", accumulate an Elo rating from those comparisons,
and let the rating do the ranking. This module supplies both paths:

  * `heuristic_value` — a deterministic, always-available first pass (no LLM
    needed) using an Importance/Tractability/Neglectedness-style formula,
    used to seed Elo and to rank when no LLM is present at all.
  * `compare` — an LLM pairwise judge, used sparingly (see
    `cfg.valuation.comparisons_per_iteration`) to refine the ranking of the
    ideas that matter, via a Swiss-style pairing that concentrates
    comparisons where they're informative (similar current rating) instead
    of wasting them on already-decided blowouts.
"""

from __future__ import annotations

import math
import random

from .llm import LLMUnavailable
from .store import Store
from .types import Idea, Verdict
from .util import clamp, get_logger

log = get_logger("lacuna.valuation")

# Rough actionability rubric. A person with a laptop and no lab/funding/team
# is the reference actor; everything is scored against what THAT actor can do
# this week, this quarter, or never.
ACTIONABILITY_LEVELS = {
    "runnable_now": 1.0,                    # a script, a proof, a literature synthesis
    "small_experiment": 0.7,                # a pilot a single person could run
    "needs_collaboration": 0.4,             # needs data/equipment/a co-author
    "needs_lab_or_funding": 0.15,           # multi-month program, real resources
    "not_actionable_by_individual": 0.02,   # a 10-year field-scale program
}


def _horizon_days(idea: Idea) -> int:
    cc = idea.claim_class.value
    return {
        "formal": 1, "computational": 3, "empirical_public": 5,
        "predictive": 30, "conceptual": 7, "empirical_new": 90,
    }.get(cc, 30)


def heuristic_value(idea: Idea) -> None:
    """Deterministic ITN-style scoring: importance x tractability, discounted
    by how crowded the space already looks (proxied by novelty — a highly
    novel claim in an under-explored corner is closer to "neglected" by
    construction here) and multiplied by verification strength so an idea
    that already failed a check cannot rank highly regardless of its
    hypothetical importance.
    """
    v = idea.valuation
    verified = idea.verification_strength
    refuted = idea.best_verdict is Verdict.REFUTED

    # Importance proxy: claim classes that are checkable at all, and whose
    # rationale text is substantive, score higher — a claim nobody could ever
    # act on is not important in the sense this engine cares about.
    class_weight = {
        "formal": 0.6, "computational": 0.75, "empirical_public": 0.85,
        "empirical_new": 0.7, "predictive": 0.55, "conceptual": 0.35,
    }.get(idea.claim_class.value, 0.3)
    substance = clamp(len(idea.rationale) / 400.0)
    importance = clamp(0.5 * class_weight + 0.5 * substance)

    tractability = clamp(0.4 + 0.6 * verified) if not refuted else 0.05

    neglectedness = clamp(idea.novelty.score)

    v.value = 0.0 if refuted else clamp(
        0.4 * importance + 0.3 * tractability + 0.3 * neglectedness
    )
    v.tractability = tractability
    v.neglectedness = neglectedness
    v.horizon_days = _horizon_days(idea)

    # Actionability: falls out of claim class + horizon, not a separate LLM
    # call — this is exactly the kind of judgment a lookup table handles as
    # well as a model call, at zero cost.
    if idea.claim_class.value in ("formal", "computational") and v.horizon_days <= 7:
        level = "runnable_now"
    elif v.horizon_days <= 14:
        level = "small_experiment"
    elif v.horizon_days <= 90:
        level = "needs_collaboration"
    elif v.horizon_days <= 365:
        level = "needs_lab_or_funding"
    else:
        level = "not_actionable_by_individual"
    v.actionability = ACTIONABILITY_LEVELS[level]
    v.rationale = (
        f"importance={importance:.2f} tractability={tractability:.2f} "
        f"neglectedness={neglectedness:.2f} actionability_tier={level}"
    )
    if not v.next_action:
        v.next_action = "Read the top corpus match and the stated falsifier; "\
            "decide whether to pursue or discard within an hour."


COMPARE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["winner", "reasoning"],
    "properties": {
        "winner": {"type": "string", "enum": ["a", "b", "tie"]},
        "reasoning": {"type": "string"},
    },
}
COMPARE_SYSTEM = (
    "You compare two research ideas and decide which is more worth a "
    "technically capable person's next hour of attention. Weigh: is it "
    "actually novel, is it checkable at all, and if checked would the result "
    "matter to someone. A narrow but immediately actionable claim beats a "
    "grand but vague one. A claim already refuted or with weak verification "
    "loses even if it sounds more exciting."
)


def _elo_update(ra: float, rb: float, score_a: float, k: float) -> tuple[float, float]:
    ea = 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))
    eb = 1.0 - ea
    return ra + k * (score_a - ea), rb + k * ((1 - score_a) - eb)


def compare(llm, a: Idea, b: Idea) -> str:
    """One pairwise LLM comparison. Returns 'a' | 'b' | 'tie'. Never raises;
    falls back to the heuristic value when no backend is available."""
    if not llm.enabled:
        return "a" if a.valuation.value >= b.valuation.value else "b"
    prompt = (
        f"IDEA A: {a.title}\n{a.statement}\nVerification: {a.best_verdict.value} "
        f"(strength {a.verification_strength:.2f}). Novelty: {a.novelty.score:.2f}.\n\n"
        f"IDEA B: {b.title}\n{b.statement}\nVerification: {b.best_verdict.value} "
        f"(strength {b.verification_strength:.2f}). Novelty: {b.novelty.score:.2f}."
    )
    try:
        parsed, resp = llm.json(prompt, COMPARE_SCHEMA, system=COMPARE_SYSTEM,
                                effort="low")
    except LLMUnavailable:
        return "a" if a.valuation.value >= b.valuation.value else "b"
    a.cost_usd += resp.cost_usd / 2
    b.cost_usd += resp.cost_usd / 2
    return (parsed or {}).get("winner", "tie")


def run_tournament(store: Store, llm, cfg, candidates: list[Idea]) -> None:
    """Swiss-style pairwise ranking: pair ideas with similar current Elo
    (informative comparisons) rather than random pairs (mostly-decided
    blowouts), for `cfg.valuation.comparisons_per_iteration` rounds.

    Mutates `candidates` in place (their `.valuation.elo`) — callers that
    need the updated rating for later scoring must pass live objects, not
    ids, or the update is invisible to them (this bit us once: reloading by
    id here silently orphaned the caller's copy).
    """
    if len(candidates) < 2:
        return
    ranked = sorted(candidates, key=lambda i: i.valuation.elo)
    k = cfg.valuation.elo_k
    n_rounds = min(cfg.valuation.comparisons_per_iteration, len(ranked) // 2)
    for _ in range(max(0, n_rounds)):
        ranked.sort(key=lambda i: i.valuation.elo)
        # Pair adjacent-in-rating ideas with a little jitter so the same
        # pairs don't repeat every round.
        i = random.randint(0, max(0, len(ranked) - 2))
        a, b = ranked[i], ranked[i + 1]
        winner = compare(llm, a, b)
        if winner == "a":
            sa = 1.0
        elif winner == "b":
            sa = 0.0
        else:
            sa = 0.5
        a.valuation.elo, b.valuation.elo = _elo_update(a.valuation.elo, b.valuation.elo, sa, k)
        store.set_elo(a.id, a.valuation.elo)
        store.set_elo(b.id, b.valuation.elo)
        store.record_comparison(a.id, b.id, winner, judge="llm" if llm.enabled else "heuristic")
