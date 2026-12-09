"""Render the output artifact a human actually reads.

Two shapes, both deliberately short:

  * `digest` — a ranked top-N for a day/week/run: title, one-line claim,
    scores, and the single next action. Meant to be readable in under three
    minutes total.
  * `dossier` — one idea in full: statement, rationale, every check that ran
    and its verdict, the nearest prior art found, and the falsifier. Meant to
    let the reader act or dismiss in under three minutes on its own.

No idea list longer than `cfg.digest.top_n` is ever the default view — the
whole point of the scoring pipeline upstream is that the reader should not
have to do the ranking themselves.
"""

from __future__ import annotations

from datetime import datetime

from .store import Store
from .types import Idea
from .util import today, truncate


def _verdict_badge(idea: Idea) -> str:
    v = idea.best_verdict.value
    return {
        "supported": "✓ supported", "refuted": "✗ refuted",
        "inconclusive": "~ inconclusive", "unverifiable": "? unverifiable",
        "error": "! checker error",
    }.get(v, v)


def render_digest(store: Store, cfg, *, limit: int | None = None) -> str:
    n = limit or cfg.digest.top_n
    ideas = store.ideas(status=["survivor", "promoted"], min_score=cfg.digest.min_score,
                        order="score DESC", limit=n, with_evidence=True)
    lines = [f"# Lacuna digest — {today()}", ""]
    if not ideas:
        lines.append("No ideas cleared the digest threshold "
                     f"(min_score={cfg.digest.min_score}) this run.")
        lines.append("")
        lines.append(_footer(store))
        return "\n".join(lines)

    for rank, idea in enumerate(ideas, 1):
        lines.append(f"## {rank}. {idea.title}")
        lines.append("")
        lines.append(idea.statement)
        lines.append("")
        lines.append(
            f"score={idea.score:.2f}  novelty={idea.novelty.score:.2f} "
            f"({idea.novelty.verdict})  verification={_verdict_badge(idea)}  "
            f"operator={idea.operator}"
        )
        if idea.valuation.next_action:
            lines.append(f"**Next action:** {idea.valuation.next_action}")
        if idea.valuation.falsifier:
            lines.append(f"**Would be wrong if:** {idea.valuation.falsifier}")
        if idea.novelty.nearest:
            top = idea.novelty.nearest[0]
            lines.append(f"**Nearest prior art:** [{top.get('year','?')}] "
                         f"{top.get('title','')} (sim={top.get('sim',0):.2f})")
        lines.append("")
    lines.append(_footer(store))
    return "\n".join(lines)


def render_dossier(store: Store, idea_id: str) -> str:
    idea = store.get_idea(idea_id, with_evidence=True)
    if idea is None:
        return f"No such idea: {idea_id}"
    L = [f"# {idea.title}", "",
         f"id: {idea.id}  |  operator: {idea.operator}  |  domain: {idea.domain}  |  "
         f"iteration: {idea.iteration}  |  created: {idea.created_at}",
         "", "## Claim", "", idea.statement, "", "## Rationale", "", idea.rationale, ""]

    L.append("## Novelty")
    L.append("")
    L.append(f"score={idea.novelty.score:.2f}  interval=[{idea.novelty.lo:.2f}, "
             f"{idea.novelty.hi:.2f}]  verdict={idea.novelty.verdict}")
    L.append(idea.novelty.note)
    if idea.novelty.probes:
        L.append("")
        L.append(f"Searched {len(idea.novelty.probes)} queries across "
                 f"{len(idea.novelty.sources_searched)} sources: "
                 f"{', '.join(idea.novelty.sources_searched)}")
    if idea.novelty.nearest:
        L.append("")
        L.append("Nearest prior art found:")
        for h in idea.novelty.nearest[:5]:
            L.append(f"  - [{h.get('source','')}:{h.get('year','?')}] "
                     f"{h.get('title','')}  (sim={h.get('sim',0):.2f})  {h.get('url','')}")
    L.append("")

    L.append("## Verification")
    L.append("")
    if not idea.checks:
        L.append("(no checks ran)")
    for c in idea.checks:
        needs = " [llm-panel]" if c.needs_llm else ""
        L.append(f"- **{c.verifier}**{needs}: {c.verdict.value} "
                 f"(confidence {c.confidence:.2f})")
        L.append(f"  {truncate(c.detail, 400)}")
        if c.counterexample:
            L.append(f"  counterexample/attempt: {truncate(c.counterexample, 300)}")
    L.append("")
    L.append(f"Overall verification strength: {idea.verification_strength:.2f}  "
             f"|  best verdict: {idea.best_verdict.value}")
    L.append("")

    L.append("## Valuation")
    L.append("")
    L.append(f"value={idea.valuation.value:.2f}  actionability={idea.valuation.actionability:.2f}  "
             f"tractability={idea.valuation.tractability:.2f}  "
             f"neglectedness={idea.valuation.neglectedness:.2f}  elo={idea.valuation.elo:.0f}")
    L.append(idea.valuation.rationale)
    if idea.valuation.next_action:
        L.append(f"\n**Next action:** {idea.valuation.next_action}")
    if idea.valuation.falsifier:
        L.append(f"\n**Would be wrong if:** {idea.valuation.falsifier}")
    L.append("")
    L.append(f"cost so far: ${idea.cost_usd:.4f}  |  tokens: {idea.tokens}  |  "
             f"final score: {idea.score:.3f}")
    return "\n".join(L)


def _footer(store: Store) -> str:
    s = store.summary()
    return (f"---\n{s['ideas']} ideas tracked | {s['docs']} documents harvested | "
           f"{s['checks']} checks run | spend today: ${s['spend_today']['usd']:.4f}")
