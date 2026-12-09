# Lacuna

*lacuna (n.): a gap, a missing portion — an unfilled space in a body of knowledge.*

Lacuna is a continually-iterating discovery engine. It harvests literature,
builds a concept graph, proposes connections that nobody has written down yet,
checks whether they really are undocumented, tries hard to refute them, ranks
what survives, and learns which of its own methods actually pay off.

It runs **with no language model at all**. The core generator is Swanson-style
literature-based discovery (the method behind the fish-oil/Raynaud's and
magnesium/migraine findings) over a co-occurrence graph. LLM backends, when
configured, add richer generators and an adversarial review panel; when absent
or failing, those stages switch themselves off and nothing breaks.

## Does it work?

Measured, not asserted. `lacuna backtest` freezes the graph at a past year,
proposes bridges from that frozen graph only, and checks how many came true in
the literature afterwards, against a random baseline drawn under identical
eligibility rules.

On a 795-paper corpus (vascular/migraine/omega-3 literature, OpenAlex):

| cutoff | precision@50 | baseline | lift |
|---|---|---|---|
| 1989 | 0.22 | 0.125 | 1.8× |
| 2001 | 0.14 | 0.090 | 1.6× |
| 2013 | 0.22 | 0.035 | 6.3× |

Hits include e.g. *nimodipine ↔ subarachnoid hemorrhage* predicted from
pre-1989 data. This is one small corpus; run the backtest on your own before
trusting the mechanism in your domain.

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[llm]'
cp lacuna.yaml.example lacuna.yaml      # set identity.mailto (API polite pools)
.venv/bin/lacuna doctor                 # backends, sources, store health
.venv/bin/lacuna harvest "your topic" "an adjacent topic" --limit 100
.venv/bin/lacuna backtest               # how well does bridging work here?
.venv/bin/lacuna run --iterations 20    # generate -> screen -> verify -> rank
.venv/bin/lacuna digest                 # the short list worth reading
.venv/bin/lacuna why <idea-id>          # full dossier for one idea
```

To enable LLM-assisted stages set `ANTHROPIC_API_KEY` (or point the
`openai_compat` backend at any OpenAI-shaped endpoint). Spend is capped at
$5/day by default; change `budget.usd_per_day` in `~/.config/lacuna/config.yaml`
(project files cannot raise or remove the cap).

## Commands

| Command | What it does |
|---|---|
| `lacuna doctor` | probe LLM backends and literature sources, report store health |
| `lacuna harvest QUERY...` | pull literature into the local ledger and index it |
| `lacuna run --iterations N \| --seconds T` | run the discovery loop |
| `lacuna digest` | ranked top-N with next action and falsifier per idea |
| `lacuna why ID` | dossier: claim, prior art found, every check and verdict |
| `lacuna top` | all ideas by score |
| `lacuna arms` | which operators the scheduler is learning to favour |
| `lacuna backtest` | time-sliced retrospective validation |
| `lacuna status` | one-screen summary |

## How it works

```
harvest ─► concept graph ─► operators ─► dedup ─► novelty screen ─► verify ─► value ─► archive
              (graph.py)   (operators/)          (novelty.py)      (verify/) (valuation.py)
                                  ▲                                                   │
                                  └────── bandit reward per operator (scheduler.py) ◄─┘
```

- **Graph**: n-gram terms per abstract, all-time and per-year co-occurrence.
  Bridges are ranked by normalized PMI so hub words ("clinical", "network")
  can't masquerade as mechanisms.
- **Novelty**: multi-query, multi-source search; similarity is containment of
  the claim's subject terms, so "a paper already discusses A and C together"
  reads as known. Every probe is stored, and the verdict is graded with an
  interval — "not found" is never reported as "novel".
- **Verification**: routed by claim type. Formal claims get sympy
  counterexample search and exact simplification; computational claims run in
  a resource-limited sandbox; everything else gets corpus evidence and, if
  available, a three-lens adversarial LLM panel that is never allowed to
  outrank a real counterexample.
- **Learning**: Thompson sampling over (operator, domain) arms rewards
  operators by what survives screening and verification, and a MAP-Elites
  archive keeps the survivors diverse.

Design rationale and known limitations: [docs/DESIGN.md](docs/DESIGN.md).

## Development

```bash
python -m unittest discover -s tests -v
```

Tests need no network and no LLM; they include a synthetic Swanson corpus with
known ground truth.

## License

MIT
