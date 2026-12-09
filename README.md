# Lacuna

*lacuna (n.): a gap, a missing portion — an unfilled space in a body of knowledge.*

**Lacuna finds undocumented hypotheses in scientific literature.** Given a topic,
it harvests papers, builds a co-occurrence graph, proposes hidden bridges
(Swanson-style: *A–B* and *B–C* exist, *A–C* does not), checks if they are
genuinely unpublished, tries to refute them, and ranks what survives.

It **works with zero LLM/API keys** using deterministic graph and symbolic
methods. Adding an LLM backend unlocks richer hypothesis generators and an
adversarial review panel; if the LLM is absent or down, Lacuna falls back
cleanly.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -e .          # deterministic mode (no LLM required)
# or: .venv/bin/pip install -e '.[llm]'   # include Anthropic SDK support

cp lacuna.yaml.example lacuna.yaml  # optional: set identity.mailto for faster API pools

# Explore a topic end-to-end (auto-harvests papers, runs discovery, prints top ideas)
.venv/bin/lacuna explore "gut microbiome" "migraine"

# Search your harvested papers and generated ideas (omit query to list top ideas)
.venv/bin/lacuna search "migraine"

# Inspect one idea's full evidence dossier (ID prefix is enough) and rate it
.venv/bin/lacuna why <idea-id>
.venv/bin/lacuna why <idea-id> --rate useful
```

To enable LLM stages, set `ANTHROPIC_API_KEY` (or configure `openai_compat` /
`cli` in `~/.config/lacuna/config.yaml`). Daily spend is capped at `$5/day` by
default via `budget.usd_per_day` in user config (project files cannot raise it).

## Commands

Five commands cover the entire workflow (working directory and SQLite database
auto-initialize on first use):

| Command | Purpose |
|---|---|
| `lacuna explore [TOPIC...]` | Auto-harvest papers if needed, run discovery (10 iterations by default; `--forever` or `--seconds T` for longer runs, `--offline` for local-only), and print top ideas. |
| `lacuna search [QUERY...]` | Search harvested documents and generated ideas (`--docs`, `--ideas`, `--json`). Omit `QUERY` to list top ideas or render a `--digest`. |
| `lacuna why ID [--rate R]` | Show an idea's full dossier: claim, prior art probes, verification checks, and falsifier. Pass `--rate` (`useful`, `promising`, `trivial`, `known`, `wrong`) to train the scheduler. |
| `lacuna status [--check]` | Show corpus/idea counts, spend, and learned operator arms. Add `--check` to live-probe LLM backends and literature APIs. |
| `lacuna backtest` | Time-sliced retrospective validation against held-out future years. |

## How it works

```
harvest ─► concept graph ─► operators ─► dedup ─► novelty screen ─► verify ─► rank ─► archive
              (graph.py)   (operators/)          (novelty.py)      (verify/)          (scheduler.py)
                                  ▲                                                        │
                                  └───────────── bandit reward per operator ───────────────┘
```

1. **Concept graph**: Indexes n-grams and canonical concepts per abstract,
   tracking all-time, per-year, and same-sentence co-occurrence with cross-source
   DOI/title deduplication. Bridges are scored by normalized PMI weighted by
   same-sentence support so generic hub words don't dominate.
2. **Fast dedup & novelty**: 9-band simhash LSH filters near-duplicates before
   network calls. Novelty screening queries multiple sources with
   proximity-aware containment, storing every probe and reporting a
   coverage-weighted confidence interval (never claiming "novel" just because a
   search returned empty).
3. **Verification**: Routed by claim type:
   - *Formal*: SymPy exact simplification, discrete integer enumeration, and
     counterexample sampling.
   - *Computational*: Resource-limited, network-isolated Python sandbox.
   - *Empirical / conceptual*: Local corpus evidence plus an optional 3-lens
     adversarial LLM panel (which can never outrank a concrete counterexample).
4. **Learning**: Thompson sampling over `(operator, domain)` arms rewards
   methods whose ideas survive screening and verification, while a MAP-Elites
   archive preserves diversity across domains and claim types.

See [docs/DESIGN.md](docs/DESIGN.md) for architecture rationale and limitations.

## Retrospective validation

`lacuna backtest` freezes the graph at a past cutoff year, predicts bridges
using only pre-cutoff data, and measures how many actually co-occurred in later
years compared to a frequency-matched random baseline.

On a 795-paper vascular/migraine/omega-3 corpus (OpenAlex):

| cutoff | precision@50 | baseline | lift |
|---|---|---|---|
| 1989 | 0.22 | 0.125 | 1.8× |
| 2001 | 0.14 | 0.090 | 1.6× |
| 2013 | 0.22 | 0.035 | 6.3× |

Hits include *nimodipine ↔ subarachnoid hemorrhage* predicted from pre-1989
literature. Always run `lacuna backtest` on your own corpus to measure
performance in your domain.

## Development

```bash
.venv/bin/python -m unittest discover -s tests -v
```

All 39 tests run offline with no LLM required.

## License

MIT
