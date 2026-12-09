# Lacuna

*Find undocumented hypotheses in scientific literature — with or without an LLM.*

Lacuna harvests papers, maps concept co-occurrences, proposes hidden bridges
(*A–B* and *B–C* are published, *A–C* is not), checks whether they are truly
unpublished, tries to refute them, and ranks what survives.

- **No LLM required**: Core graph bridging, novelty screening, SymPy proofs,
  and sandboxed code checks run deterministically offline/without API keys.
- **LLM optional**: Add Anthropic or any OpenAI-compatible endpoint for richer
  generators and a 3-lens adversarial review panel (auto-disables on failure).

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -e .   # or '.[llm]' for Anthropic SDK
.venv/bin/lacuna explore "gut microbiome" "migraine"  # harvest -> discover -> rank
.venv/bin/lacuna why <idea-id>                        # full dossier (ID prefix ok)
```

> Set `identity.mailto` in `lacuna.yaml` (from `lacuna.yaml.example`) for higher
> OpenAlex/Crossref rate limits. LLM spend is capped at `$5/day` by default in
> `~/.config/lacuna/config.yaml`.

## Commands

| Command | What it does |
|---|---|
| `lacuna explore [TOPIC...]` | Auto-harvest papers, run discovery, and print top ideas (`--offline`, `--forever`) |
| `lacuna search [QUERY...]` | Search docs & ideas, or list top ideas / `--digest` if omitted (`--json`) |
| `lacuna why ID [--rate R]` | Show evidence dossier (prefix ok), or `--rate` (`useful\|promising\|trivial\|known\|wrong`) |
| `lacuna status [--check]` | Store stats, spend, and bandit arms (`--check` probes APIs/LLMs, `--json`) |
| `lacuna backtest` | Time-sliced validation against held-out future years (`--json`) |

## How it works

```
harvest ─► concept graph ─► operators ─► dedup ─► novelty ─► verify ─► rank ─► archive
                                ▲                                                │
                                └────────── Thompson-sampling reward ────────────┘
```

1. **Graph** ([graph.py](lacuna/graph.py)) — Indexes abstract n-grams & concepts
   with per-year and same-sentence counts; deduplicates cross-source papers by DOI/title.
2. **Novelty** ([novelty.py](lacuna/novelty.py)) — 9-band simhash dedup + multi-source
   proximity containment with confidence intervals (empty search ≠ "novel").
3. **Verify** ([verify/](lacuna/verify/)) — SymPy simplification & integer enumeration
   (*formal*), isolated Python sandbox (*computational*), corpus + LLM panel (*empirical*).
4. **Learn** ([scheduler.py](lacuna/scheduler.py)) — Thompson sampling rewards
   operators that survive verification; MAP-Elites keeps results diverse.

See [docs/DESIGN.md](docs/DESIGN.md) for design rationale and limitations.

## Validation

`lacuna backtest` freezes the graph at a past year and measures how many
predicted bridges actually co-occurred later vs. a frequency-matched baseline
(795-paper OpenAlex vascular/migraine/omega-3 corpus):

| cutoff | precision@50 | baseline | lift |
|---|---|---|---|
| 1989 | 0.22 | 0.125 | **1.8×** |
| 2001 | 0.14 | 0.090 | **1.6×** |
| 2013 | 0.22 | 0.035 | **6.3×** |

## Development

```bash
.venv/bin/python -m unittest discover -s tests -v   # 39 offline tests, no LLM needed
```

MIT License
