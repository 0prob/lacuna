# Lacuna design notes

## Principles

1. **Nothing is trusted because a model said it.** Every idea carries
   provenance and the verdicts of checkers that could have said "refuted".
   LLM judgments are stored as `needs_llm` checks and discounted relative to
   deterministic ones (`Idea.verification_strength`).
2. **Novelty is graded evidence, not a boolean.** A score, an interval whose
   width shrinks with search coverage, and every probe that produced it.
3. **Value without an LLM.** The deterministic operators run on the concept
   graph alone. Model backends amplify; they are never load-bearing.
4. **Methods must earn their compute.** Operators are bandit arms rewarded by
   outcomes, and the core mechanism is validated against held-out history.

Prior systems that produced verified new results (FunSearch, AlphaEvolve,
robot-scientist lineages, the wet-lab-validated subset of AI co-scientist
work) share one property: candidates were scored by something that cannot be
argued with — code, a measurement, the later literature. Lacuna's backtest
is that property applied to literature-based discovery.

## Pipeline and cheap-abort ordering

`engine.Engine.step` runs one bandit pull:

1. **Generate** from the chosen operator.
2. **Dedup** by simhash against every stored idea (no network).
3. **Novelty screen** (network, cheap). Known ideas stop here.
4. **Refine** (LLM, optional) only for ideas that survived screening.
5. **Verify**, routed by `ClaimClass`.
6. **Value**: deterministic importance/tractability/neglectedness, then a
   Swiss-paired Elo tournament among survivors.
7. **Archive and reward**: MAP-Elites cell insert; the arm is rewarded with
   the best outcome of the pull.

## Time slicing

`cooc_year` stores co-occurrence per publication year, so any graph query can
be asked "as of year Y". Two bugs in v0.1 came from not doing this:

- bridge candidates were filtered against the *full* graph, which silently
  removed exactly the pairs that later became connected — the backtest could
  only ever score zero;
- leg strengths used all-time counts, leaking future data into the past.

`tests/test_core.py` guards both.

## Failure handling

- **Sources** have a circuit breaker: after a 429, 403, 5xx or network error,
  a source is skipped for ten minutes instead of retried per idea.
- **LLM backends** trip after two consecutive failures and stay off for the
  process; LLM-assisted operators then drop out of the scheduler's pool.
- **Operators** that raise return an empty generation; the arm gets zero
  reward rather than the run crashing.
- **State** is SQLite in WAL mode; evidence rows are append-only and flagged
  in place, so a killed run resumes without duplicating or losing anything.

## Known limitations

- Term extraction is lexical n-grams. Synonyms across fields ("fish oil" /
  "eicosapentaenoic acid") are separate terms, so cross-field bridges are
  under-detected. An embedding or ontology layer (MeSH, OpenAlex concepts)
  is the obvious next step.
- Novelty search is only as broad as the configured sources, and containment
  is lexical; paraphrased prior art can be missed. Without an LLM there is no
  jargon-translation query pass.
- The corpus verifier is a weak lexical signal and is labelled as such. Real
  empirical verification needs datasets, which are not yet wired in.
- Backtest numbers come from one modest corpus per run. They measure the
  bridging mechanism, not the quality of any single surfaced idea.
