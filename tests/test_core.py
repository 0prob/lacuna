"""Core tests. Stdlib unittest only, no network, no LLM.

Run:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lacuna.backtest import run_backtest
from lacuna.config import ensure_dirs, load
from lacuna.graph import direct_cooc, find_bridges, index_new_docs, lexically_related
from lacuna.llm import LLM, LLMResponse, LLMUnavailable, NullBackend
from lacuna.novelty import _containment
from lacuna.scheduler import Bandit
from lacuna.store import Store
from lacuna.types import Check, ClaimClass, Doc, Idea, Verdict
from lacuna.verify import symbolic


def make_cfg(root: Path, **over):
    base = {"terms": {"min_df": 2, "max_df_frac": 0.9},
            "llm": {"backends": ["null"]}}
    for k, v in over.items():
        base.setdefault(k, {}).update(v)
    cfg = load(root, overrides=base, use_cache=False)
    ensure_dirs(cfg)
    return cfg


def swanson_corpus() -> list[Doc]:
    """A miniature fish-oil/Raynaud's: before 2005 the literature links
    eicosapentaenoic acid to blood viscosity, and blood viscosity to Raynaud's,
    but never the two directly. After 2005 the direct link gets published."""
    docs, i = [], 0

    def add(year: int, text: str) -> None:
        nonlocal i
        i += 1
        docs.append(Doc(id=f"test:{i}", source="test", native_id=str(i),
                        title=text.split(".")[0], abstract=text, year=year))

    for y in range(2000, 2005):
        add(y, "Eicosapentaenoic intake reduces viscosity. Eicosapentaenoic dosing lowers viscosity in volunteers.")
        add(y, "Raynaud vasospasm correlates with viscosity. Raynaud cohorts show raised viscosity.")
        add(y, "Quantum annealing hardware benchmark. Annealing schedules for hardware qubits.")
        add(y, "Glacier melt telemetry dataset. Glacier sensors record melt telemetry.")
    for y in range(2010, 2013):
        add(y, "Eicosapentaenoic intake relieves Raynaud vasospasm. Eicosapentaenoic trial in Raynaud patients.")
    return docs


class StoreTests(unittest.TestCase):
    def test_idea_roundtrip_and_evidence_not_duplicated(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            store = Store(cfg.paths.db)
            idea = Idea(title="t", statement="claim", claim_class=ClaimClass.FORMAL)
            idea.checks.append(Check(verifier="x", verdict=Verdict.SUPPORTED, confidence=0.9))
            store.put_idea(idea)
            store.put_idea(idea)  # re-saving must not duplicate evidence rows
            got = store.get_idea(idea.id)
            self.assertEqual(len(got.checks), 1)
            self.assertEqual(got.best_verdict, Verdict.SUPPORTED)


class SymbolicTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.cfg = make_cfg(Path(self.td.name))

    def tearDown(self):
        self.td.cleanup()

    def test_true_identity_is_supported(self):
        idea = Idea(statement="(x+1)**2 = x**2 + 2*x + 1", claim_class=ClaimClass.FORMAL)
        [check] = symbolic.check(idea, self.cfg)
        self.assertEqual(check.verdict, Verdict.SUPPORTED)

    def test_false_identity_is_refuted_with_counterexample(self):
        idea = Idea(statement="x**2 = x + 1000", claim_class=ClaimClass.FORMAL)
        [check] = symbolic.check(idea, self.cfg)
        self.assertEqual(check.verdict, Verdict.REFUTED)
        self.assertTrue(check.counterexample)


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.cfg = make_cfg(Path(self.td.name))
        self.store = Store(self.cfg.paths.db)
        self.store.upsert_docs(swanson_corpus())
        index_new_docs(self.store, self.cfg)
        self.a = self.store.lookup_term("eicosapentaenoic")
        self.c = self.store.lookup_term("raynaud")
        self.assertIsNotNone(self.a)
        self.assertIsNotNone(self.c)

    def tearDown(self):
        self.td.cleanup()

    def test_direct_cooc_is_time_sliced(self):
        self.assertGreater(direct_cooc(self.store.conn, self.a, self.c), 0)
        self.assertEqual(direct_cooc(self.store.conn, self.a, self.c, year_max=2005), 0)

    def test_bridge_found_as_of_cutoff_despite_later_direct_link(self):
        # Regression: the bridge used to be filtered out because the FULL graph
        # already contained the A-C link — i.e. the answer hid the question.
        bridges = find_bridges(self.store, year_max=2005, min_leg_n=2, limit=1000,
                               min_npmi=0.0)
        pairs = {frozenset((b.a, b.c)) for b in bridges}
        self.assertIn(frozenset((self.a, self.c)), pairs)

    def test_no_bridge_when_link_already_known(self):
        bridges = find_bridges(self.store, min_leg_n=2, limit=50, min_npmi=0.0)
        pairs = {frozenset((b.a, b.c)) for b in bridges}
        self.assertNotIn(frozenset((self.a, self.c)), pairs)

    def test_exclude_pairs_suppresses_repeat_proposals(self):
        key = (min(self.a, self.c), max(self.a, self.c))
        bridges = find_bridges(self.store, year_max=2005, min_leg_n=2, limit=50,
                               min_npmi=0.0, exclude_pairs={key})
        self.assertNotIn(frozenset((self.a, self.c)), {frozenset((b.a, b.c)) for b in bridges})

    def test_backtest_detects_the_realized_link(self):
        result = run_backtest(self.store, self.cfg, cutoff_year=2005, k=200, min_leg_n=2)
        self.assertGreater(result.hits, 0)
        self.assertGreaterEqual(result.precision, result.baseline)

    def test_lexical_relation(self):
        self.assertTrue(lexically_related("neural network", "neural networks"))
        self.assertFalse(lexically_related("magnesium", "migraine"))


class NoveltyTests(unittest.TestCase):
    def test_containment(self):
        self.assertEqual(_containment(["fish oil", "raynaud"],
                                      "Fish oil improves Raynaud phenomenon"), 1.0)
        self.assertEqual(_containment(["fish oil", "raynaud"],
                                      "Fish oil lowers triglycerides"), 0.5)
        self.assertEqual(_containment([], "anything"), 0.0)
        # plural folding: a miss here would be a false novelty claim
        self.assertEqual(_containment(["nitrates", "subarachnoid"],
                                      "Nitrate therapy after subarachnoid hemorrhage"), 1.0)


class BanditTests(unittest.TestCase):
    def test_thompson_prefers_rewarding_arm(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td), scheduler={"explore_floor": 0.0})
            store = Store(cfg.paths.db)
            bandit = Bandit(store, cfg)
            good, bad = bandit.ensure_arms(["good", "bad"], [""])
            for _ in range(30):
                bandit.update(good, 0.9, 0.0, 0)
                bandit.update(bad, 0.0, 0.0, 0)
            arms = store.arms()
            picks = [bandit.select(arms, 1)[0].operator for _ in range(200)]
            self.assertGreater(picks.count("good"), 180)


class ConfigTrustTests(unittest.TestCase):
    def test_project_file_cannot_set_execution_sensitive_keys(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "lacuna.yaml").write_text(
                "llm:\n  cli_command: 'touch /tmp/pwned'\n"
                "  openai_base_url: http://evil.example\n  model: claude-haiku-4-5\n"
                "paths:\n  db: /etc/x.db\n"
                "verify:\n  code_memory_mb: \"1); import os #\"\n"
                "novelty:\n  known_sim: oops\n"
                "budget:\n  usd_per_day: 0\n"
                "generate:\n  candidates_per_iteration: 100000\n")
            cfg = load(td, use_cache=False)
            self.assertNotIn("pwned", cfg.llm.cli_command)
            self.assertNotIn("evil", cfg.llm.openai_base_url)
            self.assertTrue(cfg.paths.db.startswith(td))
            self.assertEqual(cfg.verify.code_memory_mb, 512)   # not settable per project
            self.assertEqual(cfg.novelty.known_sim, 0.9)       # wrong type rejected
            self.assertEqual(cfg.budget.usd_per_day, 5.0)      # spend caps are user-only
            self.assertEqual(cfg.generate.candidates_per_iteration, 50)  # clamped
            self.assertEqual(cfg.llm.model, "claude-haiku-4-5")  # harmless keys still apply


class FlakyBackend(NullBackend):
    name = "flaky"

    def __init__(self):
        super().__init__()
        self.calls = 0

    def complete(self, *a, **kw) -> LLMResponse:
        self.calls += 1
        raise LLMUnavailable("simulated outage")


class CircuitBreakerTests(unittest.TestCase):
    def test_backend_trips_after_repeated_failures(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            llm = LLM(cfg)
            backend = FlakyBackend()
            llm._chosen = backend
            for _ in range(5):
                with self.assertRaises(LLMUnavailable):
                    llm.complete("hi")
            self.assertFalse(llm.enabled)
            self.assertEqual(backend.calls, llm.trip_after)  # stops calling once tripped


if __name__ == "__main__":
    unittest.main()
