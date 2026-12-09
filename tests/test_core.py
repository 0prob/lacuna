"""Core tests. Stdlib unittest only, no network, no LLM.

Run:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lacuna.backtest import run_backtest
from lacuna.cli import main as cli_main
from lacuna.config import ensure_dirs, load
from lacuna.engine import Engine
from lacuna.graph import direct_cooc, find_bridges, index_new_docs, lexically_related
from lacuna.llm import LLM, LLMResponse, LLMUnavailable, NullBackend, cosine, get_embedder
from lacuna.novelty import _containment, screen as screen_novelty
from lacuna.operators import run as run_op
from lacuna.scheduler import Bandit, update_archive
from lacuna.store import Store
from lacuna.types import Check, ClaimClass, Doc, Idea, Seed, Status, Verdict
from lacuna.util import fingerprint
from lacuna.verify import code as code_verify, symbolic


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

    def test_put_idea_updates_fingerprint_and_simhash(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            store = Store(cfg.paths.db)
            idea = Idea(title="alpha", statement="initial claim", claim_class=ClaimClass.CONCEPTUAL)
            store.put_idea(idea)
            idea.statement = "completely different refined hypothesis about mitochondria"
            store.put_idea(idea)
            self.assertEqual(store.idea_by_fingerprint(fingerprint(idea.text())), idea.id)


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

    def test_undefined_point_nan_is_not_counterexample(self):
        idea = Idea(statement="(x**2 - 1)/(x - 1) = x + 1", claim_class=ClaimClass.FORMAL)
        [check] = symbolic.check(idea, self.cfg)
        self.assertEqual(check.verdict, Verdict.SUPPORTED)


class CodeVerifyTests(unittest.TestCase):
    def test_nan_and_inf_scores_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            idea = Idea(
                claim_class=ClaimClass.COMPUTATIONAL,
                structured={"code": "print('SCORE=nan')", "baseline_score": 0.5},
            )
            [check] = code_verify.check(idea, cfg)
            self.assertEqual(check.verdict, Verdict.INCONCLUSIVE)
            idea_inf = Idea(
                claim_class=ClaimClass.COMPUTATIONAL,
                structured={"code": "print('SCORE=inf')", "baseline_score": 0.5},
            )
            [check_inf] = code_verify.check(idea_inf, cfg)
            self.assertEqual(check_inf.verdict, Verdict.INCONCLUSIVE)

    def test_valid_scored_code_beats_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            idea = Idea(
                claim_class=ClaimClass.COMPUTATIONAL,
                structured={"code": "print('SCORE=0.9')", "baseline_score": 0.5},
            )
            [check] = code_verify.check(idea, cfg)
            self.assertEqual(check.verdict, Verdict.SUPPORTED)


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
        self.store.close()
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

    def test_concepts_indexed_and_sentence_polarity_extracted(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            store = Store(cfg.paths.db)
            docs = [
                Doc(id="c1", source="test", native_id="1", year=2020,
                    title="Alpha study", abstract="Alpha treats beta in patients.",
                    concepts=[{"name": "canonical_alpha", "score": 1.0},
                              {"name": "canonical_beta", "score": 1.0}]),
                Doc(id="c2", source="test", native_id="2", year=2020,
                    title="Alpha study 2", abstract="Alpha treats beta consistently.",
                    concepts=[{"name": "canonical_alpha", "score": 1.0},
                              {"name": "canonical_beta", "score": 1.0}]),
                Doc(id="c3", source="test", native_id="3", year=2021,
                    title="Beta gamma", abstract="Beta inhibits gamma signaling.",
                    concepts=[{"name": "canonical_beta", "score": 1.0},
                              {"name": "canonical_gamma", "score": 1.0}]),
                Doc(id="c4", source="test", native_id="4", year=2021,
                    title="Beta gamma 2", abstract="Beta inhibits gamma activity.",
                    concepts=[{"name": "canonical_beta", "score": 1.0},
                              {"name": "canonical_gamma", "score": 1.0}]),
                Doc(id="c5", source="test", native_id="5", year=2021,
                    title="Unrelated optics", abstract="Laser interferometry mirrors.",
                    concepts=[{"name": "optics", "score": 1.0}]),
                Doc(id="c6", source="test", native_id="6", year=2021,
                    title="Unrelated geology", abstract="Basalt lava strata.",
                    concepts=[{"name": "geology", "score": 1.0}]),
            ]
            store.upsert_docs(docs)
            index_new_docs(store, cfg)
            tid = store.lookup_term("canonical_alpha")
            self.assertIsNotNone(tid)
            kind = store.conn.execute("SELECT kind FROM term WHERE id=?", (tid,)).fetchone()[0]
            self.assertEqual(kind, "concept")
            bridges = find_bridges(store, min_leg_n=2, max_direct_ac=0, min_npmi=0.0)
            self.assertTrue(any(b.sentence_coocs > 0 for b in bridges))
            gen = run_op("concept_bridge", store, cfg, LLM(cfg, store), Seed(domain="bio"))
            self.assertGreater(len(gen.ideas), 0)

    def test_contradiction_mine_finds_conflicting_docs(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            store = Store(cfg.paths.db)
            docs = [
                Doc(id="pos1", source="test", native_id="1", year=2020,
                    title="Magnesium migraine trial",
                    abstract="Our trial demonstrates that magnesium significantly improves migraine."),
                Doc(id="neg1", source="test", native_id="2", year=2021,
                    title="Magnesium migraine null",
                    abstract="We found no evidence and no significant effect of magnesium on migraine."),
            ]
            store.upsert_docs(docs)
            index_new_docs(store, cfg)
            gen = run_op("contradiction_mine", store, cfg, LLM(cfg, store), Seed(domain="med"))
            self.assertGreaterEqual(len(gen.ideas), 1)
            self.assertEqual(gen.ideas[0].operator, "contradiction_mine")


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

    def test_offline_sources_do_not_claim_no_prior_art_found(self):
        class FailingCorpus:
            def search(self, query, sources=None, limit=20, year_max=None, year_min=None):
                return {s: [] for s in (sources or [])}

            def last_error(self, source_name):
                return "HTTP 429"

        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td), corpus={"sources": ["openalex", "crossref"]})
            store = Store(cfg.paths.db)
            llm = LLM(cfg, store)
            idea = Idea(title="t", statement="magnesium treats migraine",
                        structured={"query_terms": ["magnesium", "migraine"]})
            nov = screen_novelty(store, FailingCorpus(), llm, idea, cfg)
            self.assertEqual(nov.verdict, "uncertain")
            self.assertTrue(all(p.error == "HTTP 429" for p in nov.probes))
            self.assertEqual(nov.sources_searched, [])

    def test_local_corpus_prescreen_short_circuits_known(self):
        class NeverCalledCorpus:
            def search(self, *a, **kw):
                raise AssertionError("external search should not be called")

        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            store = Store(cfg.paths.db)
            store.upsert_docs([Doc(
                id="local:1", source="test", native_id="1", year=2020,
                title="Magnesium for migraine",
                abstract="Magnesium supplementation reduces migraine frequency.",
            )])
            idea = Idea(title="t", statement="magnesium migraine",
                        structured={"query_terms": ["magnesium", "migraine"]})
            nov = screen_novelty(store, NeverCalledCorpus(), LLM(cfg, store), idea, cfg)
            self.assertEqual(nov.verdict, "known")
            self.assertEqual(nov.sources_searched, ["local_corpus"])

    def test_embedder_hashing_and_cosine(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td), llm={"embed_backend": "hashing", "embed_dim": 128})
            emb = get_embedder(cfg)
            v1, v2, v3 = emb.embed([
                "magnesium reduces migraine",
                "magnesium reduces migraine attacks",
                "quantum annealing qubits",
            ])
            self.assertGreater(cosine(v1, v2), cosine(v1, v3))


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

    def test_update_archive_no_duplicate_idea_in_cell(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            store = Store(cfg.paths.db)
            idea = Idea(title="t", statement="s", domain="bio", claim_class=ClaimClass.CONCEPTUAL)
            idea.score = 0.5
            store.put_idea(idea)
            self.assertTrue(update_archive(store, idea, cfg))
            idea.score = 0.8
            self.assertTrue(update_archive(store, idea, cfg))
            rows = store.conn.execute("SELECT COUNT(*) FROM elite WHERE idea_id=?", (idea.id,)).fetchone()[0]
            self.assertEqual(rows, 1)

    def test_global_elo_active_harvest_and_cli_rate(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            eng = Engine(cfg)
            anchor = Idea(title="anchor", statement="anchor claim",
                          claim_class=ClaimClass.CONCEPTUAL, status=Status.SURVIVOR)
            anchor.score = 0.9
            eng.store.put_idea(anchor)
            update_archive(eng.store, anchor, cfg)
            elites = eng.store.top_elites(limit=4)
            self.assertEqual(len(elites), 1)

            # Active harvest invokes harvest() for surviving bridge query_terms
            called = []
            eng.harvest = lambda qs, **kw: called.append(qs) or {}
            surv = Idea(title="s", statement="s", structured={"query_terms": ["alpha", "beta"]})
            surv.score = 0.8
            eng._active_harvest_for([surv])
            self.assertEqual(called, [["alpha beta"]])

            # CLI rate updates status and bandit arm
            arm = eng.bandit.ensure_arms(["abc_bridge"], ["bio"])[0]
            surv.arm = arm.id
            eng.store.put_idea(surv)
            rc = cli_main(["--root", td, "why", surv.id, "--rate", "useful", "--note", "solid"])
            self.assertEqual(rc, 0)
            got = eng.store.get_idea(surv.id, with_evidence=False)
            self.assertEqual(got.status, Status.PROMOTED)
            self.assertGreater(eng.store.get_arm(arm.id).pulls, 0)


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

    def test_project_file_clamps_lower_bounds_and_rejects_nan_and_non_dict(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "lacuna.yaml").write_text(
                "generate:\n  candidates_per_iteration: -5\n"
                "novelty:\n  known_sim: .nan\n"
                "verify:\n  judge_panel: 0\n")
            cfg = load(td, use_cache=False)
            self.assertEqual(cfg.generate.candidates_per_iteration, 1)
            self.assertEqual(cfg.novelty.known_sim, 0.9)
            self.assertEqual(cfg.verify.judge_panel, 1)
        with tempfile.TemporaryDirectory() as td2:
            Path(td2, "lacuna.yaml").write_text("- just a list\n")
            cfg2 = load(td2, use_cache=False)
            self.assertEqual(cfg2.generate.candidates_per_iteration, 12)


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


PUBMED_XML = b"""<?xml version="1.0"?><PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID>111</PMID><Article>
 <Journal><JournalIssue><PubDate><MedlineDate>1988 Jan-Feb</MedlineDate></PubDate></JournalIssue>
  <Title>Headache</Title></Journal>
 <ArticleTitle>Magnesium in <i>migraine</i>.</ArticleTitle>
 <Abstract><AbstractText Label="BACKGROUND">Low magnesium.</AbstractText>
  <AbstractText Label="RESULTS">Fewer attacks.</AbstractText></Abstract>
 <AuthorList><Author><LastName>Doe</LastName><ForeName>J</ForeName></Author></AuthorList>
</Article><MeshHeadingList><MeshHeading><DescriptorName MajorTopicYN="Y">Magnesium</DescriptorName>
</MeshHeading></MeshHeadingList></MedlineCitation>
<PubmedData><ArticleIdList><ArticleId IdType="doi">10.1/x</ArticleId></ArticleIdList></PubmedData>
</PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>222</PMID><Article>
 <Journal><JournalIssue><PubDate><Year>1994</Year></PubDate></JournalIssue><Title>J</Title></Journal>
 <ArticleTitle>Old record.</ArticleTitle></Article>
 <OtherAbstract Type="PIP" Language="eng"><AbstractText>Only here.</AbstractText></OtherAbstract>
</MedlineCitation></PubmedArticle></PubmedArticleSet>"""


class SourceParsingTests(unittest.TestCase):
    """Payload parsers for the biomedical sources, from canned responses."""

    def setUp(self):
        from lacuna.corpus import HttpCache
        self.td = tempfile.TemporaryDirectory()
        self.cfg = make_cfg(Path(self.td.name))
        self.cache = HttpCache(self.cfg.paths.cache_db, 1)

    def tearDown(self):
        self.cache.close()
        self.td.cleanup()

    def test_pubmed_structured_and_other_abstract(self):
        from lacuna.corpus import PubMed
        a, b = PubMed(self.cfg, self.cache)._parse(PUBMED_XML)
        self.assertEqual((a.id, a.year, a.doi), ("pmid:111", 1988, "10.1/x"))
        self.assertEqual(a.title, "Magnesium in migraine.")
        self.assertIn("Background: Low magnesium.", a.abstract)
        self.assertEqual(a.concepts, [{"name": "magnesium", "score": 1.0}])
        self.assertEqual(b.abstract, "Only here.")

    def test_europepmc_shares_pmid_ids_with_pubmed(self):
        from lacuna.corpus import EuropePMC
        src = EuropePMC(self.cfg, self.cache)
        med = src._to_doc({"source": "MED", "id": "111", "pmid": "111", "title": "T",
                           "abstractText": "<p>A</p>", "pubYear": "1988"})
        ppr = src._to_doc({"source": "PPR", "id": "PPR9", "doi": "10.2/y", "title": "P",
                           "abstractText": "B", "pubYear": "2024"})
        self.assertEqual(med.id, "pmid:111")
        self.assertEqual((ppr.id, ppr.venue), ("doi:10.2/y", "preprint"))

    def test_clinicaltrials_text_links_condition_and_intervention(self):
        from lacuna.corpus import ClinicalTrials
        d = ClinicalTrials(self.cfg, self.cache)._to_doc({"protocolSection": {
            "identificationModule": {"nctId": "NCT1", "briefTitle": "Fish oil in Raynaud"},
            "conditionsModule": {"conditions": ["Raynaud Disease"], "keywords": ["raynaud disease"]},
            "armsInterventionsModule": {"interventions": [{"name": "Fish oil"}]},
            "statusModule": {"startDateStruct": {"date": "2003-05"}}}})
        self.assertEqual((d.id, d.year), ("nct:NCT1", 2003))
        self.assertIn("Raynaud Disease", d.abstract)
        self.assertIn("Fish oil", d.abstract)
        self.assertEqual(len(d.concepts), 1)  # condition and keyword deduplicated


class AuditRegressionTests(unittest.TestCase):
    def test_symbolic_handles_math_functions_and_string_equation(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            idea = Idea(
                title="trig",
                statement="sin(x)**2 + cos(x)**2 = 1",
                claim_class=ClaimClass.FORMAL,
                structured={"equation": "sin(x)**2 + cos(x)**2 = 1"},
            )
            checks = symbolic.check(idea, cfg)
            self.assertEqual(checks[0].verdict, Verdict.SUPPORTED)

    def test_code_verify_ignores_nonfinite_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            idea = Idea(
                title="nan baseline",
                statement="computes score",
                claim_class=ClaimClass.COMPUTATIONAL,
                structured={"code": "print('SCORE=1.5')", "baseline_score": "nan"},
            )
            checks = code_verify.check(idea, cfg)
            self.assertEqual(checks[0].verdict, Verdict.SUPPORTED)

    def test_config_rejects_float_for_int_setting(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "lacuna.yaml").write_text("llm:\n  max_tokens: 100.5\n", encoding="utf-8")
            cfg = load(root, use_cache=False)
            self.assertEqual(cfg.llm.max_tokens, 16000)

    def test_cli_accepts_debug_flag(self):
        from lacuna.cli import build_parser
        args = build_parser().parse_args(["--debug", "status"])
        self.assertTrue(args.debug)

    def test_store_and_engine_context_manager_close_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            with Engine(cfg) as eng:
                eng.store.set_meta("k", "v")
                self.assertEqual(eng.store.get_meta("k"), "v")

    def test_sentence_cooc_tracked_in_graph(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            with Store(cfg.paths.db) as store:
                docs = [
                    Doc(id="d:1", source="test", native_id="1",
                        title="Alpha beta.", abstract="Alpha interacts with beta directly.", year=2020),
                    Doc(id="d:2", source="test", native_id="2",
                        title="Alpha gamma.", abstract="Alpha is studied. " + ("padding " * 10) + "Gamma is separate.", year=2020),
                    Doc(id="d:3", source="test", native_id="3",
                        title="Beta delta.", abstract="Beta and gamma appear in this third doc.", year=2020),
                ]
                store.upsert_docs(docs)
                index_new_docs(store, cfg)
                a = store.lookup_term("alpha")
                b = store.lookup_term("beta")
                g = store.lookup_term("gamma")
                self.assertIsNotNone(a)
                self.assertIsNotNone(b)
                self.assertIsNotNone(g)
                row_ab = store.conn.execute("SELECT sent_n FROM cooc WHERE a=? AND b=?", (min(a, b), max(a, b))).fetchone()
                self.assertGreater(row_ab[0], 0)

    def test_novelty_proximity_discounts_distant_terms(self):
        from lacuna.novelty import _proximity_sim
        distant = "alpha " + " ".join(f"filler{i}" for i in range(40)) + " omega"
        close = "alpha and omega interact directly in this model"
        self.assertLess(_proximity_sim(["alpha", "omega"], distant, 0.9), 0.9)
        self.assertEqual(_proximity_sim(["alpha", "omega"], close, 0.9), 1.0)

    def test_upsert_docs_deduplicates_by_doi_and_title(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            with Store(cfg.paths.db) as store:
                d1 = Doc(id="arxiv:1", source="arxiv", native_id="1",
                         title="A Very Specific Cross-Source Paper Title",
                         abstract="text", year=2024, doi="10.1234/abc")
                d2 = Doc(id="doi:10.1234/abc", source="crossref", native_id="10.1234/abc",
                         title="A Very Specific Cross-Source Paper Title",
                         abstract="text", year=2024, doi="10.1234/ABC")
                d3 = Doc(id="openalex:W9", source="openalex", native_id="W9",
                         title="A Very Specific Cross-Source Paper Title",
                         abstract="text", year=2024, doi="")
                self.assertEqual(store.upsert_docs([d1, d2, d3]), 1)
                self.assertEqual(store.doc_count(), 1)

    def test_symbolic_discrete_enumeration_catches_integer_counterexample(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            idea = Idea(
                title="fermat-ish",
                statement="n**2 + n + 41 > 0",
                claim_class=ClaimClass.FORMAL,
                structured={"equation": "n**2 - n - 6 > 0", "domain": "int"},
            )
            [check] = symbolic.check(idea, cfg)
            self.assertEqual(check.verifier, "sympy.enumerate")
            self.assertEqual(check.verdict, Verdict.REFUTED)

    def test_simhash_band_index_finds_near_duplicate(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = make_cfg(Path(td))
            with Store(cfg.paths.db) as store:
                a = Idea(title="Fish oil and Raynaud", statement="Fish oil reduces blood viscosity in Raynaud patients.")
                b = Idea(title="Fish oil and Raynaud", statement="Fish oil reduces blood viscosity in Raynaud patients.")
                store.put_idea(a)
                hits = store.find_similar_ideas(b, max_hamming=6, limit=5)
                self.assertEqual([h[0] for h in hits], [a.id])

    def test_cli_search_explore_offline_and_prefix_why(self):
        import io
        import os
        from contextlib import redirect_stdout
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = make_cfg(root)
            with Store(cfg.paths.db) as store:
                store.upsert_docs(swanson_corpus())
                index_new_docs(store, cfg)
            buf = io.StringIO()
            with patch.dict(os.environ, {"LACUNA_LLM__BACKENDS": '["null"]'}):
                with redirect_stdout(buf):
                    rc = cli_main([
                        "--root", str(root), "explore", "viscosity",
                        "--offline", "--iterations", "2", "--operator", "abc_bridge",
                    ])
                self.assertEqual(rc, 0)
                out = buf.getvalue()
                self.assertIn("Explore complete", out)

                with Store(cfg.paths.db) as store:
                    ideas = store.search_ideas("viscosity", limit=5)
                    self.assertTrue(ideas)
                    prefix = ideas[0].id[:-4]
                    resolved, amb = store.resolve_idea_id(prefix)
                    self.assertEqual(resolved, ideas[0].id)
                    self.assertEqual(amb, [])

                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    self.assertEqual(cli_main(["--root", str(root), "why", prefix]), 0)
                    self.assertEqual(cli_main(["--root", str(root), "search", "viscosity", "--json"]), 0)
                    self.assertEqual(cli_main(["--root", str(root), "search", "--json"]), 0)
                    self.assertEqual(cli_main(["--root", str(root), "status", "--json"]), 0)
                self.assertIn("## Claim", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
