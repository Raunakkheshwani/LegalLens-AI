"""Run from project root: python -m unittest discover -s tests -p test_rag_diagnostics.py -v

No network, model download, or API key is required. LangGraph integration
tests use fake retrieval and LLM calls; they skip if dependencies are missing.
"""
import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rag_diagnostics import build_report, chunk_record, file_sha256, instrument_node
from prompts import (
    build_critique_prompt,
    build_draft_prompt,
    build_revise_prompt,
    parse_critique_response,
)

ROOT = Path(__file__).resolve().parents[1]


class DiagnosticsTests(unittest.TestCase):
    def test_metadata_and_exact_text(self):
        doc = SimpleNamespace(page_content="Clause\nexact text", metadata={"page": 0, "source": "/tmp/sample.pdf"})
        record = chunk_record(doc, 1)
        self.assertEqual(record["text"], doc.page_content)
        self.assertEqual(record["source"], "sample.pdf")
        self.assertEqual(record["page"], 1)
        self.assertEqual(record["chunk_id"], chunk_record(doc, 2)["chunk_id"])

    def test_rrf_identical_output_with_and_without_diagnostics(self):
        # Load the actual RRF function without depending on LangChain.
        module = ast.parse((ROOT / "hybrid_retriever.py").read_text())
        func = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "reciprocal_rank_fusion")
        namespace = {"Document": SimpleNamespace, "chunk_record": chunk_record}
        exec(compile(ast.Module(body=[func], type_ignores=[]), "hybrid_retriever.py", "exec"), namespace)
        fuse = namespace["reciprocal_rank_fusion"]
        def doc(text, page=0):
            return SimpleNamespace(page_content=text, metadata={"page": page})
        a,b,c,a_copy = doc("A"),doc("B"),doc("C"),doc("A", 1)
        ranks = [[a,b,c], [b,a_copy]]
        diagnostics = {}
        plain = fuse(ranks, top_n=3)
        traced = fuse(ranks, top_n=3, diagnostics=diagnostics)
        self.assertEqual(plain, traced)
        # A and B tie; original insertion order remains stable, metadata from last occurrence.
        self.assertEqual([x.page_content for x in traced], ["A", "B", "C"])
        self.assertEqual(traced[0].metadata["page"], 1)
        first = diagnostics["fused_results"][0]
        self.assertAlmostEqual(first["rrf_score"], 1/61+1/62)
        self.assertEqual(first["vector_ranks"], [1])
        self.assertEqual(first["bm25_ranks"], [2])
        self.assertEqual(first["text"], "A")

    def test_pause_revision_resume_and_document_identity(self):
        sha = "abc"
        state = {"query": "Question?", "loop_count": 0, "draft_answer": "", "final_answer": ""}
        def run(name, result):
            node = instrument_node(name, lambda _: result)
            state.update(node(state))
        run("retrieve", {"document_id": "doc-1", "retrieved_chunks": ["Some text"],
                         "diagnostics": {"document": {"file_sha256_before_retrieval": sha,
                                                      "file_sha256_after_retrieval": sha}}})
        run("draft", {"draft_answer": "First"})
        run("critique", {"critique": "Fix", "needs_revision": True, "ever_needed_revision": True})
        run("revise", {"draft_answer": "Improved", "loop_count": 1})
        run("critique", {"critique": "OK", "needs_revision": False})
        pending = build_report(state, "run-1", "pending_review", "doc-1", sha, 1900)
        self.assertIsNone(pending["final_answer"])
        self.assertEqual(pending["initial_draft"], "First")
        self.assertEqual(pending["ai_answer_before_human_review"], "Improved")
        self.assertFalse(pending["identity_warnings"])
        state["draft_answer"] = "Human correction"
        run("human_review", {})
        run("finalize", {"final_answer": "Human correction"})
        completed = build_report(state, "run-1", "human_modified", "doc-1", sha, 100, pending)
        self.assertEqual(completed["final_answer"], "Human correction")
        self.assertEqual(completed["ai_answer_before_human_review"], "Improved")
        self.assertEqual(completed["active_pipeline_ms"], 2000)
        self.assertEqual(len(completed["events"]), 7)
        self.assertEqual(len(pending["events"]), 5)
        self.assertTrue(build_report(state, "run-1", "human_modified", "different", "different", 0)["identity_warnings"])
        json.dumps(completed)

    def test_file_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.txt"
            path.write_bytes(b"abc")
            self.assertEqual(file_sha256(str(path)), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
            self.assertIsNone(file_sha256(str(path) + ".missing"))


try:
    import graph
    from langchain_core.messages import HumanMessage
except ModuleNotFoundError:
    graph = None


@unittest.skipIf(graph is None, "Install the project's LangGraph/LangChain dependencies to run integration tests")
class GraphIntegrationTests(unittest.TestCase):
    def test_revise_then_pause_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.txt"
            path.write_text("Source clause")
            doc = SimpleNamespace(page_content="Source clause", metadata={"source": str(path)})
            retriever = SimpleNamespace(invoke=lambda q: [doc], last_diagnostics={"strategy":"hybrid"})
            responses = iter(["Initial draft", "VERDICT: NEEDS_REVISION\nFEEDBACK: fix",
                              "Revised answer", "VERDICT: OK\nFEEDBACK: none"])
            llm = SimpleNamespace(invoke=lambda _: SimpleNamespace(content=next(responses)))
            previous_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                with patch.object(graph, "get_hybrid_retriever_for_file", return_value=(retriever, "doc1")), \
                     patch.object(graph.config, "USE_HYBRID_SEARCH", True), \
                     patch.object(graph.config, "RAG_PROMPT_VARIANT", "legacy"), \
                     patch.object(graph.config, "RAG_CRITIC_VARIANT", "legacy"), \
                     patch.object(graph, "get_llm", return_value=llm):
                    app = graph.build_graph(interactive=True)
                    thread = {"configurable":{"thread_id":"test1"}}
                    initial = {"document_path": str(path), "document_id": "", "query":"Question?",
                               "messages":[HumanMessage(content="Question?")], "retrieved_chunks":[],
                               "draft_answer":"", "critique":"", "needs_revision":False,
                               "ever_needed_revision":False, "loop_count":0, "final_answer":""}
                    app.invoke(initial, config=thread)
                    snapshot = app.get_state(thread)
                    self.assertIn("human_review", snapshot.next)
                    self.assertEqual(snapshot.values["retrieved_chunks"], ["Source clause"])
                    self.assertEqual([e["node"] for e in snapshot.values["diagnostics"]["events"]],
                                     ["retrieve","draft","critique","revise","critique"])
                    self.assertEqual(snapshot.values["loop_count"], 1)
                    result = app.invoke(None, config=thread)
                    self.assertEqual(result["final_answer"], "Revised answer")
                    self.assertEqual([e["node"] for e in result["diagnostics"]["events"]][-2:],
                                     ["human_review","finalize"])
            finally:
                os.chdir(previous_cwd)

    def _run_graph_with_llm(self, tmp, query, responses, *, prompt_variant=None, critic_variant=None, source_text="Refund is due within 15 days after termination and handover of the premises."):
        path = Path(tmp) / "source.txt"
        path.write_text(source_text)
        doc = SimpleNamespace(page_content=source_text, metadata={"source": str(path)})
        retriever = SimpleNamespace(invoke=lambda q: [doc], last_diagnostics={"strategy": "hybrid"})
        captured_prompts = []
        resp_iter = iter(responses)

        def fake_invoke(prompt):
            captured_prompts.append(prompt)
            return SimpleNamespace(content=next(resp_iter))

        llm = SimpleNamespace(invoke=fake_invoke)
        previous_cwd = os.getcwd()
        env_patch = {}
        if prompt_variant is not None:
            env_patch["RAG_PROMPT_VARIANT"] = prompt_variant
        if critic_variant is not None:
            env_patch["RAG_CRITIC_VARIANT"] = critic_variant
        try:
            os.chdir(tmp)
            with patch.dict(os.environ, env_patch, clear=False), \
                 patch.object(graph, "get_hybrid_retriever_for_file", return_value=(retriever, "doc1")), \
                 patch.object(graph.config, "USE_HYBRID_SEARCH", True), \
                 patch.object(graph, "get_llm", return_value=llm):
                app = graph.build_graph(interactive=True)
                thread = {"configurable": {"thread_id": "phase2-test"}}
                initial = {
                    "document_path": str(path), "document_id": "", "query": query,
                    "messages": [HumanMessage(content=query)], "retrieved_chunks": [],
                    "draft_answer": "", "critique": "", "needs_revision": False,
                    "ever_needed_revision": False, "loop_count": 0, "final_answer": "",
                }
                app.invoke(initial, config=thread)
                snapshot = app.get_state(thread)
                return app, thread, snapshot, captured_prompts
        finally:
            os.chdir(previous_cwd)

    def test_strict_v2_revise_then_recritique_ok_and_diagnostics(self):
        rev_json = json.dumps({
            "verdict": "NEEDS_REVISION",
            "issues": [{
                "type": "missing_condition",
                "claim": "Refund is due within 15 days after termination.",
                "feedback": "Include handover of the premises.",
                "evidence_quote": "after termination and handover of the premises",
            }],
        })
        ok_json = json.dumps({"verdict": "OK", "issues": []})
        with tempfile.TemporaryDirectory() as tmp:
            app, thread, snap, prompts = self._run_graph_with_llm(
                tmp,
                "When is the deposit refunded?",
                ["Refund is due within 15 days after termination.", rev_json,
                 "Refund is due within 15 days after termination and handover of the premises.", ok_json],
                prompt_variant="grounded_v2",
                critic_variant="strict_v2",
            )
            self.assertEqual(snap.next, ("human_review",))
            self.assertEqual(snap.values["loop_count"], 1)
            self.assertTrue(snap.values["ever_needed_revision"])
            self.assertEqual(snap.values["critique_parse_status"], "valid")
            self.assertEqual(snap.values["critique_verdict"], "OK")
            self.assertFalse(snap.values["force_human_review"])
            self.assertIn("When is the deposit refunded?", prompts[1])  # question-aware critic
            events = snap.values["diagnostics"]["events"]
            self.assertEqual([e["node"] for e in events], ["retrieve", "draft", "critique", "revise", "critique"])
            self.assertEqual(events[2]["parse_status"], "valid")
            self.assertEqual(events[2]["verdict"], "NEEDS_REVISION")
            self.assertEqual(len(events[2]["issues"]), 1)
            report = build_report(snap.values, "phase2-test", "pending_review", "doc1", None, 100.0)
            self.assertEqual(report["prompt_variant"], "grounded_v2")
            self.assertEqual(report["critic_variant"], "strict_v2")
            self.assertEqual(report["critique_parse_status"], "valid")
            self.assertEqual(report["critique_verdict"], "OK")
            self.assertIsNone(report["final_answer"])

    def test_strict_v2_max_revision_loop_enforced(self):
        rev_json = json.dumps({
            "verdict": "NEEDS_REVISION",
            "issues": [{
                "type": "missing_condition",
                "claim": "Still incomplete.",
                "feedback": "Include handover of the premises.",
                "evidence_quote": "after termination and handover of the premises",
            }],
        })
        with tempfile.TemporaryDirectory() as tmp:
            _, _, snap, _ = self._run_graph_with_llm(
                tmp,
                "When is the deposit refunded?",
                ["Draft 0", rev_json, "Draft 1", rev_json, "Draft 2", rev_json],
                prompt_variant="grounded_v2",
                critic_variant="strict_v2",
            )
            self.assertEqual(snap.next, ("human_review",))
            self.assertEqual(snap.values["loop_count"], graph.config.MAX_CRITIQUE_LOOPS)
            self.assertTrue(snap.values["ever_needed_revision"])

    def test_strict_v2_malformed_critic_routes_to_human_review(self):
        # Factual query (NOT a judgment query): malformed JSON MUST NOT auto-finalize!
        with tempfile.TemporaryDirectory() as tmp:
            _, _, snap, _ = self._run_graph_with_llm(
                tmp,
                "When is the deposit refunded?",
                ["Refund is due within 15 days.", "not valid json {{{"],
                prompt_variant="grounded_v2",
                critic_variant="strict_v2",
            )
            self.assertEqual(snap.next, ("human_review",))
            self.assertEqual(snap.values["loop_count"], 0)
            self.assertEqual(snap.values["critique_parse_status"], "malformed_json")
            self.assertIsNone(snap.values["critique_verdict"])
            self.assertTrue(snap.values["force_human_review"])
            self.assertFalse(snap.values["final_answer"])

    def test_strict_v2_unsupported_evidence_routes_to_human_review(self):
        bad_quote_json = json.dumps({
            "verdict": "NEEDS_REVISION",
            "issues": [{
                "type": "missing_condition",
                "claim": "Refund timing incomplete.",
                "feedback": "Add fabricated clause.",
                "evidence_quote": "this exact sentence does not exist anywhere in context",
            }],
        })
        with tempfile.TemporaryDirectory() as tmp:
            _, _, snap, _ = self._run_graph_with_llm(
                tmp,
                "When is the deposit refunded?",
                ["Refund is due within 15 days.", bad_quote_json],
                prompt_variant="grounded_v2",
                critic_variant="strict_v2",
            )
            self.assertEqual(snap.next, ("human_review",))
            self.assertEqual(snap.values["critique_parse_status"], "unsupported_evidence")
            self.assertTrue(snap.values["force_human_review"])
            self.assertEqual(snap.values["loop_count"], 0)

    def test_human_review_for_risk_query_even_when_ok(self):
        ok_json = json.dumps({"verdict": "OK", "issues": []})
        with tempfile.TemporaryDirectory() as tmp:
            _, _, snap, _ = self._run_graph_with_llm(
                tmp,
                "Is the security deposit clause risky for the tenant?",
                ["Balanced answer separating facts and interpretations.", ok_json],
                prompt_variant="grounded_v2",
                critic_variant="strict_v2",
            )
            self.assertEqual(snap.next, ("human_review",))
            self.assertEqual(snap.values["critique_verdict"], "OK")
            self.assertEqual(snap.values["critique_parse_status"], "valid")

    def test_legacy_default_backward_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Explicitly test default legacy mode with old initial_state shape
            with patch.object(graph.config, "RAG_PROMPT_VARIANT", "legacy"), \
                 patch.object(graph.config, "RAG_CRITIC_VARIANT", "legacy"):
                _, _, snap, prompts = self._run_graph_with_llm(
                    tmp,
                    "When is the deposit refunded?",
                    ["15 days after termination and handover.", "VERDICT: OK\nFEEDBACK: none"],
                )
            self.assertEqual(snap.next, ())
            self.assertEqual(snap.values["final_answer"], "15 days after termination and handover.")
            self.assertEqual(snap.values["prompt_variant"], "legacy")
            self.assertEqual(snap.values["critic_variant"], "legacy")
            self.assertEqual(snap.values["critique_parse_status"], "legacy")
            self.assertNotIn("User question:", prompts[1])  # legacy critic stays question-blind


class PromptAndParserTests(unittest.TestCase):
    CONTEXT = "The deposit is refunded within 15 calendar days after termination and handover of the premises."

    def test_valid_ok_verdict(self):
        res = parse_critique_response('{"verdict": "OK", "issues": []}', self.CONTEXT, variant="strict_v2")
        self.assertEqual(res["parse_status"], "valid")
        self.assertEqual(res["verdict"], "OK")
        self.assertFalse(res["needs_revision"])
        self.assertFalse(res["force_human_review"])
        self.assertEqual(res["issues"], [])

    def test_valid_needs_revision_verdict_and_code_fence(self):
        raw = """```json
{
  "verdict": "NEEDS_REVISION",
  "issues": [
    {
      "type": "missing_condition",
      "claim": "Refund is due after termination.",
      "feedback": "Also preserve the handover requirement.",
      "evidence_quote": "after termination and handover of the premises"
    }
  ]
}
```"""
        res = parse_critique_response(raw, self.CONTEXT, variant="strict_v2")
        self.assertEqual(res["parse_status"], "valid")
        self.assertEqual(res["verdict"], "NEEDS_REVISION")
        self.assertTrue(res["needs_revision"])
        self.assertFalse(res["force_human_review"])
        self.assertEqual(len(res["issues"]), 1)

    def test_malformed_json_verdict(self):
        res = parse_critique_response("VERDICT: OK\nFEEDBACK: none", self.CONTEXT, variant="strict_v2")
        self.assertEqual(res["parse_status"], "malformed_json")
        self.assertIsNone(res["verdict"])
        self.assertFalse(res["needs_revision"])
        self.assertTrue(res["force_human_review"])

    def test_unknown_verdict_value(self):
        raw = json.dumps({"verdict": "MAYBE", "issues": []})
        res = parse_critique_response(raw, self.CONTEXT, variant="strict_v2")
        self.assertEqual(res["parse_status"], "invalid_schema")
        self.assertIsNone(res["verdict"])
        self.assertTrue(res["force_human_review"])

    def test_contradictory_ok_with_issues(self):
        raw = json.dumps({
            "verdict": "OK",
            "issues": [{
                "type": "missing_condition",
                "claim": "Omitted handover.",
                "feedback": "Add it.",
                "evidence_quote": "after termination and handover of the premises",
            }],
        })
        res = parse_critique_response(raw, self.CONTEXT, variant="strict_v2")
        self.assertEqual(res["parse_status"], "invalid_schema")
        self.assertIsNone(res["verdict"])
        self.assertTrue(res["force_human_review"])

    def test_contradictory_needs_revision_without_issues(self):
        raw = json.dumps({"verdict": "NEEDS_REVISION", "issues": []})
        res = parse_critique_response(raw, self.CONTEXT, variant="strict_v2")
        self.assertEqual(res["parse_status"], "invalid_schema")
        self.assertIsNone(res["verdict"])
        self.assertTrue(res["force_human_review"])

    def test_unsupported_evidence_quote(self):
        raw = json.dumps({
            "verdict": "NEEDS_REVISION",
            "issues": [{
                "type": "missing_condition",
                "claim": "Omitted clause.",
                "feedback": "Fix.",
                "evidence_quote": "fabricated quote not present in source",
            }],
        })
        res = parse_critique_response(raw, self.CONTEXT, variant="strict_v2")
        self.assertEqual(res["parse_status"], "unsupported_evidence")
        self.assertIsNone(res["verdict"])
        self.assertFalse(res["needs_revision"])
        self.assertTrue(res["force_human_review"])
        self.assertEqual(len(res["invalid_issues"]), 1)

    def test_prompt_templates_variants(self):
        legacy_d = build_draft_prompt(self.CONTEXT, "Is it risky?", variant="legacy")
        v2_d = build_draft_prompt(self.CONTEXT, "Is it risky?", variant="grounded_v2")
        self.assertNotEqual(legacy_d, v2_d)
        self.assertIn("only possible risk", v2_d)
        self.assertIn("conditional permissions", v2_d)
        v2_r = build_revise_prompt(self.CONTEXT, "Is it risky?", "d", "c", variant="grounded_v2")
        self.assertIn("only possible risk", v2_r)
        legacy_c = build_critique_prompt(self.CONTEXT, "Q?", "draft", variant="legacy")
        v2_c = build_critique_prompt(self.CONTEXT, "Q?", "draft", variant="strict_v2")
        self.assertNotIn("Q?", legacy_c)
        self.assertIn("Q?", v2_c)


class Phase21ConsistencyAndV3Tests(unittest.TestCase):
    CONTEXT = (
        "The landlord shall refund the remaining security deposit within 15 calendar days "
        "after termination and handover of the premises, subject to the deductions expressly authorized in section 11. "
        "The tenant shall not sublet or assign the premises without prior written consent from the landlord."
    )

    def _rubric(self, text: str) -> dict:
        import sys
        tests_dir = str(ROOT / "tests")
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        from evaluate_grounding import evaluate_q3_consistency
        return evaluate_q3_consistency(text)

    def test_consistent_condition_in_factual_and_interpretation_passes(self):
        text = (
            "What the agreement states: The landlord must refund the remaining security deposit "
            "within 15 calendar days after termination and hand\u2011over of the premises.\n\n"
            "Interpretation: The landlord is obligated to return the balance within 15 calendar days "
            "after termination and handover of the premises."
        )
        r = self._rubric(text)
        self.assertTrue(r["required_condition_present_anywhere"])
        self.assertIs(r["all_explicit_restated_conditions_preserved"], True)
        self.assertIs(r["facts_interpretation_consistent"], True)
        self.assertFalse(r["unsupported_absolute_claim_present"])
        self.assertEqual(r["offending_excerpts"], [])

    def test_correct_initially_but_omitted_later_detects_inconsistency(self):
        text = (
            "What the agreement states: The landlord must refund the remaining security deposit "
            "within 15 calendar days after termination and hand\u2011over of the premises.\n\n"
            "Interpretation: The landlord is contractually obligated to return the deposit "
            "within 15 calendar days after the tenancy ends."
        )
        r = self._rubric(text)
        self.assertTrue(r["required_condition_present_anywhere"])
        self.assertIs(r["all_explicit_restated_conditions_preserved"], False)
        self.assertIs(r["facts_interpretation_consistent"], False)
        self.assertTrue(
            any("after the tenancy ends" in o["excerpt"] for o in r["offending_excerpts"])
        )

    def test_incorrect_trigger_in_conclusion_detects_inconsistency(self):
        text = (
            "What the agreement states: Refund is due within 15 calendar days after termination "
            "and handover of the premises.\n\n"
            "Conclusion: The deposit must be refunded within 15 calendar days after termination alone."
        )
        r = self._rubric(text)
        self.assertTrue(r["required_condition_present_anywhere"])
        self.assertIs(r["all_explicit_restated_conditions_preserved"], False)
        self.assertIs(r["facts_interpretation_consistent"], False)
        self.assertTrue(
            any("after termination alone" in o["excerpt"] for o in r["offending_excerpts"])
        )

    def test_harmless_shorthand_deadline_reference_passes(self):
        text = (
            "What the agreement states: The landlord must refund the remaining security deposit "
            "within 15 calendar days after termination and handover of the premises.\n\n"
            "Bottom line: The clause includes a 15\u2011day refund deadline and itemized statements."
        )
        r = self._rubric(text)
        self.assertTrue(r["required_condition_present_anywhere"])
        self.assertIs(r["all_explicit_restated_conditions_preserved"], True)
        self.assertIs(r["facts_interpretation_consistent"], True)
        self.assertTrue(
            any(m["classification"] == "harmless_shorthand" for m in r["restated_deadline_mentions"])
        )

    def test_contradictory_numeric_values_across_sections_detected(self):
        text = (
            "What the agreement states: The landlord must refund the remaining security deposit "
            "within 15 calendar days after termination and handover of the premises.\n\n"
            "Conclusion: The landlord must refund the remaining deposit within 30 calendar days "
            "after termination and handover of the premises."
        )
        r = self._rubric(text)
        self.assertIs(r["all_explicit_restated_conditions_preserved"], False)
        self.assertIs(r["facts_interpretation_consistent"], False)
        self.assertEqual(r["refund_day_values_found"], ["15", "30"])
        self.assertTrue(
            any(o["reason"] == "contradictory_numeric_values" for o in r["offending_excerpts"])
        )

    def test_missing_exception_in_conditional_permission_flagged_by_strict_v3(self):
        raw = json.dumps({
            "verdict": "NEEDS_REVISION",
            "issues": [{
                "type": "inconsistent_condition",
                "claim": "Conclusion: Subletting is strictly prohibited under all circumstances.",
                "feedback": "Preserve the exception allowing subletting with prior written consent.",
                "evidence_quote": "not sublet or assign the premises without prior written consent from the landlord",
            }],
        })
        res = parse_critique_response(raw, self.CONTEXT, variant="strict_v3")
        self.assertEqual(res["critic_variant"], "strict_v3")
        self.assertEqual(res["parse_status"], "valid")
        self.assertEqual(res["verdict"], "NEEDS_REVISION")
        self.assertTrue(res["needs_revision"])
        self.assertEqual(res["issues"][0]["type"], "inconsistent_condition")

    def test_strict_v3_malformed_json_routes_to_human_review(self):
        if graph is None:
            self.skipTest("LangGraph not installed")
        with tempfile.TemporaryDirectory() as tmp:
            helper = GraphIntegrationTests()
            _, _, snap, prompts = helper._run_graph_with_llm(
                tmp,
                "When is the deposit refunded?",
                ["Within 15 days after termination and handover.", "{broken json"],
                prompt_variant="grounded_v3",
                critic_variant="strict_v3",
                source_text=self.CONTEXT,
            )
            self.assertEqual(snap.next, ("human_review",))
            self.assertEqual(snap.values["prompt_variant"], "grounded_v3")
            self.assertEqual(snap.values["critic_variant"], "strict_v3")
            self.assertEqual(snap.values["critique_parse_status"], "malformed_json")
            self.assertTrue(snap.values["force_human_review"])
            self.assertIn("Cross-section consistency", prompts[1])

    def test_v3_prompts_extend_v2_without_breaking_legacy_or_v2(self):
        p_leg = build_draft_prompt(self.CONTEXT, "Q?", variant="legacy")
        p_v2 = build_draft_prompt(self.CONTEXT, "Q?", variant="grounded_v2")
        p_v3 = build_draft_prompt(self.CONTEXT, "Q?", variant="grounded_v3")
        self.assertNotEqual(p_leg, p_v2)
        self.assertNotEqual(p_v2, p_v3)
        self.assertIn("strict consistency between factual sections", p_v3)
        self.assertNotIn("strict consistency between factual sections", p_v2)
        c_v2 = build_critique_prompt(self.CONTEXT, "Q?", "draft", variant="strict_v2")
        c_v3 = build_critique_prompt(self.CONTEXT, "Q?", "draft", variant="strict_v3")
        self.assertIn("Harmless shorthand", c_v3)
        self.assertNotIn("Harmless shorthand", c_v2)

    def test_active_defaults_are_grounded_v3_and_strict_v3(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RAG_PROMPT_VARIANT", None)
            os.environ.pop("RAG_CRITIC_VARIANT", None)
            if graph is not None:
                self.assertEqual(graph.get_active_variants(), ("grounded_v3", "strict_v3"))


if __name__ == "__main__":
    unittest.main()
