import unittest

from cgp.confidence import gate, heuristic_level, lexical_overlap, parse_confidence
from cgp.domains import build_prompts
from cgp.pipeline import orchestrator, parse_answer, parse_context_needed
from cgp.retriever import TextCorpusRetriever


class FakeRetriever:
    def __init__(self, mapping):
        self.mapping = mapping
        self.calls = []

    def retrieve(self, query):
        self.calls.append(query)
        return self.mapping.get(query, "")


class RecordingLLM:
    """Returns canned responses in order and records the system prompts it saw."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.system_prompts = []

    def __call__(self, system, user):
        self.system_prompts.append(system)
        return self.responses.pop(0)


class TestConfidenceParsing(unittest.TestCase):
    def test_template_echo_is_not_returned(self):
        # The failure this guards: a model echoing "[high|medium|low]" verbatim.
        level = parse_confidence("CONFIDENCE: [high|medium|low]\nREASONS:\n- insufficient context")
        self.assertIn(level, ("high", "medium", "low"))
        self.assertNotIn("|", level)

    def test_clean_marker(self):
        self.assertEqual(parse_confidence("CONFIDENCE: [high]\nREASONS:\n- enough"), "high")

    def test_bare_marker(self):
        self.assertEqual(parse_confidence("CONFIDENCE: low"), "low")

    def test_missing_marker_falls_back_to_heuristic(self):
        self.assertEqual(heuristic_level("The context does not contain the answer."), "low")

    def test_empty_is_low(self):
        self.assertEqual(parse_confidence(""), "low")


class TestGate(unittest.TestCase):
    def test_high_demoted_when_corpus_has_no_overlap(self):
        self.assertEqual(gate("high", 0.0), "medium")

    def test_high_kept_when_overlap_sufficient(self):
        self.assertEqual(gate("high", 0.8), "high")

    def test_low_is_promoted_only_on_strong_overlap(self):
        self.assertEqual(gate("low", 0.9), "medium")
        self.assertEqual(gate("low", 0.3), "low")

    def test_overlap_is_a_fraction(self):
        self.assertAlmostEqual(lexical_overlap("sparse inference hardware", "sparse inference"), 2 / 3)

    def test_overlap_matches_word_forms(self):
        # "roll"/"back" must reach "rollback", "deploy" must reach "deployment".
        self.assertGreater(lexical_overlap("roll back the deploy", "the rollback procedure for deployment"), 0.5)

    def test_overlap_does_not_match_unrelated_stems(self):
        # "sparse" and "spark" share four characters but are different words.
        self.assertEqual(lexical_overlap("sparse inference", "spark plugs"), 0.0)


class TestParsing(unittest.TestCase):
    def test_context_needed(self):
        raw = "CONTEXT_NEEDED:\n- sparse inference benchmarks\n- consumer GPU memory limits\n"
        self.assertEqual(parse_context_needed(raw),
                         ["sparse inference benchmarks", "consumer GPU memory limits"])

    def test_answer_sections(self):
        raw = ("ANSWER:\nSparse models can run on consumer hardware.\n\n"
               "LIMITATIONS:\n- no benchmark for the 70B class\n\n"
               "RECOMMENDATIONS:\n- measure decode speed on the target machine\n")
        answer, limitations, recommendations = parse_answer(raw)
        self.assertIn("consumer hardware", answer)
        self.assertEqual(limitations, ["no benchmark for the 70B class"])
        self.assertEqual(recommendations, ["measure decode speed on the target machine"])

    def test_unstructured_answer_is_still_returned(self):
        answer, limitations, recommendations = parse_answer("Just prose, no markers.")
        self.assertEqual(answer, "Just prose, no markers.")
        self.assertEqual(limitations, [])
        self.assertEqual(recommendations, [])


class TestOrchestrator(unittest.TestCase):
    def test_high_confidence_skips_phase_two(self):
        retriever = FakeRetriever({"sparse inference hardware": "sparse inference hardware benchmark"})
        llm = RecordingLLM([
            "CONFIDENCE: [high]\nREASONS:\n- the corpus covers it",
            "ANSWER:\nIt is viable.\n\nLIMITATIONS:\n- none\n\nRECOMMENDATIONS:\n- none",
        ])
        run = orchestrator("sparse inference hardware", retriever, llm)
        self.assertEqual(run.confidence, "high")
        self.assertEqual(run.context_requests, [])
        # phase 2 never ran: only phase 1 and phase 3 calls happened
        self.assertEqual(len(llm.system_prompts), 2)
        self.assertEqual(retriever.calls, ["sparse inference hardware"])

    def test_low_confidence_triggers_gap_retrieval(self):
        retriever = FakeRetriever({
            "unrelated question": "",
            "the actual topic": "the actual topic is documented here",
        })
        llm = RecordingLLM([
            "CONFIDENCE: [low]\nREASONS:\n- the context does not contain the answer",
            "CONTEXT_NEEDED:\n- the actual topic",
            "ANSWER:\nHere it is.\n\nLIMITATIONS:\n- thin\n\nRECOMMENDATIONS:\n- none",
        ])
        run = orchestrator("unrelated question", retriever, llm)
        self.assertEqual(run.confidence, "low")
        self.assertEqual(run.context_requests, ["the actual topic"])
        self.assertIn("the actual topic", retriever.calls)

    def test_low_confidence_abstains_without_generating(self):
        # The guarantee: at "low" the pipeline never asks for an answer.
        retriever = FakeRetriever({"unrelated question": ""})
        llm = RecordingLLM([
            "CONFIDENCE: [low]\nREASONS:\n- no context was retrieved\n- the corpus is silent on this",
            "CONTEXT_NEEDED:\n- the actual topic",
        ])
        run = orchestrator("unrelated question", retriever, llm)
        self.assertTrue(run.abstained)
        self.assertIn("Abstained", run.answer)
        # exactly phase 1 + phase 2; a third call would have raised IndexError
        self.assertEqual(len(llm.system_prompts), 2)
        self.assertIn("no context was retrieved", run.limitations)
        # the "REASONS:" section header is a marker, not a limitation
        self.assertFalse(any(item.lower().startswith("reasons") for item in run.limitations))
        self.assertEqual(run.recommendations, ["the actual topic"])
        self.assertIs(run.to_dict()["abstained"], True)

    def test_medium_confidence_still_answers(self):
        retriever = FakeRetriever({"sparse inference hardware": "sparse inference hardware benchmark notes"})
        llm = RecordingLLM([
            "CONFIDENCE: [medium]\nREASONS:\n- partly covered",
            "CONTEXT_NEEDED:\n- decode speed numbers",
            "ANSWER:\nViable.\n\nLIMITATIONS:\n- thin\n\nRECOMMENDATIONS:\n- benchmark",
        ])
        run = orchestrator("sparse inference hardware", retriever, llm)
        self.assertFalse(run.abstained)
        self.assertEqual(len(llm.system_prompts), 3)
        self.assertIn("Viable", run.answer)

    def test_phase_two_rescue_promotes_and_answers(self):
        # Phase 1 saw nothing; Phase 2 fetched material that covers the query.
        retriever = FakeRetriever({
            "sparse inference hardware": "",
            "sparse inference benchmarks": "sparse inference hardware benchmarks on 128GB unified memory",
        })
        llm = RecordingLLM([
            "CONFIDENCE: [low]\nREASONS:\n- nothing was retrieved",
            "CONTEXT_NEEDED:\n- sparse inference benchmarks",
            "ANSWER:\nIt is viable.\n\nLIMITATIONS:\n- none\n\nRECOMMENDATIONS:\n- none",
        ])
        run = orchestrator("sparse inference hardware", retriever, llm)
        self.assertFalse(run.abstained)
        self.assertEqual(run.confidence, "medium")
        self.assertEqual(len(llm.system_prompts), 3)
        self.assertGreater(run.overlap, 0.6)

    def test_domain_prompts_are_actually_used(self):
        # The defect this guards: building domain prompts then calling a hardcoded set.
        retriever = FakeRetriever({"x": "code and tests"})
        llm = RecordingLLM([
            "CONFIDENCE: [high]\nREASONS:\n- covered",
            "ANSWER:\nok\n\nLIMITATIONS:\n- none\n\nRECOMMENDATIONS:\n- none",
        ])
        orchestrator("x", retriever, llm, domain="code_review")
        self.assertIn("reviewer", llm.system_prompts[0])
        self.assertNotIn("research analyst", llm.system_prompts[0])

        llm2 = RecordingLLM([
            "CONFIDENCE: [high]\nREASONS:\n- covered",
            "ANSWER:\nok\n\nLIMITATIONS:\n- none\n\nRECOMMENDATIONS:\n- none",
        ])
        orchestrator("x", retriever, llm2, domain="research")
        self.assertIn("research analyst", llm2.system_prompts[0])

    def test_every_domain_builds_three_prompts(self):
        for domain in ("research", "code_review", "debugging", "system_ops", "content_creation"):
            prompts = build_prompts(domain)
            self.assertEqual(set(prompts), {"phase1", "phase2", "phase3"})
            for text in prompts.values():
                self.assertGreater(len(text), 100)


class TestRetriever(unittest.TestCase):
    def test_retrieves_matching_document(self):
        import tempfile, pathlib
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "a.md").write_text("Sparse inference on consumer hardware is viable.")
            (root / "b.md").write_text("Unrelated material about gardening.")
            retriever = TextCorpusRetriever(root)
            chunk = retriever.retrieve("sparse inference hardware")
            self.assertIn("Sparse inference", chunk)
            self.assertNotIn("gardening", chunk)

    def test_no_match_returns_empty(self):
        import tempfile, pathlib
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "a.md").write_text("gardening notes")
            retriever = TextCorpusRetriever(root)
            self.assertEqual(retriever.retrieve("quantum chromodynamics"), "")

    def test_word_form_match_retrieves_document(self):
        # "roll back" must find a document that only says "rollback".
        import tempfile, pathlib
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "rb.md").write_text("The rollback command runs against the previous snapshot.")
            retriever = TextCorpusRetriever(root)
            self.assertIn("rollback", retriever.retrieve("how do I roll back"))


if __name__ == "__main__":
    unittest.main()
