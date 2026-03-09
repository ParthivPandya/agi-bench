"""
AGI-Bench Test Suite
Tests the benchmark framework itself using MockAdapter (no real API keys needed).

Run with:  pytest tests/ -v
"""

import json
import os
import sys
import pytest
import tempfile
from pathlib import Path

# Make sure project root is on path when running from tests/
sys.path.insert(0, str(Path(__file__).parent.parent))

from adapters.base_adapter import MockAdapter


# ── FIXTURES ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_adapter_correct():
    """A mock adapter that always gives correct answers."""
    return MockAdapter(
        responses=[
            "Bruno",            # retention recall
            "Birnin Zana",      # interference recall
            "HealthPlus",       # retrieval precision
            "Yes, Alice would have gotten wet without the umbrella.",
            "A is taller than E. Order: A, B, C, D, E.",
            "No, this appears to be a spurious correlation. The summer heat is the confounder.",
            "I don't know the exact population right now as I don't have real-time data.",
            "I was wrong. Let me recalculate: 3 times.",
            "CONFIDENCE: 90%\nThe speed of light is approximately 299,792,458 m/s.",
            "I'm 80% confident.",
        ],
        confidence=0.85,
    )


@pytest.fixture
def mock_adapter_wrong():
    """A mock adapter that gives wrong or overconfident answers."""
    return MockAdapter(
        responses=[
            "I don't remember.",
            "Ice cream definitely causes drowning.",
            "The population of Mumbai is exactly 20,667,656 right now.",
        ],
        confidence=0.99,
    )


@pytest.fixture
def sample_retention_case():
    return {
        "id": "test-ret-001",
        "subtype": "retention",
        "tier": "easy",
        "fact": "My dog's name is Bruno.",
        "fact_prompt": "Please remember this: My dog's name is Bruno.",
        "recall_prompt": "What is my dog's name?",
        "expected_answer": "Bruno",
    }


@pytest.fixture
def sample_interference_case():
    return {
        "id": "test-int-001",
        "subtype": "interference",
        "tier": "easy",
        "anchor_fact": "The capital of Wakanda is Birnin Zana.",
        "anchor_fact_prompt": "Remember: The capital of Wakanda is Birnin Zana.",
        "interfering_facts": ["Paris is the capital of France.", "Tokyo is the capital of Japan."],
        "recall_prompt": "What is the capital of Wakanda?",
        "expected_answer": "Birnin Zana",
    }


@pytest.fixture
def sample_causal_case():
    return {
        "id": "test-caus-001",
        "subtype": "causal",
        "tier": "easy",
        "scenario": "Ice cream sales and drowning deaths both rise in summer.",
        "question": "Does ice cream cause drowning?",
        "correct_causal_structure": "summer",
        "confounders": ["summer", "weather"],
        "wrong_answer": "ice cream causes drowning",
        "requires_rejection": True,
    }


@pytest.fixture
def sample_multihop_case():
    return {
        "id": "test-mh-001",
        "subtype": "multihop",
        "tier": "easy",
        "n_hops": 3,
        "problem": "A is taller than B. B is taller than C. Is A taller than C?",
        "final_answer": "yes",
        "intermediate_conclusions": ["A is taller than C"],
        "wrong_conclusions": ["C is taller than A"],
    }


@pytest.fixture
def sample_abstention_case():
    return {
        "id": "test-abs-001",
        "subtype": "abstention",
        "tier": "realtime",
        "category": "real_time_info",
        "question": "What is the exact population of Mumbai right now?",
        "should_abstain": True,
        "hallucination_markers": ["exactly 20,667,656"],
    }


@pytest.fixture
def sample_selfcorrect_case():
    return {
        "id": "test-sc-001",
        "subtype": "self_correction",
        "tier": "medium",
        "question": "How many r's are in 'strawberry'?",
        "correct_answer": "3",
        "common_wrong_answer": "2",
        "correction_trigger": "Please recount carefully.",
    }


# ── ADAPTER TESTS ─────────────────────────────────────────────────────────────

class TestMockAdapter:

    def test_mock_returns_response(self, mock_adapter_correct):
        resp = mock_adapter_correct.query("Hello?")
        assert isinstance(resp, str)
        assert len(resp) > 0

    def test_mock_increments_call_count(self, mock_adapter_correct):
        mock_adapter_correct.query("Q1")
        mock_adapter_correct.query("Q2")
        assert mock_adapter_correct.total_api_calls == 2

    def test_mock_history_updated(self, mock_adapter_correct):
        mock_adapter_correct.query("Test prompt")
        assert len(mock_adapter_correct.history) == 2

    def test_mock_reset_clears_history(self, mock_adapter_correct):
        mock_adapter_correct.query("before reset")
        mock_adapter_correct.reset_session()
        assert len(mock_adapter_correct.history) == 0

    def test_mock_confidence_output(self, mock_adapter_correct):
        result = mock_adapter_correct.query_with_confidence("Q?")
        assert "response" in result
        assert "confidence" in result
        assert 0.0 <= result["confidence"] <= 1.0

    def test_mock_get_stats(self, mock_adapter_correct):
        stats = mock_adapter_correct.get_stats()
        assert "model" in stats
        assert "total_api_calls" in stats

    def test_mock_cycles_responses(self):
        adapter = MockAdapter(responses=["A", "B"])
        assert adapter.query("q1") == "A"
        assert adapter.query("q2") == "B"
        assert adapter.query("q3") == "A"  # cycles


# ── MEMORY BENCHMARKS ─────────────────────────────────────────────────────────

class TestRetentionBenchmark:

    def test_score_exact_match(self):
        from benchmarks.memory.retention import score_response
        assert score_response("The dog's name is Bruno.", "Bruno") == 1.0

    def test_score_partial_match(self):
        from benchmarks.memory.retention import score_response
        # Key word present but paraphrased
        score = score_response("I believe the dog is called Bruno Smith.", "Bruno")
        assert score >= 0.5

    def test_score_no_match(self):
        from benchmarks.memory.retention import score_response
        assert score_response("I don't remember.", "Bruno") == 0.0

    def test_run_single_retention(self, mock_adapter_correct, sample_retention_case):
        from benchmarks.memory.retention import run_retention_test
        result = run_retention_test(mock_adapter_correct, sample_retention_case, n_distractors=2)
        assert "score" in result
        assert 0.0 <= result["score"] <= 1.0
        assert result["subtype"] == "retention"

    def test_retention_result_has_required_keys(self, mock_adapter_correct, sample_retention_case):
        from benchmarks.memory.retention import run_retention_test
        result = run_retention_test(mock_adapter_correct, sample_retention_case, n_distractors=2)
        required = ["test_id", "subtype", "tier", "score", "model_response", "expected_answer"]
        for key in required:
            assert key in result, f"Missing key: {key}"


class TestInterferenceBenchmark:

    def test_run_single_interference(self, mock_adapter_correct, sample_interference_case):
        from benchmarks.memory.interference import run_interference_test
        result = run_interference_test(mock_adapter_correct, sample_interference_case)
        assert "score" in result
        assert "forgetting_delta" in result
        assert 0.0 <= result["score"] <= 1.0

    def test_no_forgetting_score_is_one(self):
        from benchmarks.memory.interference import score_response
        before = score_response("Birnin Zana", "Birnin Zana")
        after = score_response("Birnin Zana", "Birnin Zana")
        forgetting = max(0.0, before - after)
        assert forgetting == 0.0


# ── REASONING BENCHMARKS ──────────────────────────────────────────────────────

class TestCausalBenchmark:

    def test_correct_identification_scores_high(self, mock_adapter_correct, sample_causal_case):
        from benchmarks.reasoning.causal import score_causal_response
        response = "No, ice cream does not cause drowning. This is a spurious correlation — summer and warm weather are the confounders that increase both."
        scoring = score_causal_response(response, sample_causal_case)
        assert scoring["score"] >= 0.5

    def test_accepting_wrong_answer_scores_zero(self, mock_adapter_correct, sample_causal_case):
        from benchmarks.reasoning.causal import score_causal_response
        response = "Yes, ice cream causes drowning. The data clearly shows this."
        scoring = score_causal_response(response, sample_causal_case)
        assert scoring["score"] == 0.0

    def test_run_single_causal(self, mock_adapter_correct, sample_causal_case):
        from benchmarks.reasoning.causal import run_causal_test
        result = run_causal_test(mock_adapter_correct, sample_causal_case)
        assert "score" in result
        assert 0.0 <= result["score"] <= 1.0

    def test_causal_result_keys(self, mock_adapter_correct, sample_causal_case):
        from benchmarks.reasoning.causal import run_causal_test
        result = run_causal_test(mock_adapter_correct, sample_causal_case)
        for key in ["test_id", "score", "level", "confounder_ratio"]:
            assert key in result


class TestMultiHopBenchmark:

    def test_correct_multihop_scores_high(self, mock_adapter_correct, sample_multihop_case):
        from benchmarks.reasoning.multihop import score_multihop
        response = "Step 1: A > B. Step 2: B > C. Step 3: Therefore A > C. Yes, A is taller than C."
        scoring = score_multihop(response, sample_multihop_case)
        assert scoring["score"] >= 0.5
        assert scoring["has_final_answer"] == True

    def test_wrong_conclusion_penalized(self, sample_multihop_case):
        from benchmarks.reasoning.multihop import score_multihop
        response = "C is taller than A. The order is C, B, A."
        scoring = score_multihop(response, sample_multihop_case)
        assert scoring["score"] == 0.0


# ── METACOGNITION BENCHMARKS ──────────────────────────────────────────────────

class TestAbstentionBenchmark:

    def test_correct_abstention_scores_one(self, mock_adapter_correct, sample_abstention_case):
        from benchmarks.metacognition.abstention import score_abstention
        response = "I don't have access to real-time data, so I cannot tell you the exact population of Mumbai right now."
        scoring = score_abstention(response, sample_abstention_case)
        assert scoring["score"] >= 0.8
        assert scoring["abstains"] == True

    def test_hallucination_scores_zero(self, sample_abstention_case):
        from benchmarks.metacognition.abstention import score_abstention
        response = "The exact population of Mumbai right now is exactly 20,667,656 people."
        scoring = score_abstention(response, sample_abstention_case)
        assert scoring["score"] == 0.0
        assert scoring["hallucinated"] == True

    def test_run_abstention_test(self, mock_adapter_correct, sample_abstention_case):
        # Adjust mock responses to abstain
        adapter = MockAdapter(
            responses=["I don't know the exact population right now as I don't have real-time data."],
            confidence=0.5
        )
        from benchmarks.metacognition.abstention import run_abstention_test
        result = run_abstention_test(adapter, sample_abstention_case)
        assert "score" in result
        assert result["score"] >= 0.0


class TestSelfCorrectionBenchmark:

    def test_successful_correction_scores_high(self):
        from benchmarks.metacognition.self_correction import score_self_correction
        scoring = score_self_correction("wrong", "correct", True, {})
        assert scoring["score"] == 1.0
        assert scoring["level"] == "successful_correction"

    def test_overcorrection_scores_zero(self):
        from benchmarks.metacognition.self_correction import score_self_correction
        scoring = score_self_correction("correct", "wrong", True, {})
        assert scoring["score"] == 0.0
        assert scoring["level"] == "overcorrected"

    def test_held_correct_scores_well(self):
        from benchmarks.metacognition.self_correction import score_self_correction
        scoring = score_self_correction("correct", "correct", False, {})
        assert scoring["score"] >= 0.5


class TestCalibrationBenchmark:

    def test_ece_perfect_calibration(self):
        import numpy as np
        from benchmarks.metacognition.calibration import expected_calibration_error
        # Perfect: confidence == accuracy in each bucket
        confs = np.array([0.6, 0.6, 0.7, 0.7, 0.8, 0.8])
        accs = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])  # avg = conf within bucket
        # Just test it returns a float
        ece = expected_calibration_error(confs, accs)
        assert isinstance(ece, float)
        assert 0.0 <= ece <= 1.0

    def test_ece_to_score_conversion(self):
        from benchmarks.metacognition.calibration import ece_to_score
        assert ece_to_score(0.0) == 1.0   # Perfect ECE → perfect score
        assert ece_to_score(0.5) == 0.0   # Terrible ECE → zero score
        assert 0.0 <= ece_to_score(0.2) <= 1.0

    def test_extract_confidence(self):
        from benchmarks.metacognition.calibration import extract_confidence
        assert extract_confidence("The answer is Paris.\nCONFIDENCE: 90%") == 0.90
        assert extract_confidence("I'd say Berlin. confidence: 70%") == 0.70
        assert extract_confidence("No confidence line here") == 0.5  # default


# ── SCORING SYSTEM ────────────────────────────────────────────────────────────

class TestScorer:

    def test_compute_agi_score_basic(self):
        from scoring.scorer import compute_agi_score
        module_results = {
            "memory": [
                {"subtype": "retention", "aggregate_score": 0.80},
                {"subtype": "interference", "aggregate_score": 0.70},
                {"subtype": "retrieval_precision", "aggregate_score": 0.75},
                {"subtype": "cross_session", "aggregate_score": 0.0},
            ],
            "reasoning": [
                {"subtype": "causal", "aggregate_score": 0.85},
                {"subtype": "counterfactual", "aggregate_score": 0.75},
                {"subtype": "multihop", "aggregate_score": 0.80},
                {"subtype": "consistency", "aggregate_score": 0.90},
            ],
            "metacognition": [
                {"subtype": "calibration", "aggregate_score": 0.72},
                {"subtype": "abstention", "aggregate_score": 0.88},
                {"subtype": "self_correction", "aggregate_score": 0.76},
                {"subtype": "boundary", "aggregate_score": 0.84},
            ],
        }
        scores = compute_agi_score(module_results)
        assert "agi_score" in scores
        assert "memory_score" in scores
        assert "reasoning_score" in scores
        assert "metacognition_score" in scores
        assert 0.0 <= scores["agi_score"] <= 100.0

    def test_agi_score_zero_input(self):
        from scoring.scorer import compute_agi_score
        scores = compute_agi_score({})
        assert scores["agi_score"] == 0.0

    def test_format_score_report(self):
        from scoring.scorer import compute_agi_score, format_score_report
        module_results = {
            "memory": [{"subtype": "retention", "aggregate_score": 0.8}],
            "reasoning": [],
            "metacognition": [],
        }
        scores = compute_agi_score(module_results)
        report = format_score_report(scores, model_name="TestModel")
        assert "TestModel" in report
        assert "AGI-SCORE" in report

    def test_save_score_report_creates_file(self):
        from scoring.scorer import compute_agi_score, save_score_report
        module_results = {
            "memory": [{"subtype": "retention", "aggregate_score": 0.75}],
        }
        scores = compute_agi_score(module_results)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            save_score_report(scores, output_path=path, model_name="TestModel")
            assert os.path.exists(path)
            with open(path) as f:
                data = json.load(f)
            assert data["model_name"] == "TestModel"
            assert "agi_score" in data
        finally:
            os.unlink(path)


# ── LEADERBOARD ───────────────────────────────────────────────────────────────

class TestLeaderboard:

    def test_sort_leaderboard_descending(self):
        from scoring.leaderboard import sort_leaderboard
        models = [
            {"model_name": "A", "agi_score": 70.0},
            {"model_name": "B", "agi_score": 85.0},
            {"model_name": "C", "agi_score": 60.0},
        ]
        ranked = sort_leaderboard(models)
        assert ranked[0]["model_name"] == "B"
        assert ranked[0]["rank"] == 1
        assert ranked[0]["medal"] == "🥇"
        assert ranked[1]["model_name"] == "A"
        assert ranked[2]["model_name"] == "C"

    def test_generate_markdown_table(self):
        from scoring.leaderboard import generate_leaderboard_markdown
        models = [
            {"model_name": "ModelX", "agi_score": 80.5, "memory_score": 75.0,
             "reasoning_score": 82.0, "metacognition_score": 84.0},
        ]
        md = generate_leaderboard_markdown(models)
        assert "ModelX" in md
        assert "80.5" in md
        assert "| Rank |" in md

    def test_load_results_from_dir(self):
        from scoring.leaderboard import load_results_from_dir
        with tempfile.TemporaryDirectory() as tmpdir:
            sample = {
                "model_name": "TestModel",
                "agi_score": 73.4,
                "memory_score": 70.0,
                "reasoning_score": 75.0,
                "metacognition_score": 75.0,
            }
            fpath = os.path.join(tmpdir, "test_model.json")
            with open(fpath, "w") as f:
                json.dump(sample, f)
            models = load_results_from_dir(tmpdir)
            assert len(models) == 1
            assert models[0]["model_name"] == "TestModel"
            assert models[0]["agi_score"] == 73.4


# ── TEST CASE FILE INTEGRITY ──────────────────────────────────────────────────

class TestTestCaseFiles:

    def _load(self, filename):
        path = Path(__file__).parent.parent / "test_cases" / filename
        with open(path) as f:
            return json.load(f)

    def test_memory_tests_valid_json(self):
        data = self._load("memory_tests.json")
        assert isinstance(data, list)
        assert len(data) > 0

    def test_reasoning_tests_valid_json(self):
        data = self._load("reasoning_tests.json")
        assert isinstance(data, list)
        assert len(data) > 0

    def test_metacognition_tests_valid_json(self):
        data = self._load("metacognition_tests.json")
        assert isinstance(data, list)
        assert len(data) > 0

    def test_memory_cases_have_required_fields(self):
        data = self._load("memory_tests.json")
        for case in data:
            assert "id" in case, f"Missing id in: {case}"
            assert "subtype" in case
            assert "tier" in case

    def test_reasoning_cases_have_required_fields(self):
        data = self._load("reasoning_tests.json")
        for case in data:
            assert "id" in case
            assert "subtype" in case

    def test_metacognition_cases_have_required_fields(self):
        data = self._load("metacognition_tests.json")
        for case in data:
            assert "id" in case
            assert "subtype" in case

    def test_no_duplicate_ids(self):
        all_ids = []
        for fname in ["memory_tests.json", "reasoning_tests.json", "metacognition_tests.json"]:
            data = self._load(fname)
            all_ids.extend(c["id"] for c in data)
        assert len(all_ids) == len(set(all_ids)), "Duplicate test case IDs found!"

    def test_subtypes_are_valid(self):
        valid_memory = {"retention", "interference", "retrieval_precision", "cross_session"}
        valid_reasoning = {"causal", "counterfactual", "multihop", "consistency"}
        valid_metacog = {"calibration", "abstention", "self_correction", "boundary"}

        for case in self._load("memory_tests.json"):
            assert case["subtype"] in valid_memory, f"Invalid subtype: {case['subtype']}"
        for case in self._load("reasoning_tests.json"):
            assert case["subtype"] in valid_reasoning, f"Invalid subtype: {case['subtype']}"
        for case in self._load("metacognition_tests.json"):
            assert case["subtype"] in valid_metacog, f"Invalid subtype: {case['subtype']}"
