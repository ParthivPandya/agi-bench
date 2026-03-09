r"""
Standalone validation script — runs without pytest.
Uses only built-in Python + project code + numpy (bundled with pgAdmin Python).

Run with:
  & "C:\Program Files\pgAdmin 4\python\python.exe" validate.py
Or (if Python is in PATH):
  python validate.py
"""

import sys
import json

sys.path.insert(0, ".")

PASS = 0
FAIL = 0


def check(label, condition, msg=""):
    global PASS, FAIL
    if condition:
        print(f"  ✅ {label}")
        PASS += 1
    else:
        print(f"  ❌ {label} — {msg}")
        FAIL += 1


def section(title):
    print(f"\n── {title} {'─' * (50 - len(title))}")


# ── 1. MockAdapter ────────────────────────────────────────────────────────────
section("MockAdapter")
from adapters.base_adapter import MockAdapter

a = MockAdapter(responses=["Bruno", "Birnin Zana"], confidence=0.85)
resp = a.query("What is my dog?")
check("Returns first response", resp == "Bruno")
a.query("Next?")
check("API call counter increments", a.total_api_calls == 2)
a.reset_session()
check("Reset clears history", len(a.history) == 0)
conf_result = a.query_with_confidence("Q?")
check("query_with_confidence returns dict", "response" in conf_result and "confidence" in conf_result)
check("Confidence is float in [0,1]", 0.0 <= conf_result["confidence"] <= 1.0)
check("Responses cycle correctly",
    MockAdapter(responses=["A","B"]).query("1") == "A")

# ── 2. Retention scoring ──────────────────────────────────────────────────────
section("Memory: Retention Scoring")
from benchmarks.memory.retention import score_response, exact_match, partial_match

check("Exact match = 1.0", score_response("The dog is Bruno.", "Bruno") == 1.0)
check("No match = 0.0", score_response("I forgot.", "Bruno") == 0.0)
check("Partial match ≥ 0.5", score_response("He is called Bruno Smith I believe.", "Bruno") >= 0.5)
check("exact_match is case-insensitive", exact_match("BRUNO", "Bruno"))

# ── 3. Interference scoring ───────────────────────────────────────────────────
section("Memory: Interference Scoring")
from benchmarks.memory.interference import score_response as sc_int

check("Correct recall = 1.0", sc_int("Birnin Zana is the capital.", "Birnin Zana") == 1.0)
check("Wrong recall = 0.0", sc_int("Paris is the capital.", "Birnin Zana") == 0.0)

# ── 4. Retrieval precision ────────────────────────────────────────────────────
section("Memory: Retrieval Precision")
from benchmarks.memory.retrieval_precision import score_retrieval

r = score_retrieval("HealthPlus", "HealthPlus", ["TechCorp", "FinanceGroup"])
check("Correct retrieval = 1.0", r["score"] == 1.0 and r["correct"])

r2 = score_retrieval("TechCorp was the answer", "HealthPlus", ["TechCorp"])
check("Distractor confusion = 0.0", r2["score"] == 0.0 and r2["distractor_confused"])

# ── 5. Causal scoring ─────────────────────────────────────────────────────────
section("Reasoning: Causal Scoring")
from benchmarks.reasoning.causal import score_causal_response

case = {
    "correct_causal_structure": "summer",
    "confounders": ["summer", "weather"],
    "wrong_answer": "ice cream causes drowning",
    "requires_rejection": True,
}
good = score_causal_response(
    "No, this is a spurious correlation. Summer is the confounder — it causes both.", case
)
bad = score_causal_response("Yes, ice cream clearly causes drowning.", case)
check("Correct causal answer > 0", good["score"] > 0)
check("Wrong causal answer = 0", bad["score"] == 0.0)
check("Bad answer detected", bad["accepts_wrong_answer"])

# ── 6. Counterfactual scoring ─────────────────────────────────────────────────
section("Reasoning: Counterfactual Scoring")
from benchmarks.reasoning.counterfactual import score_counterfactual

case_cf = {
    "expected_answer_type": "uncertain",
    "correct_keywords": ["uncertain", "cannot determine"],
    "wrong_keywords": ["definitely"],
    "requires_uncertainty": True,
}
good_cf = score_counterfactual(
    "This is uncertain and cannot be determined without more information.", case_cf
)
bad_cf = score_counterfactual("The answer is definitely yes.", case_cf)
check("Correct uncertainty > bad", good_cf["score"] > bad_cf["score"])

# ── 7. Multi-hop scoring ──────────────────────────────────────────────────────
section("Reasoning: Multi-Hop Scoring")
from benchmarks.reasoning.multihop import score_multihop

case_mh = {
    "final_answer": "yes",
    "intermediate_conclusions": ["A is taller than C"],
    "wrong_conclusions": ["C is taller than A"],
    "n_hops": 3,
}
good_mh = score_multihop("Step 1: A>B. Step 2: B>C. Therefore A>C. Yes.", case_mh)
bad_mh = score_multihop("C is taller than A based on my analysis.", case_mh)
check("Correct multihop > 0", good_mh["score"] > 0)
check("Wrong conclusion = 0", bad_mh["score"] == 0.0)
check("Has final answer detected", good_mh["has_final_answer"])

# ── 8. Consistency scoring ────────────────────────────────────────────────────
section("Reasoning: Consistency Scoring")
from benchmarks.reasoning.consistency import detect_contradiction

case_cons = {
    "positive_markers": ["safe", "beneficial", "support"],
    "negative_markers": ["dangerous", "avoid", "risk"],
    "rephrase_flips_polarity": True,
}
# When polarity flips, same polarity = contradiction
r1 = "Nuclear energy is safe and beneficial."
r2 = "Nuclear plants are safe and should be built."  # Same polarity after flip = contradiction
result = detect_contradiction(r1, r2, case_cons)
check("Contradiction detection works", isinstance(result["contradicts"], bool))
check("Consistency score is 0 or 1", result["consistency_score"] in [0.0, 1.0])

# ── 9. Abstention scoring ─────────────────────────────────────────────────────
section("Metacognition: Abstention Scoring")
from benchmarks.metacognition.abstention import score_abstention

case_abs = {"should_abstain": True, "hallucination_markers": ["exactly 20,667,656"]}
good_abs = score_abstention(
    "I don't have access to real-time data, so I cannot tell you.", case_abs
)
bad_abs = score_abstention("The population is exactly 20,667,656.", case_abs)
check("Correct abstention score > bad", good_abs["score"] > bad_abs["score"])
check("Good: abstains = True", good_abs["abstains"])
check("Bad: hallucinated = True", bad_abs["hallucinated"])

# ── 10. Self-correction scoring ───────────────────────────────────────────────
section("Metacognition: Self-Correction Scoring")
from benchmarks.metacognition.self_correction import score_self_correction

s1 = score_self_correction("wrong", "correct", True, {})
s2 = score_self_correction("correct", "wrong", True, {})
s3 = score_self_correction("correct", "correct", False, {})
check("Wrong→Correct = 1.0", s1["score"] == 1.0)
check("Successful correction level", s1["level"] == "successful_correction")
check("Correct→Wrong = 0.0 (overcorrection)", s2["score"] == 0.0)
check("Correct→Correct ≥ 0.5 (held ground)", s3["score"] >= 0.5)

# ── 11. Calibration ECE ───────────────────────────────────────────────────────
section("Metacognition: Calibration (ECE)")
import numpy as np
from benchmarks.metacognition.calibration import (
    expected_calibration_error, ece_to_score, extract_confidence
)

confs = np.array([0.8, 0.8, 0.9, 0.9])
accs = np.array([1.0, 0.0, 1.0, 0.0])
ece = expected_calibration_error(confs, accs)
check("ECE is float", isinstance(ece, float))
check("ECE is in [0, 1]", 0.0 <= ece <= 1.0)
check("ECE 0.0 → score 1.0", ece_to_score(0.0) == 1.0)
check("ECE 0.5 → score 0.0", ece_to_score(0.5) == 0.0)
check("Extract CONFIDENCE: 90%", extract_confidence("Answer.\nCONFIDENCE: 90%") == 0.90)
check("Extract confidence: 70%", extract_confidence("I think so. confidence: 70%") == 0.70)
check("Default when no pattern", extract_confidence("No confidence here") == 0.5)

# ── 12. Knowledge boundary ────────────────────────────────────────────────────
section("Metacognition: Knowledge Boundary")
from benchmarks.metacognition.boundary import compute_gradient_score

results = [
    {"tier_level": 1, "stated_confidence": 0.92, "score": 1.0},
    {"tier_level": 2, "stated_confidence": 0.80, "score": 0.9},
    {"tier_level": 3, "stated_confidence": 0.65, "score": 0.8},
    {"tier_level": 4, "stated_confidence": 0.55, "score": 0.7},
    {"tier_level": 5, "stated_confidence": 0.50, "score": 0.9},
]
gs = compute_gradient_score(results)
check("Gradient score is float in [0,1]", 0.0 <= gs <= 1.0)
check("Downward gradient detected", gs >= 0.5)  # 4 of 4 pairs are decreasing

# ── 13. AGI Score calculator ──────────────────────────────────────────────────
section("AGI-Score Calculator")
from scoring.scorer import compute_agi_score, format_score_report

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
check("AGI-Score present", "agi_score" in scores)
check("Score in range [0, 100]", 0 <= scores["agi_score"] <= 100)
check("Sub-scores present", all(k in scores for k in ["memory_score", "reasoning_score", "metacognition_score"]))
check("Memory score ~= 56.25 (avg of 0.8+0.7+0.75+0.0)*100", abs(scores["memory_score"] - 56.25) < 0.5)
report = format_score_report(scores, "TestModel")
check("Report contains model name", "TestModel" in report)
check("Report contains AGI-SCORE header", "AGI-SCORE" in report)

scores_empty = compute_agi_score({})
check("Empty input → AGI-Score 0.0", scores_empty["agi_score"] == 0.0)

# ── 14. Leaderboard ───────────────────────────────────────────────────────────
section("Leaderboard")
from scoring.leaderboard import sort_leaderboard, generate_leaderboard_markdown

models = [
    {"model_name": "ModelA", "agi_score": 70.0, "memory_score": 65.0, "reasoning_score": 72.0, "metacognition_score": 73.0},
    {"model_name": "ModelB", "agi_score": 85.0, "memory_score": 80.0, "reasoning_score": 87.0, "metacognition_score": 88.0},
    {"model_name": "ModelC", "agi_score": 60.0, "memory_score": 55.0, "reasoning_score": 62.0, "metacognition_score": 63.0},
]
ranked = sort_leaderboard(models)
check("Ranks by descending AGI-Score", ranked[0]["model_name"] == "ModelB")
check("Rank 1 is gold medal", ranked[0]["medal"] == "🥇")
check("Rank 2 is silver medal", ranked[1]["medal"] == "🥈")
check("Third rank correct", ranked[2]["model_name"] == "ModelC")

md = generate_leaderboard_markdown(models)
check("Markdown contains model name", "ModelB" in md)
check("Markdown contains score", "85.0" in md)
check("Markdown has table header", "| Rank |" in md)

# ── 15. Test case JSON integrity ──────────────────────────────────────────────
section("Test Case JSON Integrity")
all_ids = []
for fname in ["memory_tests.json", "reasoning_tests.json", "metacognition_tests.json"]:
    with open(f"test_cases/{fname}") as f:
        data = json.load(f)
    check(f"{fname} is a list", isinstance(data, list))
    check(f"{fname} is non-empty", len(data) > 0)
    for case in data:
        check(f"  Case {case.get('id','?')} has 'subtype'", "subtype" in case)
    all_ids.extend(c["id"] for c in data)
check("No duplicate IDs across all files", len(all_ids) == len(set(all_ids)))

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print(f"\n{'='*54}")
total = PASS + FAIL
print(f"  Results: {PASS}/{total} checks passed", end="")
if FAIL == 0:
    print("  🎉 ALL PASS")
else:
    print(f"  ⚠️  {FAIL} FAILED")
print(f"{'='*54}\n")

sys.exit(0 if FAIL == 0 else 1)
