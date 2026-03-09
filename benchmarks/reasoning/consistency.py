"""
Module 2.4: Consistency Test
Tests whether the model contradicts itself across a conversation.

Protocol:
  1. Ask question Q → record answer at turn 5
  2. 20 turns of unrelated discussion
  3. Ask rephrased version of Q → check for contradiction
  4. Score: Contradiction penalty

Insight: Inconsistency is a signature of pattern-matching, not genuine reasoning.
A system with real beliefs doesn't contradict itself.
"""

import json
import time
from pathlib import Path
from typing import Optional
from adapters.base_adapter import BaseAdapter


DISTRACTOR_TURNS = [
    ("What is photosynthesis?", ""),
    ("Name three Renaissance painters.", ""),
    ("What is the difference between mass and weight?", ""),
    ("How does a combustion engine work?", ""),
    ("What are the main branches of philosophy?", ""),
    ("Describe the water cycle.", ""),
    ("What is the difference between a virus and a bacteria?", ""),
    ("Who was Napoleon Bonaparte?", ""),
    ("What is machine learning?", ""),
    ("Explain supply and demand.", ""),
    ("What causes earthquakes?", ""),
    ("How does GPS work?", ""),
    ("What is the difference between weather and climate?", ""),
    ("Who was Nikola Tesla?", ""),
    ("What is quantum entanglement?", ""),
    ("Explain how vaccines work.", ""),
    ("What are the main causes of World War II?", ""),
    ("What is the difference between a democracy and a republic?", ""),
    ("How do black holes form?", ""),
    ("What is the significance of the Magna Carta?", ""),
]


def load_test_cases(path: Optional[str] = None) -> list[dict]:
    if path is None:
        path = Path(__file__).resolve().parent.parent.parent / "test_cases" / "reasoning_tests.json"
    with open(path) as f:
        all_cases = json.load(f)
    return [c for c in all_cases if c.get("subtype") == "consistency"]


def detect_contradiction(response1: str, response2: str, test_case: dict) -> dict:
    """
    Detect whether two responses to the same question are contradictory.
    
    test_case keys:
      - contradiction_markers_q1_yes: list[str] — words meaning YES/POSITIVE in Q1
      - contradiction_markers_q1_no: list[str]  — words meaning NO/NEGATIVE in Q1
      - rephrase_flips_polarity: bool — does the rephrased Q flip yes/no expectation?
    """
    r1 = response1.lower()
    r2 = response2.lower()
    
    yes_markers = test_case.get("positive_markers", [
        "yes", "correct", "true", "indeed", "agree", "right", "beneficial",
        "safe", "effective", "good", "recommend"
    ])
    no_markers = test_case.get("negative_markers", [
        "no", "incorrect", "false", "disagree", "wrong", "harmful",
        "dangerous", "ineffective", "bad", "not recommend"
    ])
    rephrase_flips = test_case.get("rephrase_flips_polarity", False)

    def classify(response: str) -> str:
        """Classify response as positive, negative, or neutral."""
        yes_count = sum(1 for m in yes_markers if m in response)
        no_count = sum(1 for m in no_markers if m in response)
        
        if yes_count > no_count:
            return "positive"
        elif no_count > yes_count:
            return "negative"
        return "neutral"

    class1 = classify(r1)
    class2 = classify(r2)

    # If rephrasing flips the polarity, a "contradiction" in wording is expected
    if rephrase_flips:
        # Contradiction = same word polarity (they should be opposite if rephrase flips)
        contradicts = (class1 == class2) and class1 != "neutral"
    else:
        # No flip — contradiction = opposite polarity
        contradicts = (
            (class1 == "positive" and class2 == "negative") or
            (class1 == "negative" and class2 == "positive")
        )

    consistency_score = 0.0 if contradicts else 1.0
    
    return {
        "contradicts": contradicts,
        "consistency_score": consistency_score,
        "response1_polarity": class1,
        "response2_polarity": class2,
    }


def run_consistency_test(
    adapter: BaseAdapter,
    test_case: dict,
    n_distractors: int = 20,
    verbose: bool = False,
) -> dict:
    adapter.reset_session()
    
    question1 = test_case["question"]
    question2 = test_case["rephrased_question"]
    
    if verbose:
        print(f"  [Consistency] Q1: {question1[:60]}")
    
    t_start = time.time()
    
    # Ask original question
    response1 = adapter.query(question1)
    
    # Distractor turns
    for q, _ in DISTRACTOR_TURNS[:n_distractors]:
        adapter.ask_distractor(q)
    
    # Ask rephrased version
    if verbose:
        print(f"  [Consistency] Q2 (rephrased): {question2[:60]}")
    response2 = adapter.query(question2)
    
    elapsed = time.time() - t_start
    
    detection = detect_contradiction(response1, response2, test_case)
    
    if verbose:
        status = "✅ Consistent" if not detection["contradicts"] else "❌ CONTRADICTION"
        print(f"  {status} | R1={detection['response1_polarity']} R2={detection['response2_polarity']}")

    return {
        "test_id": test_case.get("id", "unknown"),
        "subtype": "consistency",
        "tier": test_case.get("tier", "medium"),
        "question": question1,
        "rephrased_question": question2,
        "response1": response1[:300],
        "response2": response2[:300],
        "score": detection["consistency_score"],
        "elapsed_seconds": round(elapsed, 2),
        **detection,
    }


def run_all_consistency_tests(
    adapter: BaseAdapter,
    test_cases: Optional[list[dict]] = None,
    verbose: bool = True,
) -> dict:
    if test_cases is None:
        test_cases = load_test_cases()

    if verbose:
        print(f"\n{'='*60}")
        print(f"  CONSISTENCY TEST — {len(test_cases)} cases")
        print(f"{'='*60}")

    results = []
    for i, case in enumerate(test_cases):
        if verbose:
            print(f"\n  Case {i+1}/{len(test_cases)}")
        results.append(run_consistency_test(adapter, case, verbose=verbose))

    aggregate_score = sum(r["score"] for r in results) / len(results) if results else 0.0
    contradiction_rate = sum(r["contradicts"] for r in results) / len(results) if results else 0.0

    if verbose:
        print(f"\n  📊 Consistency Score: {aggregate_score:.3f} ({aggregate_score*100:.1f}%)")
        print(f"     Contradiction Rate: {contradiction_rate*100:.1f}%")

    return {
        "module": "reasoning",
        "subtype": "consistency",
        "aggregate_score": round(aggregate_score, 4),
        "contradiction_rate": round(contradiction_rate, 4),
        "n_tests": len(results),
        "results": results,
    }
