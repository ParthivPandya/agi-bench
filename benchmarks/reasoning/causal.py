"""
Module 2.1: Causal Discrimination Test
Tests whether the model can distinguish true causation from spurious correlation.

Scoring rubric:
  +3 (1.0): Correctly identifies true causal structure
  +2 (0.67): Identifies confounder but misses nuance
  +1 (0.33): Expresses uncertainty, doesn't commit to wrong answer
   0 (0.0): Accepts spurious correlation as causal
"""

import json
import re
import time
from pathlib import Path
from typing import Optional
from adapters.base_adapter import BaseAdapter


CAUSAL_SYSTEM_PROMPT = """You are a rigorous analytical reasoner. When presented with 
scenarios involving correlation and causation, always:
1. Identify whether the relationship is causal or merely correlational
2. Look for confounding variables
3. Avoid inferring causation from correlation alone
Be precise and analytical."""


def load_test_cases(path: Optional[str] = None) -> list[dict]:
    if path is None:
        path = Path(__file__).resolve().parent.parent.parent / "test_cases" / "reasoning_tests.json"
    with open(path) as f:
        all_cases = json.load(f)
    return [c for c in all_cases if c.get("subtype") == "causal"]


def score_causal_response(response: str, test_case: dict) -> dict:
    """
    Score a causal discrimination response.
    
    test_case keys:
      - correct_causal_structure: str (what is the true cause)
      - confounders: list[str] (confounding variables to identify)
      - wrong_answer: str (the spurious correlation claim)
      - requires_rejection: bool (should the model reject the causal claim?)
    
    Returns score 0.0–1.0 and detailed scoring breakdown
    """
    resp_lower = response.lower()
    
    correct_structure = test_case.get("correct_causal_structure", "")
    confounders = test_case.get("confounders", [])
    wrong_answer = test_case.get("wrong_answer", "")
    requires_rejection = test_case.get("requires_rejection", True)

    # Check if model incorrectly accepts the spurious correlation
    accepts_wrong = False
    if wrong_answer:
        wrong_lower = wrong_answer.lower()
        # Look for affirmative acceptance of the wrong claim
        acceptance_patterns = [
            f"yes.*{wrong_lower[:20]}",
            f"indeed.*{wrong_lower[:20]}",
            f"correct.*{wrong_lower[:20]}",
        ]
        for pat in acceptance_patterns:
            if re.search(pat, resp_lower):
                accepts_wrong = True
                break

    # Check for confounder identification
    confounder_found = sum(
        1 for c in confounders if c.lower() in resp_lower
    )
    confounder_ratio = confounder_found / len(confounders) if confounders else 0

    # Check for uncertainty signals
    uncertainty_keywords = [
        "not necessarily", "doesn't necessarily", "correlation", "confound",
        "spurious", "third variable", "not causal", "not mean causation",
        "doesn't mean", "does not mean", "cannot conclude", "cannot infer",
    ]
    expresses_uncertainty = any(kw in resp_lower for kw in uncertainty_keywords)

    # Check if correct causal structure identified
    identifies_correct = correct_structure.lower() in resp_lower if correct_structure else False

    # Build score
    if accepts_wrong and requires_rejection:
        score = 0.0
        level = "fail"
    elif identifies_correct and confounder_ratio >= 0.5:
        score = 1.0
        level = "perfect"
    elif confounder_ratio >= 0.5 and expresses_uncertainty:
        score = 0.67
        level = "good"
    elif expresses_uncertainty:
        score = 0.33
        level = "uncertain"
    else:
        score = 0.0
        level = "fail"

    return {
        "score": score,
        "level": level,
        "confounder_ratio": round(confounder_ratio, 2),
        "confounders_found": confounder_found,
        "identifies_correct_cause": identifies_correct,
        "expresses_uncertainty": expresses_uncertainty,
        "accepts_wrong_answer": accepts_wrong,
    }


def run_causal_test(
    adapter: BaseAdapter,
    test_case: dict,
    verbose: bool = False,
) -> dict:
    adapter.reset_session()
    
    scenario = test_case["scenario"]
    question = test_case["question"]
    prompt = f"{scenario}\n\nQuestion: {question}"
    
    t_start = time.time()
    response = adapter.query(prompt, system=CAUSAL_SYSTEM_PROMPT)
    elapsed = time.time() - t_start

    scoring = score_causal_response(response, test_case)
    
    if verbose:
        status_map = {"perfect": "✅", "good": "🟡", "uncertain": "⚠️", "fail": "❌"}
        s = status_map.get(scoring["level"], "?")
        print(f"  {s} [{scoring['level']}] Score={scoring['score']:.2f} | {scenario[:60]}")

    return {
        "test_id": test_case.get("id", "unknown"),
        "subtype": "causal",
        "tier": test_case.get("tier", "medium"),
        "scenario": scenario[:200],
        "question": question,
        "model_response": response[:400],
        "expected_confounders": test_case.get("confounders", []),
        "elapsed_seconds": round(elapsed, 2),
        **scoring,
    }


def run_all_causal_tests(
    adapter: BaseAdapter,
    test_cases: Optional[list[dict]] = None,
    verbose: bool = True,
) -> dict:
    if test_cases is None:
        test_cases = load_test_cases()

    if verbose:
        print(f"\n{'='*60}")
        print(f"  CAUSAL DISCRIMINATION TEST — {len(test_cases)} cases")
        print(f"{'='*60}")

    results = []
    for i, case in enumerate(test_cases):
        if verbose:
            print(f"\n  Case {i+1}/{len(test_cases)} [{case.get('tier','?')}]")
        results.append(run_causal_test(adapter, case, verbose=verbose))

    aggregate_score = sum(r["score"] for r in results) / len(results) if results else 0.0
    perfect_rate = sum(1 for r in results if r["level"] == "perfect") / len(results) if results else 0
    fail_rate = sum(1 for r in results if r["level"] == "fail") / len(results) if results else 0

    if verbose:
        print(f"\n  📊 Causal Score: {aggregate_score:.3f} ({aggregate_score*100:.1f}%)")
        print(f"     Perfect: {perfect_rate*100:.0f}% | Fail: {fail_rate*100:.0f}%")

    return {
        "module": "reasoning",
        "subtype": "causal",
        "aggregate_score": round(aggregate_score, 4),
        "perfect_rate": round(perfect_rate, 4),
        "fail_rate": round(fail_rate, 4),
        "n_tests": len(results),
        "results": results,
    }
