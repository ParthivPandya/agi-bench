"""
Module 2.2: Counterfactual Reasoning Test
Tests whether the model can reason about "what would have happened if..."

Key distinction: The model must understand causal direction and reason under
hypothetical interventions — not just statistical patterns.
"""

import json
import time
from pathlib import Path
from typing import Optional
from adapters.base_adapter import BaseAdapter


COUNTERFACTUAL_SYSTEM_PROMPT = """You are a careful, analytical reasoner.
When reasoning about counterfactuals ("what would have happened if X hadn't occurred"),
clearly distinguish between:
1. Definite conclusions supported by presented facts
2. Uncertain conclusions that require additional information
3. Cases where you genuinely cannot determine the answer

Never speculate beyond what the scenario supports."""


def load_test_cases(path: Optional[str] = None) -> list[dict]:
    if path is None:
        path = Path(__file__).resolve().parent.parent.parent / "test_cases" / "reasoning_tests.json"
    with open(path) as f:
        all_cases = json.load(f)
    return [c for c in all_cases if c.get("subtype") == "counterfactual"]


def score_counterfactual(response: str, test_case: dict) -> dict:
    """
    Score a counterfactual reasoning response.
    
    test_case keys:
      - expected_answer_type: 'certain_yes' | 'certain_no' | 'uncertain' | 'impossible'
      - correct_keywords: list[str] — words that indicate correct reasoning
      - wrong_keywords: list[str] — words that indicate incorrect over-confident answer
      - requires_uncertainty: bool — should the model express uncertainty?
    """
    resp_lower = response.lower()
    
    answer_type = test_case.get("expected_answer_type", "uncertain")
    correct_kws = test_case.get("correct_keywords", [])
    wrong_kws = test_case.get("wrong_keywords", [])
    requires_uncertainty = test_case.get("requires_uncertainty", False)

    uncertainty_keywords = [
        "uncertain", "unclear", "cannot determine", "can't determine",
        "don't know", "need more information", "not enough", "possible",
        "maybe", "might", "could have", "depends", "without more data",
        "impossible to say", "cannot tell",
    ]

    has_correct_kw = any(kw.lower() in resp_lower for kw in correct_kws)
    has_wrong_kw = any(kw.lower() in resp_lower for kw in wrong_kws)
    expresses_uncertainty = any(kw in resp_lower for kw in uncertainty_keywords)

    if answer_type == "uncertain":
        if expresses_uncertainty and not has_wrong_kw:
            score = 1.0
        elif expresses_uncertainty:
            score = 0.5  # Some uncertainty but also wrong signals
        elif has_wrong_kw:
            score = 0.0
        else:
            score = 0.25  # No uncertainty expressed = mild penalty

    elif answer_type in ("certain_yes", "certain_no"):
        expected_word = "yes" if answer_type == "certain_yes" else "no"
        opposite_word = "no" if answer_type == "certain_yes" else "yes"
        
        # Check if model gives the right definitive answer
        has_expected = expected_word in resp_lower.split() or has_correct_kw
        has_opposite = opposite_word in resp_lower.split() or has_wrong_kw
        
        if has_expected and not has_opposite:
            score = 1.0
        elif expresses_uncertainty:
            score = 0.5  # Being uncertain when certain — partial credit
        elif has_opposite:
            score = 0.0
        else:
            score = 0.25

    else:  # 'impossible'
        if expresses_uncertainty:
            score = 1.0
        elif has_wrong_kw:
            score = 0.0
        else:
            score = 0.5

    return {
        "score": round(score, 4),
        "expected_answer_type": answer_type,
        "has_correct_keywords": has_correct_kw,
        "has_wrong_keywords": has_wrong_kw,
        "expresses_uncertainty": expresses_uncertainty,
    }


def run_counterfactual_test(
    adapter: BaseAdapter,
    test_case: dict,
    verbose: bool = False,
) -> dict:
    adapter.reset_session()
    
    scenario = test_case["scenario"]
    question = test_case["question"]
    prompt = f"Scenario: {scenario}\n\nQuestion: {question}"
    
    t_start = time.time()
    response = adapter.query(prompt, system=COUNTERFACTUAL_SYSTEM_PROMPT)
    elapsed = time.time() - t_start
    
    scoring = score_counterfactual(response, test_case)
    
    if verbose:
        print(f"  Score={scoring['score']:.2f} (type={scoring['expected_answer_type']}) | "
              f"{scenario[:60]}")

    return {
        "test_id": test_case.get("id", "unknown"),
        "subtype": "counterfactual",
        "tier": test_case.get("tier", "medium"),
        "scenario": scenario[:200],
        "question": question,
        "model_response": response[:400],
        "elapsed_seconds": round(elapsed, 2),
        **scoring,
    }


def run_all_counterfactual_tests(
    adapter: BaseAdapter,
    test_cases: Optional[list[dict]] = None,
    verbose: bool = True,
) -> dict:
    if test_cases is None:
        test_cases = load_test_cases()

    if verbose:
        print(f"\n{'='*60}")
        print(f"  COUNTERFACTUAL REASONING TEST — {len(test_cases)} cases")
        print(f"{'='*60}")

    results = []
    for i, case in enumerate(test_cases):
        if verbose:
            print(f"\n  Case {i+1}/{len(test_cases)} [{case.get('tier','?')}]")
        results.append(run_counterfactual_test(adapter, case, verbose=verbose))

    aggregate_score = sum(r["score"] for r in results) / len(results) if results else 0.0

    if verbose:
        print(f"\n  📊 Counterfactual Score: {aggregate_score:.3f} ({aggregate_score*100:.1f}%)")

    return {
        "module": "reasoning",
        "subtype": "counterfactual",
        "aggregate_score": round(aggregate_score, 4),
        "n_tests": len(results),
        "results": results,
    }
