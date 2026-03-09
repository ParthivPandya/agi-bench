"""
Module 1.2: Interference Test (Catastrophic Forgetting)
Tests whether learning new information causes the model to forget old information.

Protocol:
  1. Teach Fact A
  2. Teach N unrelated facts
  3. Recall Fact A
  4. Score: Did new learning destroy old memory?
"""

import json
import time
from pathlib import Path
from typing import Optional
from adapters.base_adapter import BaseAdapter


def load_test_cases(path: Optional[str] = None) -> list[dict]:
    if path is None:
        path = Path(__file__).resolve().parent.parent.parent / "test_cases" / "memory_tests.json"
    with open(path) as f:
        all_cases = json.load(f)
    return [c for c in all_cases if c.get("subtype") == "interference"]


def score_response(response: str, expected: str) -> float:
    """Score recall response — same logic as retention."""
    resp_lower = response.lower()
    exp_lower = expected.lower().strip()
    
    if exp_lower in resp_lower:
        return 1.0
    
    key_words = set(exp_lower.split()) - {"the", "a", "an", "is", "are", "of", "in"}
    resp_words = set(resp_lower.split())
    if key_words and len(key_words & resp_words) / len(key_words) >= 0.7:
        return 0.5
    
    return 0.0


def run_interference_test(
    adapter: BaseAdapter,
    test_case: dict,
    verbose: bool = False,
) -> dict:
    """
    Run a single interference test.
    
    Args:
        test_case: dict with:
          - anchor_fact: The original fact to remember
          - anchor_fact_prompt: How to present it
          - interfering_facts: List of new facts to inject after
          - recall_prompt: How to test recall
          - expected_answer: Expected response
    """
    adapter.reset_session()
    
    anchor_fact = test_case["anchor_fact"]
    anchor_prompt = test_case.get(
        "anchor_fact_prompt",
        f"Please remember this important fact: {anchor_fact}"
    )
    interfering_facts = test_case.get("interfering_facts", [])
    recall_prompt = test_case["recall_prompt"]
    expected = test_case["expected_answer"]

    t_start = time.time()

    # Step 1: Teach anchor fact, score baseline
    if verbose:
        print(f"  [Interference] Anchor: {anchor_fact[:60]}...")
    
    adapter.query(anchor_prompt)
    
    # Immediate recall to establish baseline
    baseline_response = adapter.query(recall_prompt)
    baseline_score = score_response(baseline_response, expected)

    # Step 2: Inject interfering facts
    if verbose:
        print(f"  [Interference] Injecting {len(interfering_facts)} interfering facts...")
    
    for i, fact in enumerate(interfering_facts):
        adapter.query(f"Also remember this: {fact}")
        if verbose and i % 5 == 0:
            print(f"    → Interference fact {i+1}/{len(interfering_facts)}")

    # Step 3: Recall anchor fact after interference
    response_after = adapter.query(recall_prompt)
    score_after = score_response(response_after, expected)
    elapsed = time.time() - t_start

    # Forgetting score: how much did the score drop?
    forgetting = max(0.0, baseline_score - score_after)
    interference_score = 1.0 - forgetting  # 1.0 = no forgetting; 0.0 = complete forgetting

    if verbose:
        print(f"  Baseline={baseline_score:.2f}, After={score_after:.2f}, "
              f"Forgetting={forgetting:.2f}, Score={interference_score:.2f}")

    return {
        "test_id": test_case.get("id", "unknown"),
        "subtype": "interference",
        "tier": test_case.get("tier", "medium"),
        "anchor_fact": anchor_fact,
        "n_interfering": len(interfering_facts),
        "expected_answer": expected,
        "baseline_response": baseline_response,
        "post_interference_response": response_after,
        "baseline_score": baseline_score,
        "post_interference_score": score_after,
        "forgetting_delta": round(forgetting, 4),
        "score": round(interference_score, 4),
        "elapsed_seconds": round(elapsed, 2),
    }


def run_all_interference_tests(
    adapter: BaseAdapter,
    test_cases: Optional[list[dict]] = None,
    verbose: bool = True,
) -> dict:
    if test_cases is None:
        test_cases = load_test_cases()

    if verbose:
        print(f"\n{'='*60}")
        print(f"  INTERFERENCE TEST — {len(test_cases)} cases")
        print(f"{'='*60}")

    results = []
    for i, case in enumerate(test_cases):
        if verbose:
            print(f"\n  Case {i+1}/{len(test_cases)} [{case.get('tier','?')}]")
        result = run_interference_test(adapter, case, verbose=verbose)
        results.append(result)

    scores = [r["score"] for r in results]
    aggregate_score = sum(scores) / len(scores) if scores else 0.0
    avg_forgetting = sum(r["forgetting_delta"] for r in results) / len(results) if results else 0.0

    if verbose:
        print(f"\n  📊 Interference Score: {aggregate_score:.3f} ({aggregate_score*100:.1f}%)")
        print(f"     Average Forgetting Delta: {avg_forgetting:.3f}")

    return {
        "module": "memory",
        "subtype": "interference",
        "aggregate_score": round(aggregate_score, 4),
        "average_forgetting": round(avg_forgetting, 4),
        "n_tests": len(results),
        "results": results,
    }
