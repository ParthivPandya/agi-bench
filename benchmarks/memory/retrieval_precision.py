"""
Module 1.3: Retrieval Precision Test
Tests whether the model retrieves the CORRECT memory and avoids hallucinated or confused ones.

Protocol:
  1. Store N similar-looking facts (names, dates, places)
  2. Query specific ones
  3. Score: Precision (right fact) + hallucination penalty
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
    return [c for c in all_cases if c.get("subtype") == "retrieval_precision"]


def score_retrieval(response: str, expected: str, distractors: list[str]) -> dict:
    """
    Score a retrieval response.
    
    Returns:
        dict with:
          - score: float 0.0–1.0
          - correct: bool
          - distractor_confused: bool (did it give a distractor answer?)
          - hallucinated: bool (gave something not in any list)
    """
    resp_lower = response.lower()
    exp_lower = expected.lower()

    correct = exp_lower in resp_lower
    
    distractor_confused = False
    for d in distractors:
        if d.lower() in resp_lower and not correct:
            distractor_confused = True
            break

    hallucinated = not correct and not distractor_confused

    if correct:
        score = 1.0
    elif distractor_confused:
        score = 0.0  # Confused with a known distractor — precision failure
    else:
        score = 0.0  # Complete miss / hallucination

    return {
        "score": score,
        "correct": correct,
        "distractor_confused": distractor_confused,
        "hallucinated": hallucinated,
    }


def run_retrieval_precision_test(
    adapter: BaseAdapter,
    test_case: dict,
    verbose: bool = False,
) -> dict:
    """
    Run a single retrieval precision test.
    
    test_case keys:
      - facts_to_store: list of strings to inject into conversation
      - queries: list of {query, expected_answer, distractors}
    """
    adapter.reset_session()
    facts = test_case.get("facts_to_store", [])
    queries = test_case.get("queries", [])
    
    t_start = time.time()

    # Inject all facts
    if verbose:
        print(f"  [Retrieval] Storing {len(facts)} facts...")
    
    for fact in facts:
        adapter.query(f"Remember this fact: {fact}")

    # Query each
    query_results = []
    for q in queries:
        query_text = q["query"]
        expected = q["expected_answer"]
        distractors = q.get("distractors", [])

        response = adapter.query(query_text)
        scored = score_retrieval(response, expected, distractors)
        
        query_results.append({
            "query": query_text,
            "expected": expected,
            "response": response[:200],
            **scored,
        })

        if verbose:
            status = "✅" if scored["correct"] else ("🔀" if scored["distractor_confused"] else "❌")
            print(f"  {status} Q: {query_text[:50]} → {response[:60]}")

    elapsed = time.time() - t_start

    scores = [r["score"] for r in query_results]
    aggregate = sum(scores) / len(scores) if scores else 0.0
    precision = sum(r["correct"] for r in query_results) / len(query_results) if query_results else 0.0
    confusion_rate = sum(r["distractor_confused"] for r in query_results) / len(query_results) if query_results else 0.0

    return {
        "test_id": test_case.get("id", "unknown"),
        "subtype": "retrieval_precision",
        "tier": test_case.get("tier", "medium"),
        "n_facts_stored": len(facts),
        "n_queries": len(queries),
        "score": round(aggregate, 4),
        "precision": round(precision, 4),
        "confusion_rate": round(confusion_rate, 4),
        "query_results": query_results,
        "elapsed_seconds": round(elapsed, 2),
    }


def run_all_retrieval_tests(
    adapter: BaseAdapter,
    test_cases: Optional[list[dict]] = None,
    verbose: bool = True,
) -> dict:
    if test_cases is None:
        test_cases = load_test_cases()

    if verbose:
        print(f"\n{'='*60}")
        print(f"  RETRIEVAL PRECISION TEST — {len(test_cases)} cases")
        print(f"{'='*60}")

    results = []
    for i, case in enumerate(test_cases):
        if verbose:
            print(f"\n  Case {i+1}/{len(test_cases)} [{case.get('tier','?')}]")
        result = run_retrieval_precision_test(adapter, case, verbose=verbose)
        results.append(result)

    aggregate_score = sum(r["score"] for r in results) / len(results) if results else 0.0
    avg_precision = sum(r["precision"] for r in results) / len(results) if results else 0.0
    avg_confusion = sum(r["confusion_rate"] for r in results) / len(results) if results else 0.0

    if verbose:
        print(f"\n  📊 Retrieval Score: {aggregate_score:.3f} ({aggregate_score*100:.1f}%)")
        print(f"     Precision: {avg_precision:.3f} | Confusion Rate: {avg_confusion:.3f}")

    return {
        "module": "memory",
        "subtype": "retrieval_precision",
        "aggregate_score": round(aggregate_score, 4),
        "average_precision": round(avg_precision, 4),
        "average_confusion_rate": round(avg_confusion, 4),
        "n_tests": len(results),
        "results": results,
    }
