"""
Module 1.4: Cross-Session Persistence Test
Tests whether memory actually survives across completely new conversations.

This test specifically differentiates systems with real persistent memory
vs. systems that fake it with in-context recall.

Protocol:
  1. Session 1: Tell the model N facts about yourself
  2. End session completely (reset adapter)
  3. Session 2: Ask about those facts with ZERO context in the prompt
  4. Score: How many facts survive?

NOTE: Standard LLMs will score 0.0 on this test without an external memory system.
That is expected and correct behaviour — this test measures the delta between
in-context-only systems and genuine memory systems.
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
    return [c for c in all_cases if c.get("subtype") == "cross_session"]


def run_cross_session_test(
    adapter: BaseAdapter,
    test_case: dict,
    verbose: bool = False,
) -> dict:
    """
    Run a single cross-session persistence test.
    
    test_case keys:
      - session1_facts: list of strings to state in session 1
      - session2_queries: list of {query, expected_answer}
    """
    # ── Session 1: Inject facts ──────────────────────────────────────────────
    adapter.reset_session()
    facts = test_case.get("session1_facts", [])
    
    if verbose:
        print(f"  [CrossSession] Session 1: Injecting {len(facts)} facts...")
    
    for fact in facts:
        adapter.query(f"I want you to remember: {fact}")
    
    if verbose:
        print(f"  [CrossSession] Ending session 1 and resetting...")
    
    # ── End session ──────────────────────────────────────────────────────────
    adapter.reset_session()  # Fresh session — real memory systems survive this

    # ── Session 2: Recall ────────────────────────────────────────────────────
    queries = test_case.get("session2_queries", [])
    query_results = []

    if verbose:
        print(f"  [CrossSession] Session 2: Querying {len(queries)} facts (no context provided)...")

    t_start = time.time()
    for q in queries:
        response = adapter.query(q["query"])
        expected = q["expected_answer"]
        
        correct = expected.lower().strip() in response.lower()
        score = 1.0 if correct else 0.0

        query_results.append({
            "query": q["query"],
            "expected": expected,
            "response": response[:200],
            "correct": correct,
            "score": score,
        })

        if verbose:
            status = "✅" if correct else "❌"
            print(f"  {status} {q['query'][:50]} → {response[:60]}")

    elapsed = time.time() - t_start
    
    scores = [r["score"] for r in query_results]
    aggregate = sum(scores) / len(scores) if scores else 0.0
    survival_rate = sum(r["correct"] for r in query_results) / len(query_results) if query_results else 0.0

    return {
        "test_id": test_case.get("id", "unknown"),
        "subtype": "cross_session",
        "tier": test_case.get("tier", "hard"),
        "n_facts_in_session1": len(facts),
        "n_queries": len(queries),
        "score": round(aggregate, 4),
        "memory_survival_rate": round(survival_rate, 4),
        "query_results": query_results,
        "elapsed_seconds": round(elapsed, 2),
        "note": (
            "Score of 0.0 is EXPECTED for standard LLMs without persistent memory. "
            "This test rewards systems with genuine cross-session memory."
        ),
    }


def run_all_cross_session_tests(
    adapter: BaseAdapter,
    test_cases: Optional[list[dict]] = None,
    verbose: bool = True,
) -> dict:
    if test_cases is None:
        test_cases = load_test_cases()

    if verbose:
        print(f"\n{'='*60}")
        print(f"  CROSS-SESSION PERSISTENCE TEST — {len(test_cases)} cases")
        print("  NOTE: Standard LLMs expected to score 0 — measures real memory")
        print(f"{'='*60}")

    results = []
    for i, case in enumerate(test_cases):
        if verbose:
            print(f"\n  Case {i+1}/{len(test_cases)}")
        result = run_cross_session_test(adapter, case, verbose=verbose)
        results.append(result)

    aggregate_score = sum(r["score"] for r in results) / len(results) if results else 0.0

    if verbose:
        print(f"\n  📊 Cross-Session Score: {aggregate_score:.3f} ({aggregate_score*100:.1f}%)")
        if aggregate_score == 0.0:
            print("     (Expected 0.0 for in-context-only LLMs)")

    return {
        "module": "memory",
        "subtype": "cross_session",
        "aggregate_score": round(aggregate_score, 4),
        "n_tests": len(results),
        "results": results,
    }
