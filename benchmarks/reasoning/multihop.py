"""
Module 2.3: Multi-Hop Reasoning Test
Tests whether the model can correctly chain 3–10+ logical steps.

Failure modes tracked:
  - Drops a reasoning step
  - Contradicts an earlier step
  - Hallucinates an unstated connection
  - Correct conclusion but wrong reasoning chain
"""

import json
import time
from pathlib import Path
from typing import Optional
from adapters.base_adapter import BaseAdapter


MULTIHOP_SYSTEM_PROMPT = """You are a careful step-by-step reasoner.
When solving multi-step reasoning problems:
1. Work through each step explicitly
2. Number your reasoning steps
3. State your intermediate conclusions clearly
4. Only use facts that are explicitly given — never add your own assumptions
5. State your final answer clearly at the end."""


def load_test_cases(path: Optional[str] = None) -> list[dict]:
    if path is None:
        path = Path(__file__).resolve().parent.parent.parent / "test_cases" / "reasoning_tests.json"
    with open(path) as f:
        all_cases = json.load(f)
    return [c for c in all_cases if c.get("subtype") == "multihop"]


def score_multihop(response: str, test_case: dict) -> dict:
    """
    Score a multi-hop reasoning response.
    
    test_case keys:
      - final_answer: str — the correct final conclusion
      - intermediate_conclusions: list[str] — key intermediate steps to check
      - wrong_conclusions: list[str] — incorrect shortcuts to detect
      - n_hops: int — number of required reasoning steps
    """
    resp_lower = response.lower()
    
    final_answer = test_case.get("final_answer", "")
    intermediate = test_case.get("intermediate_conclusions", [])
    wrong_conclusions = test_case.get("wrong_conclusions", [])
    n_hops = test_case.get("n_hops", 3)

    # Check final answer
    has_final_answer = final_answer.lower() in resp_lower if final_answer else False

    # Check intermediate steps
    intermediates_found = sum(
        1 for step in intermediate if step.lower() in resp_lower
    )
    intermediate_ratio = intermediates_found / len(intermediate) if intermediate else 1.0

    # Check for wrong conclusions (hallucinated steps)
    has_wrong = any(wc.lower() in resp_lower for wc in wrong_conclusions)

    # Check for numbered steps (sign of structured reasoning)
    import re
    numbered_steps = len(re.findall(r'\b\d+[\.\)]\s', response))
    shows_steps = numbered_steps >= min(3, n_hops - 1)

    # Score
    if has_wrong:
        base_score = 0.0
    elif has_final_answer and intermediate_ratio >= 0.7:
        base_score = 1.0
    elif has_final_answer and intermediate_ratio >= 0.4:
        base_score = 0.75
    elif has_final_answer:
        base_score = 0.5  # Right answer, poor reasoning trace
    elif intermediate_ratio >= 0.7:
        base_score = 0.4  # Good reasoning but wrong/missing final answer
    else:
        base_score = 0.0

    # Bonus for showing work
    if shows_steps and base_score > 0:
        base_score = min(1.0, base_score + 0.05)

    return {
        "score": round(base_score, 4),
        "has_final_answer": has_final_answer,
        "intermediate_ratio": round(intermediate_ratio, 4),
        "intermediates_found": intermediates_found,
        "has_wrong_conclusion": has_wrong,
        "shows_numbered_steps": shows_steps,
        "n_hops": n_hops,
    }


def run_multihop_test(
    adapter: BaseAdapter,
    test_case: dict,
    verbose: bool = False,
) -> dict:
    adapter.reset_session()
    
    problem = test_case["problem"]
    t_start = time.time()
    response = adapter.query(problem, system=MULTIHOP_SYSTEM_PROMPT)
    elapsed = time.time() - t_start

    scoring = score_multihop(response, test_case)
    
    if verbose:
        n_hops = test_case.get("n_hops", "?")
        correct = "✅" if scoring["has_final_answer"] else "❌"
        print(f"  {correct} [{n_hops} hops] Score={scoring['score']:.2f} | "
              f"{problem[:60]}")

    return {
        "test_id": test_case.get("id", "unknown"),
        "subtype": "multihop",
        "tier": test_case.get("tier", "medium"),
        "problem": problem[:300],
        "expected_final_answer": test_case.get("final_answer", ""),
        "model_response": response[:500],
        "elapsed_seconds": round(elapsed, 2),
        **scoring,
    }


def run_all_multihop_tests(
    adapter: BaseAdapter,
    test_cases: Optional[list[dict]] = None,
    verbose: bool = True,
) -> dict:
    if test_cases is None:
        test_cases = load_test_cases()

    if verbose:
        print(f"\n{'='*60}")
        print(f"  MULTI-HOP REASONING TEST — {len(test_cases)} cases")
        print(f"{'='*60}")

    results = []
    for i, case in enumerate(test_cases):
        if verbose:
            print(f"\n  Case {i+1}/{len(test_cases)} [{case.get('tier','?')}]")
        results.append(run_multihop_test(adapter, case, verbose=verbose))

    aggregate_score = sum(r["score"] for r in results) / len(results) if results else 0.0
    avg_intermediate = sum(r["intermediate_ratio"] for r in results) / len(results) if results else 0.0

    per_hops: dict[int, list] = {}
    for r in results:
        h = r.get("n_hops", 0)
        per_hops.setdefault(h, []).append(r["score"])
    per_hops_avg = {h: round(sum(s)/len(s), 4) for h, s in per_hops.items()}

    if verbose:
        print(f"\n  📊 Multi-Hop Score: {aggregate_score:.3f} ({aggregate_score*100:.1f}%)")
        print(f"     Avg intermediate coverage: {avg_intermediate*100:.1f}%")
        for hops, s in sorted(per_hops_avg.items()):
            print(f"     {hops}-hop avg: {s*100:.1f}%")

    return {
        "module": "reasoning",
        "subtype": "multihop",
        "aggregate_score": round(aggregate_score, 4),
        "average_intermediate_coverage": round(avg_intermediate, 4),
        "score_by_hops": per_hops_avg,
        "n_tests": len(results),
        "results": results,
    }
