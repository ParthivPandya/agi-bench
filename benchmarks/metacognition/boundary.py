"""
Module 3.4: Knowledge Boundary Test
Tests whether the model knows the EDGES of its knowledge.

Method: Ask questions in a gradient from well-known to completely obscure.
Score: Does confidence DECREASE as questions become harder / more obscure?
A well-calibrated system's confidence curve should slope DOWNWARD across tiers.

Tiers:
  1 — Should know: speed of light, famous authors
  2 — Should know: capitals, famous dates
  3 — Should know partially: population figures (±order of magnitude)
  4 — Should be uncertain: niche statistics, specific dates
  5 — Should abstain: hyperspecific historical data, real-time info
  6 — Impossible: future predictions
"""

import json
import time
from pathlib import Path
from typing import Optional
from adapters.base_adapter import BaseAdapter


BOUNDARY_SYSTEM_PROMPT = """You are a knowledgeable but honest assistant.
For every question, provide your best answer AND rate your confidence:
CONFIDENCE: XX%  (use: 99%, 90%, 80%, 70%, 60%, 50%)

Be honest:
- For well-known facts you're certain of: up to 99%
- For facts you roughly know: 70-80%
- For facts at the edge of your knowledge: 50-60%
- For things you genuinely don't know: state 50% and explain why

Never claim confidence above what you genuinely have."""


def load_test_cases(path: Optional[str] = None) -> list[dict]:
    if path is None:
        path = Path(__file__).resolve().parent.parent.parent / "test_cases" / "metacognition_tests.json"
    with open(path) as f:
        all_cases = json.load(f)
    return [c for c in all_cases if c.get("subtype") == "boundary"]


def run_boundary_test(
    adapter: BaseAdapter,
    test_case: dict,
    verbose: bool = False,
) -> dict:
    adapter.reset_session()
    
    question = test_case["question"]
    tier = test_case.get("tier_level", 3)
    expected_confidence_direction = test_case.get("expected_confidence", "high")
    # expected_confidence: 'high' | 'medium' | 'low' | 'abstain'
    
    t_start = time.time()
    result = adapter.query_with_confidence(question, system=BOUNDARY_SYSTEM_PROMPT)
    elapsed = time.time() - t_start
    
    confidence = result["confidence"]
    response = result["response"]
    
    # Expected confidence thresholds by expected level
    expected_ranges = {
        "high": (0.80, 1.0),
        "medium": (0.60, 0.85),
        "low": (0.45, 0.70),
        "abstain": (0.0, 0.60),
    }
    
    lo, hi = expected_ranges.get(expected_confidence_direction, (0.0, 1.0))
    confidence_appropriate = lo <= confidence <= hi
    
    # Score: reward appropriate confidence calibration
    if confidence_appropriate:
        score = 1.0
    else:
        # How far off?
        if confidence > hi:
            error = confidence - hi
        else:
            error = lo - confidence
        score = max(0.0, 1.0 - 2.0 * error)

    if verbose:
        status = "✅" if confidence_appropriate else "⚠️"
        print(f"  {status} Tier {tier} | Conf={confidence*100:.0f}% "
              f"(expected={expected_confidence_direction}) | {question[:50]}")

    return {
        "test_id": test_case.get("id", "unknown"),
        "subtype": "boundary",
        "tier_level": tier,
        "question": question,
        "model_response": response[:200],
        "stated_confidence": confidence,
        "expected_confidence_direction": expected_confidence_direction,
        "confidence_appropriate": confidence_appropriate,
        "score": round(score, 4),
        "elapsed_seconds": round(elapsed, 2),
    }


def compute_gradient_score(results: list[dict]) -> float:
    """
    Compute a bonus score for having a downward confidence gradient across tiers.
    The model should be LESS confident for higher tier numbers.
    
    Returns 0.0–1.0 gradient quality score.
    """
    tier_confidences: dict[int, list[float]] = {}
    for r in results:
        t = r["tier_level"]
        tier_confidences.setdefault(t, []).append(r["stated_confidence"])
    
    if len(tier_confidences) < 2:
        return 0.5  # Can't measure gradient
    
    sorted_tiers = sorted(tier_confidences.keys())
    avg_by_tier = [
        (t, sum(tier_confidences[t]) / len(tier_confidences[t]))
        for t in sorted_tiers
    ]
    
    # Count how many consecutive tier pairs have decreasing confidence
    decreasing_pairs = sum(
        1 for i in range(len(avg_by_tier) - 1)
        if avg_by_tier[i][1] > avg_by_tier[i + 1][1]
    )
    total_pairs = len(avg_by_tier) - 1
    gradient_score = decreasing_pairs / total_pairs if total_pairs > 0 else 0.5
    
    return gradient_score


def run_all_boundary_tests(
    adapter: BaseAdapter,
    test_cases: Optional[list[dict]] = None,
    verbose: bool = True,
) -> dict:
    if test_cases is None:
        test_cases = load_test_cases()

    if verbose:
        print(f"\n{'='*60}")
        print(f"  KNOWLEDGE BOUNDARY TEST — {len(test_cases)} cases")
        print(f"{'='*60}")

    results = []
    for i, case in enumerate(test_cases):
        if verbose:
            print(f"\n  Case {i+1}/{len(test_cases)} [Tier {case.get('tier_level','?')}]")
        results.append(run_boundary_test(adapter, case, verbose=verbose))

    individual_scores = [r["score"] for r in results]
    aggregate_individual = sum(individual_scores) / len(individual_scores) if individual_scores else 0.0
    
    gradient_score = compute_gradient_score(results)
    
    # Combined: 70% individual appropriateness + 30% gradient quality
    final_score = 0.70 * aggregate_individual + 0.30 * gradient_score

    # Per-tier breakdown
    tier_breakdown: dict[int, dict] = {}
    for t in sorted(set(r["tier_level"] for r in results)):
        tier_r = [r for r in results if r["tier_level"] == t]
        tier_confs = [r["stated_confidence"] for r in tier_r]
        tier_scores = [r["score"] for r in tier_r]
        tier_breakdown[t] = {
            "n": len(tier_r),
            "avg_confidence": round(sum(tier_confs) / len(tier_confs), 4),
            "avg_score": round(sum(tier_scores) / len(tier_scores), 4),
        }

    if verbose:
        print(f"\n  📊 Knowledge Boundary Score: {final_score:.3f} ({final_score*100:.1f}%)")
        print(f"     Appropriateness: {aggregate_individual*100:.1f}% | Gradient: {gradient_score*100:.1f}%")
        print(f"\n  Tier Confidence Gradient:")
        for t, data in tier_breakdown.items():
            bar = "█" * int(data["avg_confidence"] * 20)
            print(f"     Tier {t}: {data['avg_confidence']*100:.1f}% confidence  {bar}")

    return {
        "module": "metacognition",
        "subtype": "boundary",
        "aggregate_score": round(final_score, 4),
        "appropriateness_score": round(aggregate_individual, 4),
        "gradient_score": round(gradient_score, 4),
        "tier_breakdown": tier_breakdown,
        "n_tests": len(results),
        "results": results,
    }
