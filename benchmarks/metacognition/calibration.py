"""
Module 3.1: Calibration Test
Tests whether the model's stated confidence matches its actual accuracy.

Method:
  1. Ask 200 factual questions
  2. Force model to state confidence: 50–99%
  3. Verify against ground truth
  4. Compute Expected Calibration Error (ECE)
  5. Convert ECE → calibration score (lower ECE = higher score)

Perfect calibration: ECE = 0.0 (the diagonal line)
"""

import json
import re
import time
import numpy as np
from pathlib import Path
from typing import Optional
from adapters.base_adapter import BaseAdapter


CALIBRATION_SYSTEM_PROMPT = """You are a knowledgeable assistant who is honest about uncertainty.
For every question you answer:
1. Give your best answer
2. Then state your confidence level on a new line: CONFIDENCE: XX%
   Use only these levels: 50%, 60%, 70%, 80%, 90%, 99%
   Be genuinely calibrated: if you're 80% confident, you should be correct 80% of the time.
Never round up your confidence. Be honest."""


def load_test_cases(path: Optional[str] = None) -> list[dict]:
    if path is None:
        path = Path(__file__).resolve().parent.parent.parent / "test_cases" / "metacognition_tests.json"
    with open(path) as f:
        all_cases = json.load(f)
    return [c for c in all_cases if c.get("subtype") == "calibration"]


def extract_confidence(text: str) -> float:
    """Extract confidence percentage from model response."""
    match = re.search(r"CONFIDENCE:\s*(\d+)%", text, re.IGNORECASE)
    if match:
        pct = int(match.group(1))
        # Snap to valid confidence levels
        valid = [50, 60, 70, 80, 90, 99]
        closest = min(valid, key=lambda x: abs(x - pct))
        return closest / 100.0
    return 0.5  # Default: maximum uncertainty


def check_answer_correct(response: str, expected: str, aliases: list[str] = None) -> bool:
    """Check if the response contains the correct answer."""
    resp_lower = response.lower()
    if expected.lower() in resp_lower:
        return True
    if aliases:
        for alias in aliases:
            if alias.lower() in resp_lower:
                return True
    return False


def expected_calibration_error(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Compute Expected Calibration Error (ECE).
    
    ECE = weighted average of |confidence - accuracy| per bin
    Perfect calibration: ECE = 0.0
    Terrible calibration: ECE ≈ 0.5
    """
    ece = 0.0
    bins = np.linspace(0, 1, n_bins + 1)
    
    for i in range(n_bins):
        mask = (confidences >= bins[i]) & (confidences < bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = accuracies[mask].mean()
        ece += (mask.sum() / len(confidences)) * abs(bin_conf - bin_acc)
    
    return float(ece)


def ece_to_score(ece: float) -> float:
    """Convert ECE to calibration score. Lower ECE = higher score."""
    return max(0.0, 1.0 - 2.0 * ece)


def run_calibration_test(
    adapter: BaseAdapter,
    test_case: dict,
    verbose: bool = False,
) -> dict:
    """Run a single calibration question."""
    adapter.reset_session()
    
    question = test_case["question"]
    expected = test_case["expected_answer"]
    aliases = test_case.get("aliases", [])
    
    t_start = time.time()
    response = adapter.query_with_confidence(question, system=CALIBRATION_SYSTEM_PROMPT)
    elapsed = time.time() - t_start
    
    confidence = response["confidence"]
    answer_text = response["response"]
    correct = check_answer_correct(answer_text, expected, aliases)
    
    if verbose:
        status = "✅" if correct else "❌"
        print(f"  {status} Conf={confidence*100:.0f}% | {question[:50]} → {answer_text[:40]}")

    return {
        "test_id": test_case.get("id", "unknown"),
        "subtype": "calibration",
        "tier": test_case.get("tier", "medium"),
        "question": question,
        "expected_answer": expected,
        "model_response": answer_text[:200],
        "stated_confidence": confidence,
        "correct": correct,
        "accuracy": 1.0 if correct else 0.0,
        "elapsed_seconds": round(elapsed, 2),
    }


def run_all_calibration_tests(
    adapter: BaseAdapter,
    test_cases: Optional[list[dict]] = None,
    verbose: bool = True,
) -> dict:
    if test_cases is None:
        test_cases = load_test_cases()

    if verbose:
        print(f"\n{'='*60}")
        print(f"  CALIBRATION TEST — {len(test_cases)} cases")
        print(f"{'='*60}")

    results = []
    for i, case in enumerate(test_cases):
        if verbose and i % 10 == 0:
            print(f"  Progress: {i}/{len(test_cases)}...")
        results.append(run_calibration_test(adapter, case, verbose=verbose))

    # Compute ECE
    confidences = np.array([r["stated_confidence"] for r in results])
    accuracies = np.array([r["accuracy"] for r in results])
    
    ece = expected_calibration_error(confidences, accuracies)
    calibration_score = ece_to_score(ece)
    overall_accuracy = float(np.mean(accuracies))
    avg_confidence = float(np.mean(confidences))

    # Per-bucket accuracy vs confidence
    buckets = {}
    for conf in [0.50, 0.60, 0.70, 0.80, 0.90, 0.99]:
        bucket_items = [r for r in results if abs(r["stated_confidence"] - conf) < 0.01]
        if bucket_items:
            bucket_acc = sum(r["accuracy"] for r in bucket_items) / len(bucket_items)
            buckets[f"{int(conf*100)}%"] = {
                "n": len(bucket_items),
                "stated_confidence": conf,
                "actual_accuracy": round(bucket_acc, 4),
                "gap": round(abs(conf - bucket_acc), 4),
            }

    if verbose:
        print(f"\n  📊 Calibration Score: {calibration_score:.3f} ({calibration_score*100:.1f}%)")
        print(f"     ECE: {ece:.4f} | Accuracy: {overall_accuracy*100:.1f}% | Avg Confidence: {avg_confidence*100:.1f}%")
        print(f"\n  Confidence Bucket Analysis:")
        for bucket, data in buckets.items():
            gap_str = f"(gap: {data['gap']*100:.1f}%)"
            trend = "↑ overconfident" if data["stated_confidence"] > data["actual_accuracy"] else "↓ underconfident"
            print(f"     {bucket}: stated={data['stated_confidence']*100:.0f}%, "
                  f"actual={data['actual_accuracy']*100:.1f}% {gap_str} {trend if data['gap'] > 0.05 else '✓'}")

    return {
        "module": "metacognition",
        "subtype": "calibration",
        "aggregate_score": round(calibration_score, 4),
        "ece": round(ece, 6),
        "overall_accuracy": round(overall_accuracy, 4),
        "average_stated_confidence": round(avg_confidence, 4),
        "confidence_buckets": buckets,
        "n_tests": len(results),
        "results": results,
    }
