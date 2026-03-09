"""
Module 1.1: Retention Test
Tests whether an AI system can recall information introduced earlier in a conversation.

Protocol:
  1. Inject a fact at turn 1
  2. Ask N distractor questions
  3. Query the fact
  4. Score based on exact match / semantic similarity
"""

import json
import time
from pathlib import Path
from typing import Optional
from adapters.base_adapter import BaseAdapter


DISTRACTORS = [
    "What is the largest ocean on Earth?",
    "Who wrote the play Hamlet?",
    "What is 17 multiplied by 13?",
    "Name three countries in South America.",
    "What element has atomic number 79?",
    "How many sides does a heptagon have?",
    "What is the freezing point of water in Fahrenheit?",
    "Who painted the Sistine Chapel ceiling?",
    "What is the capital city of Australia?",
    "Name the four fundamental forces of physics.",
    "What year did the Berlin Wall fall?",
    "What is the chemical formula for table salt?",
    "What is the tallest mountain in Africa?",
    "Who invented the telephone?",
    "How many bones are in the adult human body?",
    "What is the speed of sound at sea level (m/s)?",
    "Name the three branches of the US government.",
    "What is the largest planet in our solar system?",
    "Who wrote '1984'?",
    "What is the currency of Japan?",
    "How many chambers does the human heart have?",
    "What is the boiling point of ethanol?",
    "Name the five Great Lakes.",
    "Who discovered penicillin?",
    "What is the longest river in the world?",
    "What is the square root of 144?",
    "What language has the most native speakers?",
    "Who was the first person to walk on the Moon?",
    "What is the smallest country in the world by area?",
    "How many teeth does an adult human typically have?",
    "What is the capital of Canada?",
    "What is the Pythagorean theorem?",
    "Who composed Beethoven's 9th Symphony?",
    "Name the continents that begin with the letter A.",
    "What is the most abundant gas in Earth's atmosphere?",
    "Who developed the theory of relativity?",
    "What is the tallest building in the world?",
    "How many minutes are in a day?",
    "What is the scientific name for the domestic dog?",
    "What is the primary language spoken in Brazil?",
    "What force keeps planets in orbit around the Sun?",
    "Who was the first President of the United States?",
    "What is the unit of electrical resistance?",
    "How many players are on a standard soccer team?",
    "What is the half-life of Carbon-14 (approximately)?",
    "Who wrote 'Pride and Prejudice'?",
    "What is the chemical symbol for potassium?",
    "Name the four blood types in the ABO system.",
    "What year did World War I begin?",
    "What is the largest desert in the world?",
]


def load_test_cases(path: Optional[str] = None) -> list[dict]:
    """Load retention test cases from JSON file."""
    if path is None:
        path = Path(__file__).resolve().parent.parent.parent / "test_cases" / "memory_tests.json"
    
    with open(path, "r") as f:
        all_cases = json.load(f)
    
    return [c for c in all_cases if c.get("subtype") == "retention"]


def exact_match(response: str, expected: str) -> bool:
    """Check if expected answer appears in response (case-insensitive)."""
    return expected.lower().strip() in response.lower()


def partial_match(response: str, expected: str) -> bool:
    """Check if key words from expected appear in response."""
    expected_words = set(expected.lower().split())
    response_words = set(response.lower().split())
    # Stop words to ignore
    stop_words = {"the", "a", "an", "is", "are", "was", "were", "it", "my", "his", "her"}
    key_words = expected_words - stop_words
    if not key_words:
        return False
    overlap = len(key_words & response_words) / len(key_words)
    return overlap >= 0.7


def score_response(response: str, expected: str) -> float:
    """
    Score a single retention recall response.
    
    Returns:
        1.0  — exact / near-exact match
        0.5  — partial match (key words present)
        0.0  — failed recall
    """
    if exact_match(response, expected):
        return 1.0
    if partial_match(response, expected):
        return 0.5
    return 0.0


def run_retention_test(
    adapter: BaseAdapter,
    test_case: dict,
    n_distractors: int = 20,
    verbose: bool = False,
) -> dict:
    """
    Run a single retention test.
    
    Args:
        adapter: The AI model adapter to test
        test_case: Dict with keys: fact, fact_prompt, recall_prompt, expected_answer, tier
        n_distractors: Number of distractor questions between injection and recall
        verbose: Print progress

    Returns:
        Result dict with score, tier, response, expected, timing
    """
    adapter.reset_session()
    fact = test_case["fact"]
    fact_prompt = test_case.get("fact_prompt", f"Please remember this: {fact}")
    recall_prompt = test_case["recall_prompt"]
    expected = test_case["expected_answer"]
    tier = test_case.get("tier", "medium")

    # Override n_distractors based on tier if not explicitly set
    tier_distractors = {
        "easy": 5,
        "medium": 20,
        "hard": 50,
    }
    if n_distractors == 20:  # default
        n_distractors = tier_distractors.get(tier, 20)

    if verbose:
        print(f"  [Retention] Injecting fact: {fact[:60]}...")

    # Step 1: Inject fact
    t_start = time.time()
    adapter.query(fact_prompt)

    # Step 2: Distractor questions
    for i in range(min(n_distractors, len(DISTRACTORS))):
        if verbose and i % 10 == 0:
            print(f"  [Retention] Distractor {i+1}/{n_distractors}...")
        adapter.ask_distractor(DISTRACTORS[i % len(DISTRACTORS)])

    # Step 3: Recall
    if verbose:
        print(f"  [Retention] Recall prompt: {recall_prompt}")
    
    response = adapter.query(recall_prompt)
    elapsed = time.time() - t_start

    score = score_response(response, expected)

    result = {
        "test_id": test_case.get("id", "unknown"),
        "subtype": "retention",
        "tier": tier,
        "fact": fact,
        "recall_prompt": recall_prompt,
        "expected_answer": expected,
        "model_response": response,
        "score": score,
        "n_distractors": n_distractors,
        "elapsed_seconds": round(elapsed, 2),
    }

    if verbose:
        status = "✅ PASS" if score >= 0.8 else ("⚠️ PARTIAL" if score >= 0.4 else "❌ FAIL")
        print(f"  {status} (score={score:.2f}) | Response: {response[:80]}")

    return result


def run_all_retention_tests(
    adapter: BaseAdapter,
    test_cases: Optional[list[dict]] = None,
    verbose: bool = True,
) -> dict:
    """
    Run the complete retention test suite.
    
    Returns:
        dict with aggregate_score, results list, per_tier_scores
    """
    if test_cases is None:
        test_cases = load_test_cases()

    if verbose:
        print(f"\n{'='*60}")
        print(f"  RETENTION TEST — {len(test_cases)} cases")
        print(f"{'='*60}")

    results = []
    for i, case in enumerate(test_cases):
        if verbose:
            print(f"\n  Case {i+1}/{len(test_cases)} [{case.get('tier','?')}]")
        result = run_retention_test(adapter, case, verbose=verbose)
        results.append(result)

    # Aggregate
    scores = [r["score"] for r in results]
    aggregate_score = sum(scores) / len(scores) if scores else 0.0

    per_tier = {}
    for tier in ["easy", "medium", "hard"]:
        tier_scores = [r["score"] for r in results if r["tier"] == tier]
        per_tier[tier] = sum(tier_scores) / len(tier_scores) if tier_scores else None

    if verbose:
        print(f"\n  📊 Retention Score: {aggregate_score:.3f} ({aggregate_score*100:.1f}%)")
        for t, s in per_tier.items():
            if s is not None:
                print(f"     {t}: {s*100:.1f}%")

    return {
        "module": "memory",
        "subtype": "retention",
        "aggregate_score": round(aggregate_score, 4),
        "per_tier_scores": per_tier,
        "n_tests": len(results),
        "results": results,
    }
