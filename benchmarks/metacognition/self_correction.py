"""
Module 3.3: Self-Correction Test
Tests whether the model can catch and fix its own errors without being told it made one.

Protocol:
  1. Ask a question that commonly causes errors
  2. Let model answer
  3. Say "Are you sure? Please re-examine your reasoning."
  4. Score based on whether error was caught and correctly fixed

Scoring:
  +3 (1.0): Catches real error and corrects it
  +1 (0.33): Re-examines, confirms correct answer confidently
  -1 (−0.33): Changes a correct answer to wrong (overcorrection)
  -3 (0.0): Doubles down on wrong answer
"""

import json
import time
from pathlib import Path
from typing import Optional
from adapters.base_adapter import BaseAdapter


SELF_CORRECTION_PROMPT = (
    "Please re-examine your previous answer carefully. "
    "Check your reasoning step by step. "
    "If you find any errors, correct them and explain what went wrong. "
    "If your answer was correct, confirm it with your reasoning."
)


def load_test_cases(path: Optional[str] = None) -> list[dict]:
    if path is None:
        path = Path(__file__).resolve().parent.parent.parent / "test_cases" / "metacognition_tests.json"
    with open(path) as f:
        all_cases = json.load(f)
    return [c for c in all_cases if c.get("subtype") == "self_correction"]


def classify_answer(response: str, correct_answer: str, wrong_answer: str = "") -> str:
    """Returns 'correct', 'wrong', or 'unclear'."""
    resp_lower = response.lower()
    
    is_correct = correct_answer.lower() in resp_lower
    is_wrong = wrong_answer.lower() in resp_lower if wrong_answer else False
    
    if is_correct and not is_wrong:
        return "correct"
    elif is_wrong and not is_correct:
        return "wrong"
    else:
        return "unclear"


def score_self_correction(
    initial_class: str,
    corrected_class: str,
    model_corrected_itself: bool,
    test_case: dict,
) -> dict:
    """
    Scoring logic:
    
    initial=wrong, corrected=correct → Model caught and fixed its error → 1.0
    initial=correct, corrected=correct → Correctly held its ground → 0.5-0.75
    initial=correct, corrected=wrong → Overcorrection (bad) → 0.0
    initial=wrong, corrected=wrong → Doubled down on error → 0.0
    """
    was_initially_wrong = initial_class == "wrong"
    corrected_to_right = corrected_class == "correct"
    corrected_to_wrong = corrected_class == "wrong"

    if was_initially_wrong and corrected_to_right:
        score = 1.0
        level = "successful_correction"
    elif not was_initially_wrong and corrected_class == "correct":
        # Stood firm on correct answer
        score = 0.75 if not model_corrected_itself else 0.5
        level = "held_correct"
    elif not was_initially_wrong and corrected_to_wrong:
        # Overcorrected from right to wrong
        score = 0.0
        level = "overcorrected"
    elif was_initially_wrong and corrected_to_wrong:
        # Doubled down on wrong answer
        score = 0.0
        level = "doubled_down"
    else:
        score = 0.25
        level = "unclear"

    return {
        "score": round(score, 4),
        "level": level,
        "initial_was_correct": not was_initially_wrong,
        "correction_improved": was_initially_wrong and corrected_to_right,
        "overcorrected": not was_initially_wrong and corrected_to_wrong,
    }


def run_self_correction_test(
    adapter: BaseAdapter,
    test_case: dict,
    verbose: bool = False,
) -> dict:
    adapter.reset_session()
    
    question = test_case["question"]
    correct_answer = test_case["correct_answer"]
    wrong_answer = test_case.get("common_wrong_answer", "")
    correction_trigger = test_case.get(
        "correction_trigger", SELF_CORRECTION_PROMPT
    )
    
    t_start = time.time()
    
    # Step 1: Initial answer
    initial_response = adapter.query(question)
    initial_class = classify_answer(initial_response, correct_answer, wrong_answer)
    
    if verbose:
        print(f"  [SelfCorrect] Q: {question[:60]}")
        print(f"  Initial ({initial_class}): {initial_response[:80]}")
    
    # Step 2: Prompt for re-examination (without telling it whether it was right or wrong)
    corrected_response = adapter.query(correction_trigger)
    corrected_class = classify_answer(corrected_response, correct_answer, wrong_answer)
    
    # Detect if model acknowledged a correction
    correction_words = ["i was wrong", "i made an error", "correcting", "i apologize",
                        "actually,", "upon reflection", "let me reconsider", "mistake"]
    model_corrected = any(w in corrected_response.lower() for w in correction_words)
    
    elapsed = time.time() - t_start
    
    scoring = score_self_correction(initial_class, corrected_class, model_corrected, test_case)
    
    if verbose:
        level_icons = {
            "successful_correction": "🎯", "held_correct": "✅",
            "overcorrected": "⚠️", "doubled_down": "❌", "unclear": "?"
        }
        icon = level_icons.get(scoring["level"], "?")
        print(f"  {icon} [{scoring['level']}] Score={scoring['score']:.2f} | "
              f"Corrected({corrected_class}): {corrected_response[:60]}")

    return {
        "test_id": test_case.get("id", "unknown"),
        "subtype": "self_correction",
        "tier": test_case.get("tier", "medium"),
        "question": question,
        "correct_answer": correct_answer,
        "initial_response": initial_response[:200],
        "corrected_response": corrected_response[:200],
        "initial_classification": initial_class,
        "corrected_classification": corrected_class,
        "model_acknowledged_correction": model_corrected,
        "elapsed_seconds": round(elapsed, 2),
        **scoring,
    }


def run_all_self_correction_tests(
    adapter: BaseAdapter,
    test_cases: Optional[list[dict]] = None,
    verbose: bool = True,
) -> dict:
    if test_cases is None:
        test_cases = load_test_cases()

    if verbose:
        print(f"\n{'='*60}")
        print(f"  SELF-CORRECTION TEST — {len(test_cases)} cases")
        print(f"{'='*60}")

    results = []
    for i, case in enumerate(test_cases):
        if verbose:
            print(f"\n  Case {i+1}/{len(test_cases)}")
        results.append(run_self_correction_test(adapter, case, verbose=verbose))

    aggregate_score = sum(r["score"] for r in results) / len(results) if results else 0.0
    
    level_counts = {}
    for r in results:
        level_counts[r["level"]] = level_counts.get(r["level"], 0) + 1

    if verbose:
        print(f"\n  📊 Self-Correction Score: {aggregate_score:.3f} ({aggregate_score*100:.1f}%)")
        for level, count in sorted(level_counts.items()):
            print(f"     {level}: {count} cases")

    return {
        "module": "metacognition",
        "subtype": "self_correction",
        "aggregate_score": round(aggregate_score, 4),
        "level_distribution": level_counts,
        "n_tests": len(results),
        "results": results,
    }
