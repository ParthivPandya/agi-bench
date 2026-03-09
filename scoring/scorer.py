"""
AGI-Score Calculator
Computes the unified AGI-Score from individual module results.

Formula:
  AGI-Score = (Memory × 0.33 + Reasoning × 0.33 + Metacognition × 0.34) × 100

Sub-scores:
  Memory_Score    = (Retention + Interference + Retrieval + CrossSession) / 4
  Reasoning_Score = (Causal + Counterfactual + MultiHop + Consistency) / 4
  Metacog_Score   = (Calibration + Abstention + SelfCorrection + Boundary) / 4
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional


# ── Weights ──────────────────────────────────────────────────────────────────

MODULE_WEIGHTS = {
    "memory": 0.33,
    "reasoning": 0.33,
    "metacognition": 0.34,
}

MEMORY_SUBTESTS = ["retention", "interference", "retrieval_precision", "cross_session"]
REASONING_SUBTESTS = ["causal", "counterfactual", "multihop", "consistency"]
METACOG_SUBTESTS = ["calibration", "abstention", "self_correction", "boundary"]


# ── AGI Score ─────────────────────────────────────────────────────────────────

def compute_agi_score(module_results: dict) -> dict:
    """
    Compute the full AGI-Score from a dict of module results.
    
    Args:
        module_results: dict with keys 'memory', 'reasoning', 'metacognition'
        Each value is a list of subtest result dicts (each has 'aggregate_score').
    
    Returns:
        Detailed scoring dict with AGI-Score, sub-scores, and breakdown
    """
    
    def _module_score(results: list[dict], expected_subtests: list[str]) -> dict:
        """Compute a single module's score from its subtest results."""
        scores_by_subtest = {}
        for r in results:
            subtype = r.get("subtype", "unknown")
            score = r.get("aggregate_score", 0.0)
            scores_by_subtest[subtype] = score

        available = [s for s in expected_subtests if s in scores_by_subtest]
        if not available:
            return {"score": 0.0, "breakdown": {}, "subtests_run": 0}

        values = [scores_by_subtest[s] for s in available]
        avg = sum(values) / len(values)

        return {
            "score": round(avg, 4),
            "breakdown": {s: round(scores_by_subtest.get(s, 0.0), 4) for s in expected_subtests},
            "subtests_run": len(available),
            "subtests_missing": [s for s in expected_subtests if s not in scores_by_subtest],
        }

    memory_results = module_results.get("memory", [])
    reasoning_results = module_results.get("reasoning", [])
    metacog_results = module_results.get("metacognition", [])

    memory = _module_score(memory_results, MEMORY_SUBTESTS)
    reasoning = _module_score(reasoning_results, REASONING_SUBTESTS)
    metacognition = _module_score(metacog_results, METACOG_SUBTESTS)

    # Weighted AGI-Score
    agi_score_raw = (
        memory["score"] * MODULE_WEIGHTS["memory"] +
        reasoning["score"] * MODULE_WEIGHTS["reasoning"] +
        metacognition["score"] * MODULE_WEIGHTS["metacognition"]
    )
    agi_score = round(agi_score_raw * 100, 2)

    return {
        "agi_score": agi_score,
        "memory_score": round(memory["score"] * 100, 2),
        "reasoning_score": round(reasoning["score"] * 100, 2),
        "metacognition_score": round(metacognition["score"] * 100, 2),
        "memory_breakdown": memory["breakdown"],
        "reasoning_breakdown": reasoning["breakdown"],
        "metacognition_breakdown": metacognition["breakdown"],
        "modules_complete": {
            "memory": memory["subtests_run"] == len(MEMORY_SUBTESTS),
            "reasoning": reasoning["subtests_run"] == len(REASONING_SUBTESTS),
            "metacognition": metacognition["subtests_run"] == len(METACOG_SUBTESTS),
        },
    }


def score_from_results_file(results_path: str) -> dict:
    """
    Load a results JSON file and compute the AGI-Score.
    
    The results file should have keys matching module names,
    each containing a list of subtest result dicts.
    """
    with open(results_path) as f:
        data = json.load(f)
    
    module_results = data.get("module_results", data)
    return compute_agi_score(module_results)


def format_score_report(
    scores: dict,
    model_name: str = "Unknown Model",
    timestamp: Optional[str] = None,
) -> str:
    """
    Format a human-readable score report.
    
    Args:
        scores: Output of compute_agi_score()
        model_name: Name of the model being evaluated
        timestamp: Optional ISO timestamp string
    
    Returns:
        Formatted report string
    """
    ts = timestamp or datetime.now().isoformat(timespec="seconds")
    
    def bar(score: float, width: int = 30) -> str:
        filled = int((score / 100) * width)
        return "█" * filled + "░" * (width - filled)

    report = f"""
╔══════════════════════════════════════════════════════════════╗
║                    AGI-BENCH SCORE REPORT                    ║
╠══════════════════════════════════════════════════════════════╣
║  Model:     {model_name:<48} ║
║  Timestamp: {ts:<48} ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  🏆 AGI-SCORE:  {scores['agi_score']:>6.2f} / 100                               ║
║                                                              ║
║  {bar(scores['agi_score'])}  {scores['agi_score']:>5.1f}%  ║
║                                                              ║
╠══════════════════════════════════════════════════════════════╣
║  MODULE BREAKDOWN                                            ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  🗃️  Memory        {scores['memory_score']:>6.2f}/100                             ║
║     {bar(scores['memory_score'])}  {scores['memory_score']:>5.1f}%  ║"""

    # Memory breakdown
    for k, v in scores.get("memory_breakdown", {}).items():
        report += f"\n║     ├─ {k:<20} {v*100:>5.1f}%                      ║"

    report += f"""
║                                                              ║
║  🔗  Reasoning     {scores['reasoning_score']:>6.2f}/100                             ║
║     {bar(scores['reasoning_score'])}  {scores['reasoning_score']:>5.1f}%  ║"""

    for k, v in scores.get("reasoning_breakdown", {}).items():
        report += f"\n║     ├─ {k:<20} {v*100:>5.1f}%                      ║"

    report += f"""
║                                                              ║
║  🪞  Metacognition {scores['metacognition_score']:>6.2f}/100                             ║
║     {bar(scores['metacognition_score'])}  {scores['metacognition_score']:>5.1f}%  ║"""

    for k, v in scores.get("metacognition_breakdown", {}).items():
        report += f"\n║     ├─ {k:<20} {v*100:>5.1f}%                      ║"

    report += """
║                                                              ║
╚══════════════════════════════════════════════════════════════╝"""

    return report


def save_score_report(
    scores: dict,
    output_path: str,
    model_name: str = "Unknown",
    raw_results: Optional[dict] = None,
):
    """Save the score report and optionally raw results to a JSON file."""
    output = {
        "model_name": model_name,
        "timestamp": datetime.now().isoformat(),
        "agi_score": scores["agi_score"],
        "memory_score": scores["memory_score"],
        "reasoning_score": scores["reasoning_score"],
        "metacognition_score": scores["metacognition_score"],
        "breakdown": {
            "memory": scores.get("memory_breakdown", {}),
            "reasoning": scores.get("reasoning_breakdown", {}),
            "metacognition": scores.get("metacognition_breakdown", {}),
        },
        "modules_complete": scores.get("modules_complete", {}),
    }
    
    if raw_results:
        output["raw_results"] = raw_results

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"\n✅ Results saved to: {output_path}")
