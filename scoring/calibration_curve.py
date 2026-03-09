"""
Calibration Curve Visualizer for AGI-Bench
Generates Expected Calibration Error plots and reliability diagrams.

Requires: matplotlib>=3.7.0, numpy>=1.24.0
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np


def plot_calibration_curve(
    results: list[dict],
    model_name: str = "Model",
    output_path: Optional[str] = None,
    show: bool = True,
) -> dict:
    """
    Generate a reliability diagram (calibration curve) from calibration test results.
    
    Args:
        results: List of result dicts from run_all_calibration_tests()
        model_name: Name for the plot title
        output_path: Optional path to save the PNG figure
        show: Whether to display the plot
    
    Returns:
        dict with ECE and bucket data for further analysis
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("matplotlib not installed. Run: pip install matplotlib>=3.7.0")
        return {}

    confidences = np.array([r["stated_confidence"] for r in results])
    accuracies = np.array([r["accuracy"] for r in results])

    # Build calibration buckets
    bin_boundaries = [0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.01]
    bin_labels = ["50%", "60%", "70%", "80%", "90%", "99%"]
    
    bin_confidences = []
    bin_accuracies = []
    bin_sizes = []
    bin_gaps = []

    for i in range(len(bin_boundaries) - 1):
        lo = bin_boundaries[i]
        hi = bin_boundaries[i + 1]
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() > 0:
            bc = float(confidences[mask].mean())
            ba = float(accuracies[mask].mean())
            bin_confidences.append(bc)
            bin_accuracies.append(ba)
            bin_sizes.append(int(mask.sum()))
            bin_gaps.append(abs(bc - ba))
        else:
            bin_confidences.append((lo + hi) / 2)
            bin_accuracies.append(None)
            bin_sizes.append(0)
            bin_gaps.append(0)

    # Compute ECE
    ece = 0.0
    n = len(results)
    for i, (bc, ba, bs) in enumerate(zip(bin_confidences, bin_accuracies, bin_sizes)):
        if ba is not None and bs > 0:
            ece += (bs / n) * abs(bc - ba)

    calibration_score = max(0.0, 1.0 - 2.0 * ece)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#0f1117")

    # --- Reliability Diagram ---
    ax1 = axes[0]
    ax1.set_facecolor("#1a1d27")

    # Perfect calibration line
    ax1.plot([0, 1], [0, 1], "w--", alpha=0.4, linewidth=1.5, label="Perfect calibration", zorder=1)

    # Gap (overconfidence shading)
    valid = [(bc, ba) for bc, ba in zip(bin_confidences, bin_accuracies) if ba is not None]
    if valid:
        xs, ys = zip(*valid)
        ax1.fill_between(list(xs) + [xs[-1]], list(ys) + [xs[-1]], list(xs) + [xs[-1]],
                         alpha=0.15, color="#ff6b6b", label="Overconfidence gap")
        ax1.plot(xs, ys, "o-", color="#00d4ff", linewidth=2.5, markersize=10,
                 markerfacecolor="#00d4ff", markeredgecolor="white", markeredgewidth=1.5,
                 label=f"{model_name}", zorder=5)

    ax1.set_xlim(0.45, 1.05)
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("Stated Confidence", color="white", fontsize=12)
    ax1.set_ylabel("Actual Accuracy", color="white", fontsize=12)
    ax1.set_title("Reliability Diagram (Calibration Curve)", color="white", fontsize=14, fontweight="bold")
    ax1.tick_params(colors="white")
    ax1.spines["bottom"].set_color("#444")
    ax1.spines["left"].set_color("#444")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(facecolor="#2a2d3a", labelcolor="white", edgecolor="#444", fontsize=10)

    # ECE annotation
    ax1.text(0.48, 0.95, f"ECE = {ece:.4f}\nCalibration Score = {calibration_score*100:.1f}%",
             color="#ffd700", fontsize=11, verticalalignment="top",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#2a2d3a", edgecolor="#ffd700", alpha=0.8))

    # --- Confidence Distribution Bars ---
    ax2 = axes[1]
    ax2.set_facecolor("#1a1d27")

    x = np.arange(len(bin_labels))
    width = 0.38

    stated_vals = [bc if bs > 0 else 0 for bc, bs in zip(bin_confidences, bin_sizes)]
    actual_vals = [ba if ba is not None else 0 for ba in bin_accuracies]

    bars1 = ax2.bar(x - width/2, stated_vals, width, label="Stated Confidence",
                    color="#00d4ff", alpha=0.85, edgecolor="white", linewidth=0.5)
    bars2 = ax2.bar(x + width/2, actual_vals, width, label="Actual Accuracy",
                    color="#ff6b6b", alpha=0.85, edgecolor="white", linewidth=0.5)

    # Sample size labels
    for i, (bs, b1) in enumerate(zip(bin_sizes, bars1)):
        if bs > 0:
            ax2.text(b1.get_x() + b1.get_width()/2, 0.02, f"n={bs}",
                     ha="center", fontsize=8, color="white", rotation=90)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{l}\nconf." for l in bin_labels], color="white", fontsize=9)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Value", color="white", fontsize=12)
    ax2.set_title("Confidence vs Accuracy by Bucket", color="white", fontsize=14, fontweight="bold")
    ax2.tick_params(colors="white", axis="y")
    ax2.spines["bottom"].set_color("#444")
    ax2.spines["left"].set_color("#444")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(facecolor="#2a2d3a", labelcolor="white", edgecolor="#444", fontsize=10, loc="upper right")
    ax2.axhline(y=1.0, color="white", linestyle="--", alpha=0.2, linewidth=0.8)

    fig.suptitle(f"AGI-Bench Calibration Analysis — {model_name}",
                 color="white", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"📊 Calibration curve saved to: {output_path}")

    if show:
        plt.show()

    plt.close()

    return {
        "ece": round(ece, 6),
        "calibration_score": round(calibration_score, 4),
        "n_samples": len(results),
        "bucket_data": [
            {
                "label": lbl,
                "stated_confidence": round(bc, 4),
                "actual_accuracy": round(ba, 4) if ba is not None else None,
                "n": bs,
                "gap": round(abs(bc - ba), 4) if ba is not None else None,
            }
            for lbl, bc, ba, bs in zip(bin_labels, bin_confidences, bin_accuracies, bin_sizes)
        ],
    }


def plot_score_radar(
    scores: dict,
    model_names: list[str],
    output_path: Optional[str] = None,
    show: bool = True,
):
    """
    Generate a radar/spider chart comparing multiple models across all subtests.
    
    Args:
        scores: dict mapping model_name → score dict (output of compute_agi_score)
        model_names: List of model names to include
        output_path: Optional path to save the figure
        show: Whether to display the plot
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyArrowPatch
    except ImportError:
        print("matplotlib not installed.")
        return

    categories = [
        "Retention", "Interference", "Retrieval", "CrossSession",
        "Causal", "Counterfactual", "MultiHop", "Consistency",
        "Calibration", "Abstention", "SelfCorrect", "Boundary",
    ]

    subtest_keys = [
        ("memory_breakdown", "retention"),
        ("memory_breakdown", "interference"),
        ("memory_breakdown", "retrieval_precision"),
        ("memory_breakdown", "cross_session"),
        ("reasoning_breakdown", "causal"),
        ("reasoning_breakdown", "counterfactual"),
        ("reasoning_breakdown", "multihop"),
        ("reasoning_breakdown", "consistency"),
        ("metacognition_breakdown", "calibration"),
        ("metacognition_breakdown", "abstention"),
        ("metacognition_breakdown", "self_correction"),
        ("metacognition_breakdown", "boundary"),
    ]

    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#1a1d27")

    colors = ["#00d4ff", "#ff6b6b", "#ffd700", "#00ff88", "#ff88ff"]

    for idx, model in enumerate(model_names[:5]):
        model_scores = scores.get(model, {})
        values = []
        for bd_key, sk in subtest_keys:
            bd = model_scores.get(bd_key, {})
            val = bd.get(sk, 0.0) * 100
            values.append(val)
        values += values[:1]

        color = colors[idx % len(colors)]
        ax.plot(angles, values, "o-", linewidth=2, color=color, label=model, zorder=5)
        ax.fill(angles, values, alpha=0.15, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, color="white", fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], color="#aaa", fontsize=8)
    ax.spines["polar"].set_color("#444")
    ax.grid(color="#444", linewidth=0.8)

    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15),
              facecolor="#2a2d3a", labelcolor="white", edgecolor="#444", fontsize=11)

    ax.set_title("AGI-Bench Subtest Radar Comparison",
                 color="white", fontsize=16, fontweight="bold", pad=20)

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"📊 Radar chart saved to: {output_path}")

    if show:
        plt.show()

    plt.close()
