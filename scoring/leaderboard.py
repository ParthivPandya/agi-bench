"""
AGI-Bench Leaderboard Generator
Ranks models by AGI-Score and generates leaderboard tables.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional


MEDAL_ICONS = {1: "🥇", 2: "🥈", 3: "🥉"}


def load_results_from_dir(results_dir: str) -> list[dict]:
    """
    Load all result JSON files from a directory.
    Each file should be a model's benchmark result output.
    """
    results_path = Path(results_dir)
    if not results_path.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    models = []
    for fpath in results_path.glob("*.json"):
        try:
            with open(fpath) as f:
                data = json.load(f)
            # Normalize field names
            entry = {
                "model_name": data.get("model_name", fpath.stem),
                "agi_score": data.get("agi_score", 0.0),
                "memory_score": data.get("memory_score", 0.0),
                "reasoning_score": data.get("reasoning_score", 0.0),
                "metacognition_score": data.get("metacognition_score", 0.0),
                "timestamp": data.get("timestamp", ""),
                "source_file": str(fpath),
                "breakdown": data.get("breakdown", {}),
            }
            models.append(entry)
        except (json.JSONDecodeError, KeyError) as e:
            print(f"⚠️ Skipping {fpath.name}: {e}")

    return models


def sort_leaderboard(models: list[dict]) -> list[dict]:
    """Sort models by AGI-Score descending, assign ranks."""
    sorted_models = sorted(models, key=lambda m: m["agi_score"], reverse=True)
    for i, model in enumerate(sorted_models):
        model["rank"] = i + 1
        model["medal"] = MEDAL_ICONS.get(i + 1, "")
    return sorted_models


def print_leaderboard(models: list[dict], top_n: int = 20):
    """Print a formatted leaderboard table to stdout."""
    ranked = sort_leaderboard(models)[:top_n]

    print(f"\n{'='*75}")
    print(f"  🏆  AGI-BENCH LEADERBOARD  —  {datetime.now().strftime('%Y-%m-%d')}")
    print(f"{'='*75}")
    print(f"  {'Rank':<6} {'Model':<25} {'Memory':>8} {'Reason':>8} {'Metacog':>8} {'AGI-Score':>10}")
    print(f"  {'-'*6} {'-'*25} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")

    for m in ranked:
        rank_str = f"{m.get('medal','')} {m['rank']}"
        print(
            f"  {rank_str:<6} "
            f"{m['model_name'][:25]:<25} "
            f"{m['memory_score']:>7.1f}% "
            f"{m['reasoning_score']:>7.1f}% "
            f"{m['metacognition_score']:>7.1f}% "
            f"  {m['agi_score']:>7.2f}"
        )

    print(f"{'='*75}\n")


def generate_leaderboard_json(
    models: list[dict],
    output_path: str,
):
    """Save the leaderboard as a JSON file for use in the dashboard."""
    ranked = sort_leaderboard(models)
    
    output = {
        "generated_at": datetime.now().isoformat(),
        "total_models": len(ranked),
        "leaderboard": ranked,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"✅ Leaderboard JSON saved to: {output_path}")
    return output


def generate_leaderboard_markdown(models: list[dict], output_path: Optional[str] = None) -> str:
    """Generate a Markdown leaderboard table (for README / GitHub Pages)."""
    ranked = sort_leaderboard(models)
    
    lines = [
        "## AGI-Bench Leaderboard",
        "",
        f"*Last updated: {datetime.now().strftime('%Y-%m-%d')}*",
        "",
        "| Rank | System | Memory | Reasoning | Metacognition | AGI-Score |",
        "|------|--------|--------|-----------|---------------|-----------|",
    ]

    for m in ranked:
        medal = m.get("medal", "")
        rank = m["rank"]
        name = m["model_name"]
        lines.append(
            f"| {medal} {rank} "
            f"| {name} "
            f"| {m['memory_score']:.1f} "
            f"| {m['reasoning_score']:.1f} "
            f"| {m['metacognition_score']:.1f} "
            f"| **{m['agi_score']:.2f}** |"
        )

    markdown = "\n".join(lines)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(markdown)
        print(f"✅ Leaderboard markdown saved to: {output_path}")

    return markdown


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="AGI-Bench Leaderboard Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scoring/leaderboard.py --results results/
  python scoring/leaderboard.py --results results/ --output leaderboard.json --markdown
        """
    )
    parser.add_argument("--results", default="results/", help="Directory containing result JSON files")
    parser.add_argument("--output", default="leaderboard.json", help="Output leaderboard JSON path")
    parser.add_argument("--markdown", action="store_true", help="Also generate Markdown table")
    parser.add_argument("--top", type=int, default=20, help="Show top N models")
    args = parser.parse_args()

    models = load_results_from_dir(args.results)
    if not models:
        print(f"❌ No result files found in: {args.results}")
        exit(1)

    print_leaderboard(models, top_n=args.top)
    generate_leaderboard_json(models, args.output)

    if args.markdown:
        md_path = args.output.replace(".json", ".md")
        generate_leaderboard_markdown(models, md_path)
