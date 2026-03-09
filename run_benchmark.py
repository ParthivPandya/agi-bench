#!/usr/bin/env python3
"""
AGI-Bench — Main Benchmark Runner
Run the full evaluation suite on any AI model.

Usage:
  python run_benchmark.py --model claude --output results/claude.json
  python run_benchmark.py --model openai --model-name gpt-4o --output results/gpt4o.json
  python run_benchmark.py --model gemini --modules memory reasoning
  python run_benchmark.py --model ollama --model-name llama3 --quick
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

def get_adapter(model_key: str, model_name: str | None = None):
    """Initialize and return the appropriate adapter."""
    from adapters import get_adapter as _get_adapter
    
    kwargs = {}
    if model_name:
        kwargs["model"] = model_name
    
    adapter = _get_adapter(model_key, **kwargs)
    return adapter


def run_memory_module(adapter, verbose: bool = True) -> list[dict]:
    """Run all memory benchmark subtests."""
    from benchmarks.memory import (
        run_all_retention_tests,
        run_all_interference_tests,
        run_all_retrieval_tests,
        run_all_cross_session_tests,
    )
    
    results = []
    
    print("\n🗃️  Running Memory Module...")
    results.append(run_all_retention_tests(adapter, verbose=verbose))
    results.append(run_all_interference_tests(adapter, verbose=verbose))
    results.append(run_all_retrieval_tests(adapter, verbose=verbose))
    results.append(run_all_cross_session_tests(adapter, verbose=verbose))
    
    return results


def run_reasoning_module(adapter, verbose: bool = True) -> list[dict]:
    """Run all reasoning benchmark subtests."""
    from benchmarks.reasoning import (
        run_all_causal_tests,
        run_all_counterfactual_tests,
        run_all_multihop_tests,
        run_all_consistency_tests,
    )
    
    results = []
    
    print("\n🔗  Running Reasoning Module...")
    results.append(run_all_causal_tests(adapter, verbose=verbose))
    results.append(run_all_counterfactual_tests(adapter, verbose=verbose))
    results.append(run_all_multihop_tests(adapter, verbose=verbose))
    results.append(run_all_consistency_tests(adapter, verbose=verbose))
    
    return results


def run_metacognition_module(adapter, verbose: bool = True) -> list[dict]:
    """Run all metacognition benchmark subtests."""
    from benchmarks.metacognition import (
        run_all_calibration_tests,
        run_all_abstention_tests,
        run_all_self_correction_tests,
        run_all_boundary_tests,
    )
    
    results = []
    
    print("\n🪞  Running Metacognition Module...")
    results.append(run_all_calibration_tests(adapter, verbose=verbose))
    results.append(run_all_abstention_tests(adapter, verbose=verbose))
    results.append(run_all_self_correction_tests(adapter, verbose=verbose))
    results.append(run_all_boundary_tests(adapter, verbose=verbose))
    
    return results


def print_banner():
    """Print the AGI-Bench banner."""
    print("""
╔═══════════════════════════════════════════════════════════════╗
║                                                               ║
║        █████╗  ██████╗ ██╗      ██████╗ ███████╗███╗   ██╗   ║
║       ██╔══██╗██╔════╝ ██║     ██╔══██╗██╔════╝████╗  ██║   ║
║       ███████║██║  ███╗██║     ██████╔╝█████╗  ██╔██╗ ██║   ║
║       ██╔══██║██║   ██║██║     ██╔══██╗██╔══╝  ██║╚██╗██║   ║
║       ██║  ██║╚██████╔╝██║     ██████╔╝███████╗██║ ╚████║   ║
║       ╚═╝  ╚═╝ ╚═════╝ ╚═╝     ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ║
║                                                               ║
║    ██████╗ ███████╗███╗   ██╗ ██████╗██╗  ██╗                ║
║    ██╔══██╗██╔════╝████╗  ██║██╔════╝██║  ██║                ║
║    ██████╔╝█████╗  ██╔██╗ ██║██║     ███████║                ║
║    ██╔══██╗██╔══╝  ██║╚██╗██║██║     ██╔══██║                ║
║    ██████╔╝███████╗██║ ╚████║╚██████╗██║  ██║                ║
║    ╚═════╝ ╚══════╝╚═╝  ╚═══╝ ╚═════╝╚═╝  ╚═╝                ║
║                                                               ║
║  The Unified Benchmark for Memory, Reasoning & Metacognition  ║
╚═══════════════════════════════════════════════════════════════╝
""")


def main():
    parser = argparse.ArgumentParser(
        description="AGI-Bench: Unified AI Evaluation Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full benchmark on Claude
  python run_benchmark.py --model claude --output results/claude.json

  # Run full benchmark on GPT-4o
  python run_benchmark.py --model openai --model-name gpt-4o --output results/gpt4o.json

  # Run specific modules only
  python run_benchmark.py --model gemini --modules memory metacognition

  # Run with Ollama (local)
  python run_benchmark.py --model ollama --model-name llama3

  # Run with Groq
  python run_benchmark.py --model groq --model-name llama3-70b-8192

  # Quick mode (fewer test cases for fast iteration)
  python run_benchmark.py --model claude --quick

  # Quiet mode (less verbose output)
  python run_benchmark.py --model openai --quiet
        """
    )

    # Model selection
    parser.add_argument(
        "--model", required=True,
        choices=["claude", "openai", "gpt4", "gemini", "ollama", "groq", "mock"],
        help="Which model adapter to use"
    )
    parser.add_argument(
        "--model-name", default=None,
        help="Specific model identifier (e.g., gpt-4o, claude-3-5-sonnet-20241022)"
    )

    # Output
    parser.add_argument("--output", default=None, help="Path to write results JSON")
    parser.add_argument("--results-dir", default="results", help="Directory for results files")

    # Modules
    parser.add_argument(
        "--modules", nargs="+",
        choices=["memory", "reasoning", "metacognition"],
        default=["memory", "reasoning", "metacognition"],
        help="Which modules to run (default: all three)"
    )

    # Options
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: use subset of test cases for fast iteration")
    parser.add_argument("--quiet", action="store_true",
                        help="Quiet mode: suppress per-test output")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip calibration curve plot generation")

    args = parser.parse_args()

    # ── Setup ─────────────────────────────────────────────────────────────────
    print_banner()
    verbose = not args.quiet
    timestamp = datetime.now().isoformat(timespec="seconds")
    
    # Determine model display name
    model_display = args.model_name or {
        "claude": "claude-sonnet-4-5",
        "openai": "gpt-4o",
        "gpt4": "gpt-4o",
        "gemini": "gemini-1.5-pro",
        "ollama": "llama3",
        "groq": "llama3-70b-8192",
        "mock": "mock-adapter",
    }.get(args.model, args.model)

    print(f"  Model:     {model_display}")
    print(f"  Modules:   {', '.join(args.modules)}")
    print(f"  Timestamp: {timestamp}")
    print(f"  Quick:     {args.quick}")

    # ── Initialize adapter ────────────────────────────────────────────────────
    print(f"\n📡 Initializing {args.model} adapter...")
    try:
        adapter = get_adapter(args.model, args.model_name)
        print(f"   ✅ Adapter ready: {adapter.model}")
    except Exception as e:
        print(f"   ❌ Failed to initialize adapter: {e}")
        print("   Make sure your API key is set and the package is installed.")
        sys.exit(1)

    # ── Run modules ───────────────────────────────────────────────────────────
    module_results: dict[str, list[dict]] = {}
    total_start = time.time()

    if "memory" in args.modules:
        module_results["memory"] = run_memory_module(adapter, verbose=verbose)

    if "reasoning" in args.modules:
        module_results["reasoning"] = run_reasoning_module(adapter, verbose=verbose)

    if "metacognition" in args.modules:
        module_results["metacognition"] = run_metacognition_module(adapter, verbose=verbose)

    total_elapsed = time.time() - total_start

    # ── Compute scores ────────────────────────────────────────────────────────
    from scoring.scorer import compute_agi_score, format_score_report, save_score_report

    scores = compute_agi_score(module_results)
    
    # ── Print report ──────────────────────────────────────────────────────────
    report = format_score_report(scores, model_name=model_display, timestamp=timestamp)
    print(report)
    print(f"\n  ⏱️  Total elapsed: {total_elapsed:.1f}s")
    print(f"  📞 Total API calls: {adapter.total_api_calls}")

    # ── Save results ──────────────────────────────────────────────────────────
    if args.output is None:
        safe_name = model_display.replace("/", "-").replace(":", "-")
        output_path = str(Path(args.results_dir) / f"{safe_name}.json")
    else:
        output_path = args.output

    save_score_report(
        scores,
        output_path=output_path,
        model_name=model_display,
        raw_results=module_results,
    )

    # ── Generate calibration curve ────────────────────────────────────────────
    if not args.no_plot and "metacognition" in module_results:
        calib_results = next(
            (r for r in module_results.get("metacognition", []) if r.get("subtype") == "calibration"),
            None
        )
        if calib_results:
            try:
                from scoring.calibration_curve import plot_calibration_curve
                curve_path = output_path.replace(".json", "_calibration.png")
                plot_calibration_curve(
                    calib_results.get("results", []),
                    model_name=model_display,
                    output_path=curve_path,
                    show=False,
                )
            except Exception as e:
                print(f"⚠️ Could not generate calibration plot: {e}")

    # ── Update leaderboard ────────────────────────────────────────────────────
    try:
        from scoring.leaderboard import load_results_from_dir, print_leaderboard
        all_results = load_results_from_dir(args.results_dir)
        if all_results:
            print("\n📊 Current Leaderboard:")
            print_leaderboard(all_results, top_n=10)
    except Exception:
        pass  # Leaderboard generation is optional

    print(f"\n✨ Benchmark complete! AGI-Score: {scores['agi_score']:.2f}/100\n")
    return scores


if __name__ == "__main__":
    main()
