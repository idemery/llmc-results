#!/usr/bin/env python3
"""Compute metrics from raw prediction results.

Usage:
    python scripts/03_compute_metrics.py
    python scripts/03_compute_metrics.py --results-dir results/raw --output-dir results/metrics
    python scripts/03_compute_metrics.py --filter-model claude-opus-4-6
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.aggregator import aggregate_results


def main():
    parser = argparse.ArgumentParser(description="Aggregate raw results into metrics")
    parser.add_argument("--results-dir",  default="results/raw")
    parser.add_argument("--samples-dir",  default="data/samples")
    parser.add_argument("--output-dir",   default="results/metrics")
    parser.add_argument("--filter-model", default=None,
                        help="Only compute metrics for this model")
    args = parser.parse_args()

    print(f"Loading raw results from {args.results_dir}...")
    nested = aggregate_results(
        results_dir=args.results_dir,
        samples_dir=args.samples_dir,
        output_dir=args.output_dir,
    )

    if not nested:
        print("No results found. Have you run 02_run_experiment.py?")
        return

    # Print a summary table
    print(f"\n{'Model':<40} {'Dataset':<20} {'Prompt':<22} {'Temp':<5} {'F2':<7} {'Recall':<8}")
    print("-" * 110)

    for model, datasets in sorted(nested.items()):
        if args.filter_model and args.filter_model not in model:
            continue
        for dataset, prompts in sorted(datasets.items()):
            for prompt, temps in sorted(prompts.items()):
                for temp, result in sorted(temps.items()):
                    m = result["metrics"]
                    print(
                        f"{model[:39]:<40} {dataset[:19]:<20} {prompt[:21]:<22} "
                        f"{temp:<5.1f} {m['f2']:<7.3f} {m['recall']:.3f}"
                    )

    # Per-language breakdown
    # Aggregate (language, model) -> best F2 across all runs for that combo
    lang_model_f2: dict[str, dict[str, list]] = {}
    for model, datasets in nested.items():
        if args.filter_model and args.filter_model not in model:
            continue
        for dataset, prompts in datasets.items():
            for prompt, temps in prompts.items():
                for temp, result in temps.items():
                    for lang, lm in result.get("by_language", {}).items():
                        lang_model_f2.setdefault(lang, {}).setdefault(model, []).append(lm.get("f2", 0))

    if lang_model_f2:
        print(f"\n{'Language':<15} {'Best Model':<40} {'Best F2':<9} {'All Models (avg F2)'}")
        print("-" * 100)
        for lang in sorted(lang_model_f2):
            model_avg = {mo: sum(vs) / len(vs) for mo, vs in lang_model_f2[lang].items()}
            best_model = max(model_avg, key=model_avg.__getitem__)
            best_f2 = model_avg[best_model]
            others = "  ".join(f"{mo[:20]}={v:.3f}" for mo, v in sorted(model_avg.items(), key=lambda x: -x[1]) if mo != best_model)
            print(f"{lang:<15} {best_model[:39]:<40} {best_f2:<9.3f} {others}")

    print(f"\nMetrics written to {args.output_dir}/")


if __name__ == "__main__":
    main()
