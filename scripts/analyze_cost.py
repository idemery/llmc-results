#!/usr/bin/env python3
"""Cost / latency / efficiency analysis (Step 3 of NEXT_STEPS.md).

Computes, per (model x strategy) and per model (pooled over strategies):
latency, token usage, thinking-overhead ratio, tokens WASTED on parse-failed
calls (predicted_label None with error None, i.e. truncation/format failures),
plus per-model F2 (record-level, exclude policy) and an efficiency metric
(F2 per 1M output tokens). Also emits a truncation-cost table sorted by
wasted fraction.

NOTE: cost_usd is 0 for self-hosted (vLLM/ollama) models, so tokens and
latency are the cost proxies throughout.

Usage:
    .venv/bin/python scripts/analyze_cost.py
    .venv/bin/python scripts/analyze_cost.py --dataset cvefixes_120 --temperature 0.0
    .venv/bin/python scripts/analyze_cost.py --results-dir results/raw --output-dir results/analysis
"""
import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.aggregator import (
    _resolve_sample,
    load_raw_results,
    load_sample_index,
)
from src.evaluation.metrics import compute_all_metrics

# Canonical strategy display order (fallback: alphabetical after these).
STRATEGY_ORDER = ["zero_shot", "role", "few_shot", "cot", "dataflow", "dataflow_rci"]


def _strategy_key(s: str):
    return (STRATEGY_ORDER.index(s), s) if s in STRATEGY_ORDER else (len(STRATEGY_ORDER), s)


def is_parse_failure(rec) -> bool:
    """Parse failure = no label extracted but the API call itself succeeded."""
    return rec.predicted_label is None and rec.error is None


def summarize(records) -> dict:
    """Aggregate cost/latency/token stats over a list of PredictionRecords."""
    n = len(records)
    latencies = [r.latency_s for r in records if r.latency_s > 0]  # match aggregator policy
    in_toks = [r.input_tokens for r in records]
    out_toks = [r.output_tokens for r in records]
    think_toks = [r.thinking_tokens for r in records]
    total_out = sum(out_toks)
    total_think = sum(think_toks)
    wasted = sum(r.output_tokens for r in records if is_parse_failure(r))
    n_parse_fail = sum(1 for r in records if is_parse_failure(r))
    n_error = sum(1 for r in records if r.error is not None)
    return {
        "n_calls": n,
        "n_parse_fail": n_parse_fail,
        "n_error": n_error,
        "mean_latency_s": statistics.mean(latencies) if latencies else 0.0,
        "median_latency_s": statistics.median(latencies) if latencies else 0.0,
        "mean_input_tok": statistics.mean(in_toks) if in_toks else 0.0,
        "mean_output_tok": statistics.mean(out_toks) if out_toks else 0.0,
        "mean_thinking_tok": statistics.mean(think_toks) if think_toks else 0.0,
        "total_output_tok": total_out,
        "total_thinking_tok": total_think,
        "thinking_ratio": (total_think / total_out) if total_out > 0 else 0.0,
        "wasted_tok": wasted,
        "wasted_frac": (wasted / total_out) if total_out > 0 else 0.0,
        "total_cost_usd": sum(r.cost_usd for r in records),
    }


def record_level_f2(records, sample_index, id_to_stems) -> dict:
    """Record-level F2 with the exclude policy: records whose predicted_label is
    None (parse failures and API errors) are excluded from y_true/y_pred."""
    y_true, y_pred = [], []
    unresolved = 0
    for r in records:
        if r.predicted_label is None:
            continue
        s = _resolve_sample(sample_index, id_to_stems, r.dataset, r.sample_id)
        if s is None:
            unresolved += 1
            continue
        y_true.append(s.label)
        y_pred.append(r.predicted_label)
    m = compute_all_metrics(y_true, y_pred)
    m["n_unresolved"] = unresolved
    return m


def main():
    parser = argparse.ArgumentParser(description="Cost/latency/efficiency analysis")
    parser.add_argument("--results-dir", default="results/raw")
    parser.add_argument("--samples-dir", default="data/samples")
    parser.add_argument("--output-dir", default="results/analysis")
    parser.add_argument("--dataset", default="cvefixes_120")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    print(f"Loading raw results from {args.results_dir}...")
    records = load_raw_results(args.results_dir)
    records = [
        r for r in records
        if r.dataset == args.dataset and r.temperature == args.temperature
    ]
    if not records:
        print(f"No records for dataset={args.dataset} temperature={args.temperature}")
        return

    sample_index = load_sample_index(args.samples_dir)
    id_to_stems: dict[str, set] = defaultdict(set)
    for (stem, sid) in sample_index:
        id_to_stems[sid].add(stem)

    by_ms: dict[tuple, list] = defaultdict(list)
    by_m: dict[str, list] = defaultdict(list)
    for r in records:
        by_ms[(r.model, r.prompt_strategy)].append(r)
        by_m[r.model].append(r)

    models = sorted(by_m)
    strategies = sorted({s for (_, s) in by_ms}, key=_strategy_key)
    print(f"Filtered: {len(records)} records | dataset={args.dataset} "
          f"temp={args.temperature} | {len(models)} models x {len(strategies)} strategies")

    # ---- Per (model x strategy) ----
    ms_rows = []
    for (model, strat) in sorted(by_ms, key=lambda k: (k[0], _strategy_key(k[1]))):
        stats = summarize(by_ms[(model, strat)])
        ms_rows.append({"model": model, "strategy": strat, **stats})

    # ---- Per model, pooled over strategies ----
    model_rows = []
    for model in models:
        recs = by_m[model]
        stats = summarize(recs)
        f2m = record_level_f2(recs, sample_index, id_to_stems)
        eff = (f2m["f2"] / (stats["total_output_tok"] / 1e6)
               if stats["total_output_tok"] > 0 else 0.0)
        model_rows.append({
            "model": model,
            "strategy": "ALL",
            **stats,
            "f2": f2m["f2"],
            "recall": f2m["recall"],
            "n_eval_records": f2m["n_samples"],
            "efficiency_f2_per_1m_out_tok": eff,
        })

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- CSV ----
    csv_path = out_dir / "cost_efficiency.csv"
    fieldnames = [
        "model", "strategy", "n_calls", "n_parse_fail", "n_error",
        "mean_latency_s", "median_latency_s",
        "mean_input_tok", "mean_output_tok", "mean_thinking_tok",
        "total_output_tok", "total_thinking_tok", "thinking_ratio",
        "wasted_tok", "wasted_frac", "total_cost_usd",
        "f2", "recall", "n_eval_records", "efficiency_f2_per_1m_out_tok",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        w.writeheader()
        for row in ms_rows + model_rows:
            out = dict(row)
            for k in ("mean_latency_s", "median_latency_s", "mean_input_tok",
                      "mean_output_tok", "mean_thinking_tok"):
                out[k] = round(out[k], 2)
            for k in ("thinking_ratio", "wasted_frac", "total_cost_usd"):
                out[k] = round(out[k], 4)
            if "efficiency_f2_per_1m_out_tok" in out:
                out["efficiency_f2_per_1m_out_tok"] = round(
                    out["efficiency_f2_per_1m_out_tok"], 3)
            w.writerow(out)

    # ---- Markdown ----
    md = []
    md.append("# Cost / Latency / Efficiency Analysis\n")
    md.append(f"Dataset: `{args.dataset}` | Temperature: {args.temperature} | "
              f"Records: {len(records)} | Models: {len(models)} | "
              f"Strategies: {len(strategies)}\n")
    md.append("> **Note:** `cost_usd` is 0 for self-hosted (vLLM/ollama) models — "
              "tokens and latency are the cost proxies. "
              "Parse failures = `predicted_label` None with `error` None; their "
              "output tokens are counted as WASTED (paid for, no usable label). "
              "F2 is record-level with the exclude policy (unparseable records "
              "dropped from y_true/y_pred), pooled over all strategies.\n")

    md.append("## Per model x strategy\n")
    md.append("| Model | Strategy | Calls | Lat mean (s) | Lat med (s) | "
              "In tok (mean) | Out tok (mean) | Think tok (mean) | "
              "Out tok (total) | Think ratio | Wasted tok | Wasted frac |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in ms_rows:
        md.append(
            f"| {r['model']} | {r['strategy']} | {r['n_calls']} | "
            f"{r['mean_latency_s']:.1f} | {r['median_latency_s']:.1f} | "
            f"{r['mean_input_tok']:.0f} | {r['mean_output_tok']:.0f} | "
            f"{r['mean_thinking_tok']:.0f} | {r['total_output_tok']:,} | "
            f"{r['thinking_ratio']:.2f} | {r['wasted_tok']:,} | "
            f"{r['wasted_frac']:.1%} |")

    md.append("\n## Per model (pooled over strategies), sorted by efficiency\n")
    md.append("| Model | Calls | Lat mean (s) | Out tok (total) | Think ratio | "
              "Wasted frac | F2 | Recall | Eval recs | F2 / 1M out tok |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(model_rows, key=lambda x: -x["efficiency_f2_per_1m_out_tok"]):
        md.append(
            f"| {r['model']} | {r['n_calls']} | {r['mean_latency_s']:.1f} | "
            f"{r['total_output_tok']:,} | {r['thinking_ratio']:.2f} | "
            f"{r['wasted_frac']:.1%} | {r['f2']:.3f} | {r['recall']:.3f} | "
            f"{r['n_eval_records']} | {r['efficiency_f2_per_1m_out_tok']:.2f} |")

    md.append("\n## Truncation cost (wasted output tokens on parse-failed calls)\n")
    md.append("| Model | Parse fails | Calls | Wasted tok | Out tok (total) | Wasted frac |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for r in sorted(model_rows, key=lambda x: -x["wasted_frac"]):
        md.append(
            f"| {r['model']} | {r['n_parse_fail']} | {r['n_calls']} | "
            f"{r['wasted_tok']:,} | {r['total_output_tok']:,} | "
            f"{r['wasted_frac']:.1%} |")
    md.append("")

    md_path = out_dir / "cost_efficiency.md"
    md_path.write_text("\n".join(md), encoding="utf-8")

    # ---- Console summary ----
    print("\nNote: cost_usd is 0 for self-hosted models; tokens + latency are the cost proxies.")
    print("\nTop 5 by efficiency (F2 per 1M output tokens, pooled over strategies):")
    print(f"{'Model':<45} {'F2':>6} {'Out tok':>12} {'F2/1M out':>10}")
    print("-" * 78)
    for r in sorted(model_rows, key=lambda x: -x["efficiency_f2_per_1m_out_tok"])[:5]:
        print(f"{r['model'][:44]:<45} {r['f2']:>6.3f} "
              f"{r['total_output_tok']:>12,} {r['efficiency_f2_per_1m_out_tok']:>10.2f}")

    print("\nTop 3 by wasted fraction (truncation cost):")
    print(f"{'Model':<45} {'Fails':>6} {'Wasted tok':>12} {'Wasted %':>9}")
    print("-" * 78)
    for r in sorted(model_rows, key=lambda x: -x["wasted_frac"])[:3]:
        print(f"{r['model'][:44]:<45} {r['n_parse_fail']:>6} "
              f"{r['wasted_tok']:>12,} {r['wasted_frac']:>8.1%}")

    print(f"\nWritten: {md_path}")
    print(f"Written: {csv_path}")


if __name__ == "__main__":
    main()
