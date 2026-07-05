#!/usr/bin/env python3
"""Quantization / serving-engine sensitivity analysis (NEXT_STEPS.md Step 2).

Compares paired model deployments (same weights, different precision or serving
engine) on identical samples: F2/recall/precision deltas, parse-failure-rate
delta, per-sample raw agreement % and Cohen's kappa (on samples parsed by both
sides), and exact McNemar tests on per-sample correctness — per strategy and
pooled across strategies, with Holm correction over the per-strategy p-values
within each pair.

Usage:
    .venv/bin/python scripts/analyze_sensitivity.py
    .venv/bin/python scripts/analyze_sensitivity.py --dataset cvefixes_120 --temperature 0.0
    .venv/bin/python scripts/analyze_sensitivity.py --output-dir results/analysis
"""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scipy.stats import binomtest

from src.evaluation.aggregator import (
    _resolve_sample,
    load_raw_results,
    load_sample_index,
)
from src.evaluation.metrics import compute_all_metrics, majority_vote

# ---------------------------------------------------------------------------
# Comparison pairs (left, right). Deltas are reported as RIGHT - LEFT.
# Edit here to add/remove pairs.
# ---------------------------------------------------------------------------
PAIRS = [
    ("A", "precision (bf16 vs FP8, same engine)",
     "Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.6-35B-A3B-FP8"),
    ("B", "engine+quant (ollama GGUF vs vLLM HF)",
     "qwen3:4b-instruct", "Qwen/Qwen3-4B-Instruct-2507"),
    ("C", "engine (ollama vs vLLM)",
     "gpt-oss:latest", "openai/gpt-oss-120b"),
]

ALPHA = 0.05


def collect_side(records, model):
    """Per strategy: sample-level votes (majority over reps, matching aggregator)
    plus record-level parse-failure counts.

    Returns:
        votes[strategy][sample_id] -> 0 | 1 | None (None = parse failure)
        pf[strategy] -> (n_parse_failures, n_records)
    """
    per_sample = defaultdict(lambda: defaultdict(list))
    pf_counts = defaultdict(lambda: [0, 0])
    for rec in records:
        if rec.model != model:
            continue
        per_sample[rec.prompt_strategy][rec.sample_id].append(rec.predicted_label)
        pf_counts[rec.prompt_strategy][1] += 1
        if rec.predicted_label is None and rec.error is None:
            pf_counts[rec.prompt_strategy][0] += 1

    votes = {
        strat: {sid: majority_vote(labels) for sid, labels in samples.items()}
        for strat, samples in per_sample.items()
    }
    pf = {strat: tuple(c) for strat, c in pf_counts.items()}
    return votes, pf


def side_metrics(votes, truth):
    """Detection metrics over samples with a parsed vote and known ground truth."""
    y_true, y_pred = [], []
    for sid, v in votes.items():
        if v is None or sid not in truth:
            continue
        y_true.append(truth[sid])
        y_pred.append(v)
    return compute_all_metrics(y_true, y_pred)


def cohens_kappa(a, b):
    """Cohen's kappa for two binary label lists. NaN when chance agreement is 1."""
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa1 = sum(a) / n
    pb1 = sum(b) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    if pe >= 1.0:
        return float("nan")
    return (po - pe) / (1 - pe)


def mcnemar_exact(votes_l, votes_r, truth):
    """Exact McNemar test on per-sample correctness (samples parsed by both).

    Returns (b, c, p) with b = left-only correct, c = right-only correct.
    """
    b = c = 0
    for sid in votes_l.keys() & votes_r.keys():
        vl, vr = votes_l[sid], votes_r[sid]
        if vl is None or vr is None or sid not in truth:
            continue
        cl, cr = vl == truth[sid], vr == truth[sid]
        if cl and not cr:
            b += 1
        elif cr and not cl:
            c += 1
    if b + c == 0:
        return b, c, 1.0
    return b, c, binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue


def agreement_stats(votes_l, votes_r):
    """Raw agreement % and kappa over samples parsed by both sides."""
    la, ra = [], []
    for sid in votes_l.keys() & votes_r.keys():
        vl, vr = votes_l[sid], votes_r[sid]
        if vl is None or vr is None:
            continue
        la.append(vl)
        ra.append(vr)
    if not la:
        return 0, float("nan"), float("nan")
    agree = sum(1 for x, y in zip(la, ra) if x == y) / len(la)
    return len(la), agree, cohens_kappa(la, ra)


def holm(pvals, alpha=ALPHA):
    """Holm step-down: returns list of booleans (significant) in input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    sig = [False] * m
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (m - rank):
            sig[i] = True
        else:
            break
    return sig


def compare_pair(votes_l, pf_l, votes_r, pf_r, truth):
    """Rows of comparison stats: one per shared strategy plus a pooled row."""
    strategies = sorted(set(votes_l) & set(votes_r))
    rows = []

    def one_row(level, vl, vr, pfl, pfr, truth_map):
        ml = side_metrics(vl, truth_map)
        mr = side_metrics(vr, truth_map)
        n_both, agree, kappa = agreement_stats(vl, vr)
        b, c, p = mcnemar_exact(vl, vr, truth_map)
        pfr_l = pfl[0] / pfl[1] if pfl[1] else 0.0
        pfr_r = pfr[0] / pfr[1] if pfr[1] else 0.0
        return {
            "level": level,
            "f2_left": ml["f2"], "f2_right": mr["f2"],
            "f2_delta": round(mr["f2"] - ml["f2"], 4),
            "recall_delta": round(mr["recall"] - ml["recall"], 4),
            "precision_delta": round(mr["precision"] - ml["precision"], 4),
            "pfr_left": round(pfr_l, 4), "pfr_right": round(pfr_r, 4),
            "pfr_delta": round(pfr_r - pfr_l, 4),
            "n_both_parsed": n_both,
            "agreement_pct": round(100 * agree, 2) if not math.isnan(agree) else float("nan"),
            "kappa": round(kappa, 4) if not math.isnan(kappa) else float("nan"),
            "mcnemar_b": b, "mcnemar_c": c,
            "mcnemar_p": round(p, 6),
        }

    for strat in strategies:
        rows.append(one_row(strat, votes_l[strat], votes_r[strat],
                            pf_l[strat], pf_r[strat], truth))

    # Pooled: each (strategy, sample) is one unit.
    pooled_l = {f"{s}::{sid}": v for s in strategies for sid, v in votes_l[s].items()}
    pooled_r = {f"{s}::{sid}": v for s in strategies for sid, v in votes_r[s].items()}
    pooled_truth = {f"{s}::{sid}": lab for s in strategies
                    for sid, lab in truth.items()}
    pf_pool_l = (sum(pf_l[s][0] for s in strategies), sum(pf_l[s][1] for s in strategies))
    pf_pool_r = (sum(pf_r[s][0] for s in strategies), sum(pf_r[s][1] for s in strategies))
    rows.append(one_row("POOLED", pooled_l, pooled_r, pf_pool_l, pf_pool_r,
                        pooled_truth))

    # Holm correction over the per-strategy McNemar p-values (pooled excluded).
    strat_rows = [r for r in rows if r["level"] != "POOLED"]
    for r, s in zip(strat_rows, holm([r["mcnemar_p"] for r in strat_rows])):
        r["holm_significant"] = s
    rows[-1]["holm_significant"] = ""
    return rows


def fmt(v, spec=".3f"):
    if isinstance(v, float) and math.isnan(v):
        return "n/a"
    return format(v, spec)


def main():
    parser = argparse.ArgumentParser(
        description="Quantization/engine sensitivity: paired model comparisons")
    parser.add_argument("--results-dir", default="results/raw")
    parser.add_argument("--samples-dir", default="data/samples")
    parser.add_argument("--output-dir",  default="results/analysis")
    parser.add_argument("--dataset",     default="cvefixes_120")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    print(f"Loading raw results from {args.results_dir}...")
    records = [r for r in load_raw_results(args.results_dir)
               if r.dataset == args.dataset and r.temperature == args.temperature]
    print(f"  {len(records)} records for dataset={args.dataset} temp={args.temperature}")

    sample_index = load_sample_index(args.samples_dir)
    id_to_stems = defaultdict(set)
    for (stem, sid) in sample_index:
        id_to_stems[sid].add(stem)

    # Ground truth for every sample id seen in the filtered records.
    truth = {}
    for sid in {r.sample_id for r in records}:
        s = _resolve_sample(sample_index, id_to_stems, args.dataset, sid)
        if s is not None:
            truth[sid] = s.label

    available = {r.model for r in records}
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    md = ["# Quantization / Serving-Engine Sensitivity",
          "",
          f"Dataset: `{args.dataset}` | temperature: {args.temperature} | "
          "deltas are **right − left** | parse failures excluded from metrics "
          "(rate reported separately) | McNemar: exact binomial on per-sample "
          "correctness, samples parsed by both sides | Holm correction across "
          "the per-strategy tests within each pair.",
          ""]
    csv_rows = []
    console = []

    for pair_id, desc, left, right in PAIRS:
        header = f"Pair {pair_id} ({desc}): {left} vs {right}"
        md += [f"## {header}", ""]
        missing = [m for m in (left, right) if m not in available]
        if missing:
            msg = f"SKIPPED (no data for {', '.join(missing)})"
            print(f"\n{header}\n  {msg}")
            md += [f"_{msg}_", ""]
            console.append((pair_id, left, right, None))
            continue

        votes_l, pf_l = collect_side(records, left)
        votes_r, pf_r = collect_side(records, right)
        rows = compare_pair(votes_l, pf_l, votes_r, pf_r, truth)

        md += ["| Strategy | F2 L | F2 R | dF2 | dRecall | dPrec | dPFR | "
               "n both | Agree % | kappa | b/c | McNemar p | Holm sig |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            md.append(
                f"| {r['level']} | {fmt(r['f2_left'])} | {fmt(r['f2_right'])} | "
                f"{fmt(r['f2_delta'], '+.3f')} | {fmt(r['recall_delta'], '+.3f')} | "
                f"{fmt(r['precision_delta'], '+.3f')} | {fmt(r['pfr_delta'], '+.3f')} | "
                f"{r['n_both_parsed']} | {fmt(r['agreement_pct'], '.1f')} | "
                f"{fmt(r['kappa'])} | {r['mcnemar_b']}/{r['mcnemar_c']} | "
                f"{r['mcnemar_p']:.4f} | {r['holm_significant']} |")
            csv_rows.append({"pair": pair_id, "left_model": left,
                             "right_model": right, **r})
        md.append("")

        pooled = rows[-1]
        n_sig = sum(1 for r in rows[:-1] if r["holm_significant"] is True)
        console.append((pair_id, left, right, (pooled, n_sig)))

    md_path = out_dir / "sensitivity_quant_engine.md"
    md_path.write_text("\n".join(md), encoding="utf-8")

    csv_path = out_dir / "sensitivity_quant_engine.csv"
    fieldnames = ["pair", "left_model", "right_model", "level",
                  "f2_left", "f2_right", "f2_delta", "recall_delta",
                  "precision_delta", "pfr_left", "pfr_right", "pfr_delta",
                  "n_both_parsed", "agreement_pct", "kappa",
                  "mcnemar_b", "mcnemar_c", "mcnemar_p", "holm_significant"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\n{'Pair':<5} {'Comparison':<58} {'pooled dF2':<11} "
          f"{'pooled kappa':<13} {'Holm-sig strategies'}")
    print("-" * 110)
    for pair_id, left, right, res in console:
        combo = f"{left} -> {right}"[:57]
        if res is None:
            print(f"{pair_id:<5} {combo:<58} SKIPPED (no data)")
            continue
        pooled, n_sig = res
        print(f"{pair_id:<5} {combo:<58} {fmt(pooled['f2_delta'], '+.4f'):<11} "
              f"{fmt(pooled['kappa'], '.4f'):<13} "
              f"{n_sig}/6 significant after Holm")

    print(f"\nWritten: {md_path}")
    print(f"Written: {csv_path}")


if __name__ == "__main__":
    main()
