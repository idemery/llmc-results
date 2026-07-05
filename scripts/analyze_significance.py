#!/usr/bin/env python3
"""Statistical significance analysis: F2 bootstrap CIs + pairwise McNemar exact tests.

Step 1 of NEXT_STEPS.md (statistical rigor).

For every (model x strategy) cell on one dataset/temperature slice:
  - 95% bootstrap CI for F2 (via src.evaluation.metrics.compute_metrics_with_ci).
  - Pairwise McNemar EXACT tests (scipy.stats.binomtest on discordant pairs,
    two-sided) on per-sample correctness (correct = aggregated predicted_label ==
    ground-truth label):
      (a) all strategy pairs WITHIN each model   -> significance_strategies.csv/.md
      (b) all model pairs WITHIN each strategy   -> significance_models.csv/.md
    Each pair is compared only on the intersection of samples parsed by BOTH
    sides. Holm-Bonferroni correction is applied within each family
    ((a) per model, (b) per strategy).

Parse-failure policy (matches src/evaluation/aggregator.py):
  A parse failure is predicted_label None with error None. Under the default
  "exclude" policy such samples are dropped from y_true/y_pred and the
  parse_failure_rate is reported separately. The fail-as-negative sensitivity
  table (parse failures counted as predicted_label=0) is ALWAYS written to
  f2_ci_fail_as_negative.csv; --policy only selects which policy the McNemar
  tests (and f2_ci.csv/.md) use.

Outputs (in --output-dir, default results/analysis/):
  f2_ci.csv, f2_ci.md
  significance_strategies.csv, significance_strategies.md
  significance_models.csv, significance_models.md
  f2_ci_fail_as_negative.csv

Usage:
    .venv/bin/python scripts/analyze_significance.py
    .venv/bin/python scripts/analyze_significance.py --dataset cvefixes_120 --temperature 0.0
    .venv/bin/python scripts/analyze_significance.py --policy fail-as-negative
"""
import argparse
import csv
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scipy.stats import binomtest

from src.evaluation.aggregator import (
    load_raw_results,
    load_sample_index,
    _resolve_sample,
)
from src.evaluation.metrics import compute_metrics_with_ci, majority_vote

ALPHA = 0.05


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------

def build_cells(records, sample_index, id_to_stems, dataset, temperature, policy):
    """Group filtered records into per-(model, strategy) cells.

    Returns:
        cells: dict[(model, strategy)] -> {
            "labels":  {sample_id: aggregated predicted label (0/1) or None},
            "truth":   {sample_id: ground-truth label},
            "n_records": int, "n_parse_fail": int,
        }
    Aggregation across repetitions uses majority_vote (same as aggregator.py).
    Under policy="fail-as-negative", record-level parse failures
    (predicted_label None, error None) are counted as 0 before voting.
    """
    votes = defaultdict(lambda: defaultdict(list))
    n_records = defaultdict(int)
    n_parse_fail = defaultdict(int)

    for r in records:
        if r.dataset != dataset or r.temperature != temperature:
            continue
        key = (r.model, r.prompt_strategy)
        label = r.predicted_label
        is_parse_fail = label is None and r.error is None
        if is_parse_fail:
            n_parse_fail[key] += 1
            if policy == "fail-as-negative":
                label = 0
        votes[key][r.sample_id].append(label)
        n_records[key] += 1

    cells = {}
    for key, per_sample in votes.items():
        labels, truth = {}, {}
        for sid, vs in per_sample.items():
            sample = _resolve_sample(sample_index, id_to_stems, dataset, sid)
            if sample is None:
                continue
            labels[sid] = majority_vote(vs)
            truth[sid] = sample.label
        cells[key] = {
            "labels": labels,
            "truth": truth,
            "n_records": n_records[key],
            "n_parse_fail": n_parse_fail[key],
        }
    return cells


def cell_metrics(cell):
    """F2/F1/etc + bootstrap CIs for one cell, excluding None aggregated labels."""
    y_true, y_pred = [], []
    for sid, pred in cell["labels"].items():
        if pred is None:
            continue
        y_true.append(cell["truth"][sid])
        y_pred.append(pred)
    m = compute_metrics_with_ci(y_true, y_pred)
    m["parse_failure_rate"] = round(
        cell["n_parse_fail"] / max(cell["n_records"], 1), 4
    )
    return m


def correctness(cell):
    """{sample_id: bool} for samples with a non-None aggregated label."""
    return {
        sid: int(pred == cell["truth"][sid])
        for sid, pred in cell["labels"].items()
        if pred is not None
    }


# ---------------------------------------------------------------------------
# McNemar exact + Holm-Bonferroni
# ---------------------------------------------------------------------------

def mcnemar_exact(corr_a, corr_b):
    """Exact two-sided McNemar test on the intersection of parsed samples.

    Returns (n_common, b, c, p) where b = A correct & B wrong,
    c = A wrong & B correct. p = 1.0 when there are no discordant pairs.
    """
    common = corr_a.keys() & corr_b.keys()
    b = sum(1 for s in common if corr_a[s] and not corr_b[s])
    c = sum(1 for s in common if not corr_a[s] and corr_b[s])
    n_disc = b + c
    p = binomtest(b, n_disc, 0.5, alternative="two-sided").pvalue if n_disc else 1.0
    return len(common), b, c, float(p)


def holm_bonferroni(p_values):
    """Holm step-down adjusted p-values (same order as input)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * p_values[i])
        running_max = max(running_max, adj)
        adjusted[i] = running_max
    return adjusted


def run_pairwise_family(cells, family_keys, pair_keys, fixed_is_model):
    """McNemar tests for every pair of `pair_keys` within each of `family_keys`.

    fixed_is_model=True  -> family = model, pairs = strategies (family (a)).
    fixed_is_model=False -> family = strategy, pairs = models   (family (b)).
    Holm correction is applied within each family. Returns list of row dicts.
    """
    rows = []
    for fam in family_keys:
        fam_rows, fam_p = [], []
        for a, b in combinations(pair_keys, 2):
            key_a = (fam, a) if fixed_is_model else (a, fam)
            key_b = (fam, b) if fixed_is_model else (b, fam)
            if key_a not in cells or key_b not in cells:
                continue
            ca, cb = correctness(cells[key_a]), correctness(cells[key_b])
            n_common, disc_b, disc_c, p = mcnemar_exact(ca, cb)
            acc_a = sum(ca[s] for s in ca.keys() & cb.keys())
            acc_b = sum(cb[s] for s in ca.keys() & cb.keys())
            fam_rows.append({
                ("model" if fixed_is_model else "strategy"): fam,
                ("strategy_a" if fixed_is_model else "model_a"): a,
                ("strategy_b" if fixed_is_model else "model_b"): b,
                "n_common": n_common,
                "acc_a": round(acc_a / n_common, 4) if n_common else 0.0,
                "acc_b": round(acc_b / n_common, 4) if n_common else 0.0,
                "n_discordant": disc_b + disc_c,
                "a_only_correct": disc_b,
                "b_only_correct": disc_c,
                "p_raw": p,
            })
            fam_p.append(p)
        for row, p_h in zip(fam_rows, holm_bonferroni(fam_p)):
            row["p_holm"] = p_h
            row["significant"] = p_h < ALPHA
        rows.extend(fam_rows)
    return rows


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def write_csv(path, rows, columns):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in columns})


def fmt(v):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def write_md_table(f, rows, columns, headers=None):
    headers = headers or columns
    f.write("| " + " | ".join(headers) + " |\n")
    f.write("|" + "|".join("---" for _ in headers) + "|\n")
    for r in rows:
        f.write("| " + " | ".join(fmt(r.get(c, "")) for c in columns) + " |\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def f2_table_rows(cells):
    rows = []
    for (model, strategy), cell in cells.items():
        m = cell_metrics(cell)
        rows.append({
            "model": model,
            "strategy": strategy,
            "n_samples": m["n_samples"],
            "n_vuln": m["n_vuln"],
            "f2": m["f2"],
            "f2_ci_low": m["f2_ci"][0],
            "f2_ci_high": m["f2_ci"][1],
            "f1": m["f1"],
            "f1_ci_low": m["f1_ci"][0],
            "f1_ci_high": m["f1_ci"][1],
            "precision": m["precision"],
            "recall": m["recall"],
            "fpr": m["fpr"],
            "accuracy": m["accuracy"],
            "parse_failure_rate": m["parse_failure_rate"],
        })
    rows.sort(key=lambda r: (-r["f2"], r["model"], r["strategy"]))
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="F2 bootstrap CIs + pairwise McNemar exact significance tests"
    )
    parser.add_argument("--results-dir", default="results/raw")
    parser.add_argument("--samples-dir", default="data/samples")
    parser.add_argument("--output-dir", default="results/analysis")
    parser.add_argument("--dataset", default="cvefixes_120")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--policy", choices=["exclude", "fail-as-negative"],
                        default="exclude",
                        help="Parse-failure policy for the main F2 table and "
                             "McNemar tests (sensitivity table is always written)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw results from {args.results_dir}...")
    records = load_raw_results(args.results_dir)
    sample_index = load_sample_index(args.samples_dir)
    id_to_stems = defaultdict(set)
    for (stem, sid) in sample_index:
        id_to_stems[sid].add(stem)

    cells = build_cells(records, sample_index, id_to_stems,
                        args.dataset, args.temperature, args.policy)
    if not cells:
        print(f"No records for dataset={args.dataset} temperature={args.temperature}")
        return

    models = sorted({m for m, _ in cells})
    strategies = sorted({s for _, s in cells})
    print(f"Dataset={args.dataset} temp={args.temperature} policy={args.policy}: "
          f"{len(models)} models x {len(strategies)} strategies, "
          f"{len(cells)} cells")

    # ---- F2 + CI table (main policy) --------------------------------------
    f2_rows = f2_table_rows(cells)
    f2_cols = ["model", "strategy", "n_samples", "n_vuln", "f2", "f2_ci_low",
               "f2_ci_high", "f1", "f1_ci_low", "f1_ci_high", "precision",
               "recall", "fpr", "accuracy", "parse_failure_rate"]
    write_csv(out_dir / "f2_ci.csv", f2_rows, f2_cols)
    with open(out_dir / "f2_ci.md", "w") as f:
        f.write(f"# F2 with 95% bootstrap CI ({args.dataset}, T={args.temperature}, "
                f"policy={args.policy})\n\n")
        f.write("Sorted by F2 descending. Parse failures "
                f"({'excluded from y_true/y_pred' if args.policy == 'exclude' else 'counted as negative'}); "
                "rate reported per cell.\n\n")
        md_rows = [dict(r, f2_ci=f"[{r['f2_ci_low']:.3f}, {r['f2_ci_high']:.3f}]",
                        f1_ci=f"[{r['f1_ci_low']:.3f}, {r['f1_ci_high']:.3f}]")
                   for r in f2_rows]
        write_md_table(
            f, md_rows,
            ["model", "strategy", "n_samples", "f2", "f2_ci", "f1", "f1_ci",
             "precision", "recall", "fpr", "parse_failure_rate"],
            ["Model", "Strategy", "N", "F2", "F2 95% CI", "F1", "F1 95% CI",
             "Prec", "Recall", "FPR", "ParseFail"],
        )

    # ---- Sensitivity: fail-as-negative F2 table (always written) ----------
    if args.policy == "fail-as-negative":
        sens_cells = cells
    else:
        sens_cells = build_cells(records, sample_index, id_to_stems,
                                 args.dataset, args.temperature,
                                 "fail-as-negative")
    sens_rows = f2_table_rows(sens_cells)
    write_csv(out_dir / "f2_ci_fail_as_negative.csv", sens_rows, f2_cols)

    # ---- McNemar family (a): strategies within model ----------------------
    strat_rows = run_pairwise_family(cells, models, strategies,
                                     fixed_is_model=True)
    strat_rows.sort(key=lambda r: (r["model"], r["p_holm"], r["p_raw"]))
    strat_cols = ["model", "strategy_a", "strategy_b", "n_common", "acc_a",
                  "acc_b", "n_discordant", "a_only_correct", "b_only_correct",
                  "p_raw", "p_holm", "significant"]
    write_csv(out_dir / "significance_strategies.csv", strat_rows, strat_cols)

    # ---- McNemar family (b): models within strategy -----------------------
    model_rows = run_pairwise_family(cells, strategies, models,
                                     fixed_is_model=False)
    model_rows.sort(key=lambda r: (r["strategy"], r["p_holm"], r["p_raw"]))
    model_cols = ["strategy", "model_a", "model_b", "n_common", "acc_a",
                  "acc_b", "n_discordant", "a_only_correct", "b_only_correct",
                  "p_raw", "p_holm", "significant"]
    write_csv(out_dir / "significance_models.csv", model_rows, model_cols)

    def write_sig_md(path, title, rows, cols, family_col):
        n_sig = sum(r["significant"] for r in rows)
        with open(path, "w") as f:
            f.write(f"# {title} ({args.dataset}, T={args.temperature}, "
                    f"policy={args.policy})\n\n")
            f.write("Exact McNemar test (two-sided binomial on discordant "
                    "pairs), computed on the intersection of samples parsed "
                    "by both sides; Holm-Bonferroni within each "
                    f"{family_col}.\n\n")
            f.write(f"**{n_sig} / {len(rows)} pairs significant after Holm "
                    f"correction (alpha={ALPHA}).**\n\n")
            sig = [r for r in rows if r["significant"]]
            if sig:
                f.write("## Significant pairs\n\n")
                write_md_table(f, sig, cols)
                f.write("\n")
            f.write("## All pairs\n\n")
            write_md_table(f, rows, cols)

    write_sig_md(out_dir / "significance_strategies.md",
                 "Strategy pairs within each model", strat_rows, strat_cols,
                 "model")
    write_sig_md(out_dir / "significance_models.md",
                 "Model pairs within each strategy", model_rows, model_cols,
                 "strategy")

    # ---- Console summary ---------------------------------------------------
    best_by_model = {}
    for r in f2_rows:
        if r["model"] not in best_by_model:
            best_by_model[r["model"]] = r  # f2_rows already sorted by F2 desc
    top5 = sorted(best_by_model.values(), key=lambda r: -r["f2"])[:5]

    print(f"\nTop-5 models by F2 (best strategy per model, policy={args.policy}):")
    print(f"{'Model':<40} {'Strategy':<14} {'F2':<7} {'95% CI':<18} {'ParseFail'}")
    print("-" * 92)
    for r in top5:
        ci = f"[{r['f2_ci_low']:.3f}, {r['f2_ci_high']:.3f}]"
        print(f"{r['model'][:39]:<40} {r['strategy']:<14} {r['f2']:<7.3f} "
              f"{ci:<18} {r['parse_failure_rate']:.3f}")

    n_sig_strat = sum(r["significant"] for r in strat_rows)
    n_sig_model = sum(r["significant"] for r in model_rows)
    print(f"\nSignificant strategy pairs (within model, Holm):  "
          f"{n_sig_strat} / {len(strat_rows)}")
    print(f"Significant model pairs (within strategy, Holm):  "
          f"{n_sig_model} / {len(model_rows)}")
    print(f"\nOutputs written to {out_dir}/")


if __name__ == "__main__":
    main()
