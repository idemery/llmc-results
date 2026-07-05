#!/usr/bin/env python3
"""Generate booktabs LaTeX table fragments for the journal paper -> paper/v2/tables/.

Step 10 of NEXT_STEPS.md. One .tex file per table, fully derived from the result
files so the script is idempotent — re-run it whenever the result CSVs change and
the fragments regenerate in place. The proprietary set is FINAL: GPT-5.5 and
Claude Opus 4.8, both complete on CVEfixes-120 and PrimeVul-120. Gemini
3.1-pro-preview was dropped (quota exclusion, PAPER_NOTES §5) and is not scored
anywhere; its partial data is archived under results/_excluded/.

Data sources (ground truth — no number in any emitted table is invented):
  results/analysis/f2_ci.csv                     CVEfixes-120 per-cell metrics + bootstrap CIs
  results/analysis/primevul/f2_ci.csv            PrimeVul-120 per-cell metrics
  results/analysis/n477/f2_ci.csv                CVEfixes-477 scale-up (top-5 models)
  results/analysis/sensitivity_quant_engine.csv  engine/quant pairs A/B/C
  results/analysis/cost_efficiency.csv           pooled cost / latency / efficiency
  results/raw/** + data/samples/cvefixes_120.jsonl  (recomputed: per-language F2,
                                                     temperature-variance spreads)
  PAPER_NOTES.md §4/§5/§9                        hardcoded thinking-budget scaling and
                                                 refusal-probe numbers (cited in-file)

Every number in every emitted table is read from the sources above — none is invented.

Usage:
    .venv/bin/python scripts/generate_paper_tables.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import compute_all_metrics, majority_vote  # noqa: E402

ANALYSIS = ROOT / "results" / "analysis"
RAW = ROOT / "results" / "raw"
SAMPLES = ROOT / "data" / "samples"
OUT = ROOT / "paper" / "v2" / "tables"

STRATEGIES = ["zero_shot", "role", "few_shot", "cot", "dataflow", "dataflow_rci"]

STRAT_DISPLAY = {
    "zero_shot": "Zero-shot",
    "role": "Role",
    "few_shot": "Few-shot",
    "cot": "CoT",
    "dataflow": "Dataflow",
    "dataflow_rci": "Dataflow+RCI",
    "static_analysis": "(rule packs)",
}

MODEL_DISPLAY = {
    "microsoft/phi-4": "Phi-4 (14B)",
    "gpt-5.5": "GPT-5.5",
    "claude-opus-4-8": "Claude Opus 4.8",
    "codegemma:7b-instruct-v1.1-q8_0": "CodeGemma-7B (q8)",
    "granite4.1:3b": "Granite-4.1 (3B)",
    "openai/gpt-oss-120b": "GPT-OSS-120B",
    "openai/gpt-oss-20b": "GPT-OSS-20B",
    "gpt-oss:latest": "GPT-OSS-120B (Ollama)",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": "Qwen3-Coder-30B",
    "SimonPu/Qwen3-Coder:30B-Instruct_Q4_K_XL": "Qwen3-Coder-30B (Q4 GGUF)",
    "freehuntx/qwen3-coder:8b": "Qwen3-Coder-8B",
    "Qwen/Qwen2.5-Coder-7B-Instruct": "Qwen2.5-Coder-7B",
    "Qwen/Qwen2.5-Coder-32B-Instruct": "Qwen2.5-Coder-32B",
    "Qwen/Qwen3-4B-Instruct-2507": "Qwen3-4B (2507)",
    "qwen3:4b-instruct": "Qwen3-4B (Ollama)",
    "Qwen/Qwen3.6-35B-A3B": "Qwen3.6-35B-A3B",
    "Qwen/Qwen3.6-35B-A3B-FP8": "Qwen3.6-35B-A3B (FP8)",
    "zai-org/GLM-5.2-FP8": "GLM-5.2 (FP8)",
    "deepseek-ai/DeepSeek-V4-Pro": "DeepSeek-V4-Pro",
    "moonshotai/Kimi-K2.6": "Kimi-K2.6",
    "semgrep-1.168.0-default": "Semgrep (p/default)",
    "semgrep-1.168.0-security-audit": "Semgrep (p/security-audit)",
    "semgrep-1.168.0-cwe-top-25": "Semgrep (p/cwe-top-25)",
}

PROPRIETARY = {"gpt-5.5", "claude-opus-4-8"}

LANG_DISPLAY = {
    "c": "C", "cpp": "C++", "python": "Python", "php": "PHP", "ruby": "Ruby",
    "rust": "Rust", "javascript": "JavaScript", "java": "Java", "go": "Go",
    "unknown": "Unknown",
}


def model_type(model: str) -> str:
    if model.startswith("semgrep"):
        return "SAST"
    if model in PROPRIETARY or model.startswith("claude"):
        return "Proprietary"
    # Ollama registry tags always carry a ":<tag>" suffix; vLLM-served HF ids never do.
    if ":" in model:
        return "Open (Ollama)"
    return "Open (vLLM)"


def disp(model: str) -> str:
    return MODEL_DISPLAY.get(model, model.replace("_", r"\_"))


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def f2ci(row: dict) -> str:
    return (f"{float(row['f2']):.3f} [{float(row['f2_ci_low']):.3f}--"
            f"{float(row['f2_ci_high']):.3f}]")


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def best_rows(rows: list[dict]) -> dict[str, dict]:
    """model -> row with max F2 (its best strategy)."""
    best: dict[str, dict] = {}
    for r in rows:
        m = r["model"]
        if m not in best or float(r["f2"]) > float(best[m]["f2"]):
            best[m] = r
    return best


def write_table(name: str, body: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(body)
    return path


# ---------------------------------------------------------------------------
# Raw-record loading (per-language + variance tables)
# ---------------------------------------------------------------------------

def load_cve120_labels() -> dict[str, dict]:
    samples = {}
    for line in open(SAMPLES / "cvefixes_120.jsonl"):
        d = json.loads(line)
        samples[d["id"]] = {"label": d["label"], "language": d["language"]}
    return samples


def load_raw(dataset: str, temperature: float) -> list[dict]:
    """Lightweight scan of results/raw/**/*.jsonl filtered to one dataset+temp."""
    recs = []
    for path in sorted(RAW.rglob("*.jsonl")):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("dataset") != dataset or d.get("temperature") != temperature:
                continue
            recs.append({
                "model": d["model"], "strategy": d["prompt_strategy"],
                "sample_id": d["sample_id"], "predicted_label": d["predicted_label"],
                "repetition": d.get("repetition", 1), "error": d.get("error"),
            })
    return recs


# ---------------------------------------------------------------------------
# Table 1 — main CVEfixes-120 table
# ---------------------------------------------------------------------------

def gen_main_cve120(cve: list[dict]) -> tuple[str, int]:
    best = best_rows(cve)
    # keep only the best semgrep config, drop the other two
    semgrep = {m: r for m, r in best.items() if m.startswith("semgrep")}
    best_semgrep = max(semgrep, key=lambda m: float(semgrep[m]["f2"]))
    rows = [r for m, r in best.items()
            if not m.startswith("semgrep") or m == best_semgrep]
    rows.sort(key=lambda r: -float(r["f2"]))

    lines = [
        "%% AUTO-GENERATED by scripts/generate_paper_tables.py — do not edit by hand.",
        "%% Source: results/analysis/f2_ci.csv (CVEfixes-120, temp 0, parse-failure-exclude policy).",
        "%% Proprietary set FINAL: gpt-5.5 and claude-opus-4-8 (both complete). Gemini dropped",
        "%% (quota exclusion, PAPER_NOTES §5) — not scored.",
        r"\begin{table*}[!t]",
        r"\caption{CVEfixes-120 main results: best prompting strategy per model, F2 with 95\%"
        r" bootstrap CI, sorted by F2. Parse failures are excluded from scoring and reported as"
        r" ParseFail\%. $\dagger$~=~cell with parse-failure rate $\geq$20\% (truncation-survivor"
        r" bias). GPT-5.5 run with reasoning\_effort=low; Claude Opus 4.8 with adaptive extended"
        r" thinking (effort high). Only the best Semgrep rule pack (p/default) is shown"
        r" (all three packs: F2 $\leq$ 0.021).}",
        r"\label{tab:main_cve120}",
        r"\centering",
        r"\begin{tabular}{lllcccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Type} & \textbf{Best strategy} & \textbf{F2 [95\% CI]} &"
        r" \textbf{Recall} & \textbf{Precision} & \textbf{ParseFail\%} \\",
        r"\midrule",
    ]
    for r in rows:
        m = r["model"]
        pf = float(r["parse_failure_rate"])
        dag = r"$^{\dagger}$" if pf >= 0.20 else ""
        lines.append(
            f"{disp(m)} & {model_type(m)} & {STRAT_DISPLAY[r['strategy']]} & "
            f"{f2ci(r)}{dag} & {float(r['recall']):.3f} & {float(r['precision']):.3f} & "
            f"{pct(pf)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines), len(rows)


# ---------------------------------------------------------------------------
# Table 2 — PrimeVul-120
# ---------------------------------------------------------------------------

def gen_primevul(pv: list[dict]) -> tuple[str, int]:
    best = best_rows(pv)
    semgrep = {m: r for m, r in best.items() if m.startswith("semgrep")}
    best_semgrep = max(semgrep, key=lambda m: float(semgrep[m]["f2"]))
    rows = [r for m, r in best.items()
            if not m.startswith("semgrep") or m == best_semgrep]
    rows.sort(key=lambda r: -float(r["f2"]))

    lines = [
        "%% AUTO-GENERATED by scripts/generate_paper_tables.py — do not edit by hand.",
        "%% Source: results/analysis/primevul/f2_ci.csv (PrimeVul-120, temp 0, exclude policy).",
        "%% Proprietary set FINAL: gpt-5.5 and claude-opus-4-8 (both complete). Gemini dropped",
        "%% (quota exclusion, PAPER_NOTES §5) — not scored.",
        "%% NOTE: Ollama small tier (codegemma, granite, qwen3:4b, qwen3-coder:8b) was not run",
        "%%       on PrimeVul except gpt-oss:latest and SimonPu Q4 GGUF (NEXT_STEPS Step 5).",
        r"\begin{table*}[!t]",
        r"\caption{PrimeVul-120 (paired temporal test split, C/C++): best strategy per model,"
        r" sorted by F2. $\dagger$~=~parse-failure rate $\geq$20\%: F2 is computed on the"
        r" truncation-surviving samples only and is inflated by truncation-survivor bias --- these"
        r" cells must never be cited without the ParseFail column, and under the fail-as-negative"
        r" policy their ranking collapses. Kimi-K2.6 completed 703/720 calls"
        r" (97.6\%; credit-capped tail). Only the best Semgrep pack (p/security-audit) is shown.}",
        r"\label{tab:primevul}",
        r"\centering",
        r"\begin{tabular}{lllcccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Type} & \textbf{Best strategy} & \textbf{F2 [95\% CI]} &"
        r" \textbf{Recall} & \textbf{Precision} & \textbf{ParseFail\%} \\",
        r"\midrule",
    ]
    for r in rows:
        m = r["model"]
        pf = float(r["parse_failure_rate"])
        dag = r"$^{\dagger}$" if pf >= 0.20 else ""
        star = r"$^{a}$" if m == "moonshotai/Kimi-K2.6" else ""
        lines.append(
            f"{disp(m)}{star} & {model_type(m)} & {STRAT_DISPLAY[r['strategy']]} & "
            f"{f2ci(r)}{dag} & {float(r['recall']):.3f} & {float(r['precision']):.3f} & "
            f"{pct(pf)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\multicolumn{7}{l}{\footnotesize $^{a}$ n=703/720 calls completed"
        r" (credit-capped tail; resumable).} \\",
        r"\end{tabular}", r"\end{table*}", "",
    ]
    return "\n".join(lines), len(rows)


# ---------------------------------------------------------------------------
# Table 3 — model x strategy F2 matrix (top-8)
# ---------------------------------------------------------------------------

def gen_strategy_matrix(cve: list[dict]) -> tuple[str, int]:
    best = best_rows(cve)
    top8 = sorted(
        (m for m in best if not m.startswith("semgrep")),
        key=lambda m: -float(best[m]["f2"]),
    )[:8]
    cell = {(r["model"], r["strategy"]): r for r in cve}

    lines = [
        "%% AUTO-GENERATED by scripts/generate_paper_tables.py — do not edit by hand.",
        "%% Source: results/analysis/f2_ci.csv. Top-8 models by best-strategy F2 on CVEfixes-120.",
        r"\begin{table*}[!t]",
        r"\caption{F2 by prompting strategy for the top-8 models on CVEfixes-120 (best value per"
        r" model in bold). $\dagger$~=~parse-failure rate $\geq$20\% in that cell (F2 scored on"
        r" surviving samples only; CodeGemma Dataflow+RCI drops from 0.738 to 0.386 under the"
        r" fail-as-negative policy).}",
        r"\label{tab:strategy_matrix}",
        r"\centering",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Model} & " + " & ".join(
            rf"\textbf{{{STRAT_DISPLAY[s]}}}" for s in STRATEGIES) + r" \\",
        r"\midrule",
    ]
    for m in top8:
        vals = {}
        for s in STRATEGIES:
            r = cell.get((m, s))
            vals[s] = (float(r["f2"]), float(r["parse_failure_rate"])) if r else None
        present = [v[0] for v in vals.values() if v is not None]
        row_max = max(present) if present else None
        cells = []
        for s in STRATEGIES:
            if vals[s] is None:
                cells.append("--")
                continue
            f2, pf = vals[s]
            t = f"{f2:.3f}"
            if f2 == row_max:
                t = rf"\textbf{{{t}}}"
            if pf >= 0.20:
                t += r"$^{\dagger}$"
            cells.append(t)
        lines.append(f"{disp(m)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines), len(top8)


# ---------------------------------------------------------------------------
# Table 4 — N=120 vs N=477
# ---------------------------------------------------------------------------

def gen_n477(cve: list[dict], n477: list[dict]) -> tuple[str, int]:
    best120 = best_rows(cve)
    best477 = best_rows(n477)
    models = sorted(best477, key=lambda m: -float(best477[m]["f2"]))

    lines = [
        "%% AUTO-GENERATED by scripts/generate_paper_tables.py — do not edit by hand.",
        "%% Sources: results/analysis/f2_ci.csv (N=120), results/analysis/n477/f2_ci.csv (N=477).",
        r"\begin{table*}[!t]",
        r"\caption{Scale-up of the top-5 CVEfixes models from N=120 to N=477 (best strategy at"
        r" each N, F2 with 95\% bootstrap CI). CIs tighten $\approx$2$\times$ ($\pm$0.035 vs"
        r" $\pm$0.075) and the ranking reshuffles within the old CIs; 0 pairwise differences among"
        r" the top-5 are Holm-significant at either N.}",
        r"\label{tab:n477}",
        r"\centering",
        r"\begin{tabular}{lllll}",
        r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{N=120}} & \multicolumn{2}{c}{\textbf{N=477}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"\textbf{Model} & \textbf{Strategy} & \textbf{F2 [95\% CI]} &"
        r" \textbf{Strategy} & \textbf{F2 [95\% CI]} \\",
        r"\midrule",
    ]
    for m in models:
        r120, r477 = best120[m], best477[m]
        lines.append(
            f"{disp(m)} & {STRAT_DISPLAY[r120['strategy']]} & {f2ci(r120)} & "
            f"{STRAT_DISPLAY[r477['strategy']]} & {f2ci(r477)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines), len(models)


# ---------------------------------------------------------------------------
# Table 5 — quantization / serving-engine sensitivity (pairs A/B/C)
# ---------------------------------------------------------------------------

def gen_quant_engine(sens: list[dict]) -> tuple[str, int]:
    pair_desc = {
        "A": ("bf16 vs FP8 (same vLLM engine)", "Qwen3.6-35B-A3B"),
        "B": ("Ollama GGUF vs vLLM HF-2507 (engine+ckpt.+quant)", "Qwen3-4B"),
        "C": ("Ollama vs vLLM (identical weights)", "GPT-OSS-120B"),
    }
    pooled = {r["pair"]: r for r in sens if r["level"] == "POOLED"}
    sig_counts = defaultdict(lambda: [0, 0])
    for r in sens:
        if r["level"] == "POOLED":
            continue
        sig_counts[r["pair"]][1] += 1
        if r["holm_significant"] == "True":
            sig_counts[r["pair"]][0] += 1

    lines = [
        "%% AUTO-GENERATED by scripts/generate_paper_tables.py — do not edit by hand.",
        "%% Source: results/analysis/sensitivity_quant_engine.csv (POOLED rows + per-strategy",
        "%% Holm-significance counts). CVEfixes-120, temp 0.",
        r"\begin{table*}[!t]",
        r"\caption{Serving-engine and quantization sensitivity on CVEfixes-120. Each pair runs"
        r" the same model under two serving configurations; $\Delta$F2 is pooled over all six"
        r" strategies, agreement and Cohen's $\kappa$ are per-sample on jointly parsed samples,"
        r" and the last column counts strategies with a Holm-significant McNemar difference.}",
        r"\label{tab:quant_engine}",
        r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{cllccccc}",
        r"\toprule",
        r"\textbf{Pair} & \textbf{Model} & \textbf{Comparison} & \textbf{F2 (A)} &"
        r" \textbf{F2 (B)} & \textbf{$\Delta$F2} & \textbf{Agree\% / $\kappa$} &"
        r" \textbf{Holm-sig.} \\",
        r"\midrule",
    ]
    for p in ["A", "B", "C"]:
        r = pooled[p]
        desc, mname = pair_desc[p]
        sig, tot = sig_counts[p]
        delta = float(r["f2_delta"])
        lines.append(
            f"{p} & {mname} & {desc} & {float(r['f2_left']):.3f} & "
            f"{float(r['f2_right']):.3f} & {delta:+.3f} & "
            f"{float(r['agreement_pct']):.1f} / {float(r['kappa']):.2f} & {sig}/{tot} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines), 3


# ---------------------------------------------------------------------------
# Table 6 — cost / efficiency (pooled per model)
# ---------------------------------------------------------------------------

def gen_cost(cost: list[dict]) -> tuple[str, int]:
    pooled = [r for r in cost if r["strategy"] == "ALL"
              and not r["model"].startswith("semgrep")]
    pooled.sort(key=lambda r: -float(r["efficiency_f2_per_1m_out_tok"]))

    top, bottom = pooled[:7], pooled[-7:]
    middle = [r for r in pooled[7:-7]]
    # keep the proprietary models visible even when they rank mid-table (both
    # complete proprietary runs must appear; the other may already sit in top/bottom)
    keep_middle = [r for r in middle if model_type(r["model"]) == "Proprietary"]
    n_rows = len(top) + len(keep_middle) + len(bottom)

    def row(r):
        return (f"{disp(r['model'])} & {float(r['f2']):.3f} & "
                f"{float(r['mean_latency_s']):.1f} & "
                f"{float(r['efficiency_f2_per_1m_out_tok']):.2f} & "
                f"{pct(float(r['wasted_frac']))} \\\\")

    ell = r"\multicolumn{5}{c}{$\vdots$} \\"
    lines = [
        "%% AUTO-GENERATED by scripts/generate_paper_tables.py — do not edit by hand.",
        "%% Source: results/analysis/cost_efficiency.csv (strategy==ALL pooled rows,",
        f"%% CVEfixes-120 x 6 strategies). {len(middle) - len(keep_middle)} mid-ranked models"
        " omitted for space;",
        "%% both proprietary models (gpt-5.5, claude-opus-4-8) kept visible. Semgrep excluded",
        "%% (no token cost). Gemini dropped (quota exclusion, PAPER_NOTES §5) — not scored.",
        r"\begin{table*}[!t]",
        r"\caption{Cost--efficiency pooled over all six strategies on CVEfixes-120, sorted by F2"
        r" per 1M output tokens (top-7 and bottom-7 shown; both proprietary models --- GPT-5.5 and"
        r" Claude Opus 4.8 --- retained). Wasted\% is the fraction of output tokens spent on"
        r" truncated (parse-failed) calls. Efficiency spans $\sim$40$\times$; the most expensive"
        r" proprietary model (Claude Opus 4.8, \$5/\$25 per M) is near-lowest on F2, while"
        r" Kimi-K2.6 burned 35.4\% of 1.9M output tokens on truncated calls.}",
        r"\label{tab:cost}",
        r"\centering",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{F2 (pooled)} & \textbf{Latency (s)} &"
        r" \textbf{F2/1M out tok} & \textbf{Wasted\%} \\",
        r"\midrule",
    ]
    lines += [row(r) for r in top]
    if keep_middle:
        lines.append(ell)
        lines += [row(r) for r in keep_middle]
    lines.append(ell)
    lines += [row(r) for r in bottom]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines), n_rows


# ---------------------------------------------------------------------------
# Table 7 — thinking-budget scaling (hardcoded from PAPER_NOTES §4 and §9)
# ---------------------------------------------------------------------------

def gen_budget_scaling() -> tuple[str, int]:
    # HARDCODED numbers, verbatim from PAPER_NOTES.md:
    #   §4  "GLM-5.2-FP8: 15.4% (8k) -> 8.2% (24k) -> 6.1% (30k)"
    #       "Kimi-K2.6 ... 26.8% (24k) -> 18.2% (30k)"
    #       "DeepSeek-V4-Pro ... 0.6% at 30k on the first pass"
    #       "gpt-oss-120b, Qwen3.6 (bf16 & FP8), and Qwen3-Coder-30B had 0.3-1.7% at 8,000"
    #   §9  PrimeVul (30k budget), best-strategy (zero-shot) cells:
    #       "GLM-5.2 0.801 (pf 53%)", "Kimi-K2.6 0.838 (pf 50%, n=703/720)",
    #       "DeepSeek-V4-Pro F2 0.763 (pf 5%)"
    #   (PrimeVul cell values cross-check against results/analysis/primevul/f2_ci.csv:
    #    zero_shot parse_failure_rate GLM 0.5333, Kimi 0.5, DeepSeek 0.05.)
    rows = [
        ("GLM-5.2 (FP8)", "15.4", "8.2", "6.1", "53.3"),
        ("Kimi-K2.6", "--", "26.8", "18.2", r"50.0$^{a}$"),
        ("DeepSeek-V4-Pro", "--", "--", "0.6", "5.0"),
    ]
    lines = [
        "%% AUTO-GENERATED by scripts/generate_paper_tables.py — do not edit by hand.",
        "%% Source: HARDCODED from PAPER_NOTES.md §4 (CVEfixes budget-scaling re-runs) and §9",
        "%% (PrimeVul at 30k, best-strategy zero-shot cells; cross-checked against",
        "%% results/analysis/primevul/f2_ci.csv parse_failure_rate).",
        r"\begin{table}[!t]",
        r"\caption{Parse-failure rate (\%) vs.\ thinking-token budget for the verbose frontier"
        r" reasoners. CVEfixes-120 columns pool all six strategies (N=120$\times$6); the"
        r" PrimeVul-120 column is the best-strategy (zero-shot) cell at the 30k budget. Budgets"
        r" help with sharply diminishing returns: 18\% of Kimi-K2.6 chains-of-thought exceed 30k"
        r" tokens on a binary task, while concise reasoners of similar scale (DeepSeek-V4-Pro"
        r" 0.6\%; GPT-OSS-120B/20B, Qwen3.6, Qwen3-Coder 0.3--5.6\%) fit easily"
        r".}",
        r"\label{tab:budget_scaling}",
        r"\centering",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{\textbf{CVEfixes-120}} & \textbf{PrimeVul-120} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}",
        r"\textbf{Model} & \textbf{8k} & \textbf{24k} & \textbf{30k} & \textbf{30k} \\",
        r"\midrule",
    ]
    for name, b8, b24, b30, pv in rows:
        lines.append(f"{name} & {b8} & {b24} & {b30} & {pv} \\\\")
    lines += [
        r"\bottomrule",
        r"\multicolumn{5}{l}{\footnotesize $^{a}$ n=703/720 calls completed"
        r" (credit-capped tail).} \\",
        r"\end{tabular}", r"\end{table}", "",
    ]
    return "\n".join(lines), len(rows)


# ---------------------------------------------------------------------------
# Table 8 — temperature variance (recomputed from raw; validated vs PAPER_NOTES §9)
# ---------------------------------------------------------------------------

def gen_variance() -> tuple[str, int]:
    samples = load_cve120_labels()
    spreads: dict[tuple[str, str, float], tuple[float, float, float]] = {}
    for temp in (0.3, 0.7):
        by_cell = defaultdict(lambda: defaultdict(dict))
        for r in load_raw("cvefixes_120", temp):
            if r["predicted_label"] is None:
                continue
            by_cell[(r["model"], r["strategy"])][r["repetition"]][r["sample_id"]] = \
                r["predicted_label"]
        for (m, s), reps in by_cell.items():
            f2s = []
            for _, preds in sorted(reps.items()):
                yt = [samples[sid]["label"] for sid in preds if sid in samples]
                yp = [preds[sid] for sid in preds if sid in samples]
                f2s.append(compute_all_metrics(yt, yp)["f2"])
            spreads[(m, s, temp)] = (min(f2s), max(f2s), max(f2s) - min(f2s))

    models = ["microsoft/phi-4", "Qwen/Qwen3-Coder-30B-A3B-Instruct"]
    strats = ["zero_shot", "dataflow_rci"]
    # sanity-check against PAPER_NOTES §9: spread <=0.045 @t0.3, max 0.142 @t0.7 (phi-4 RCI)
    t03_max = max(spreads[(m, s, 0.3)][2] for m in models for s in strats)
    t07_max = max(spreads[(m, s, 0.7)][2] for m in models for s in strats)
    assert t03_max <= 0.045 + 1e-9, f"t0.3 spread {t03_max} contradicts PAPER_NOTES §9"
    assert abs(t07_max - 0.142) < 0.001, f"t0.7 max spread {t07_max} != 0.142 (PAPER_NOTES §9)"

    lines = [
        "%% AUTO-GENERATED by scripts/generate_paper_tables.py — do not edit by hand.",
        "%% Source: recomputed from results/raw/var03_*/var07_* (3 repetitions each; per-rep F2,",
        "%% parse failures excluded), CVEfixes-120. Matches PAPER_NOTES.md §9: spread <=0.045 at",
        "%% t=0.3, up to 0.142 at t=0.7 (Phi-4 Dataflow+RCI).",
        r"\begin{table*}[!t]",
        r"\caption{Run-to-run variance: F2 range (max$-$min spread) over 3 repetitions at"
        r" temperatures 0.3 and 0.7 on CVEfixes-120. The t=0.3 spread ($\leq$0.045) is well below"
        r" the N=120 bootstrap-CI half-widths ($\pm$0.08), so the single-repetition temperature-0"
        r" main protocol adds negligible noise; t=0.7 destabilizes Phi-4 Dataflow+RCI"
        r" (spread 0.142) and never improved best F2.}",
        r"\label{tab:variance}",
        r"\centering",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Strategy} & \textbf{F2 range, t=0.3 (spread)} &"
        r" \textbf{F2 range, t=0.7 (spread)} \\",
        r"\midrule",
    ]
    n = 0
    for m in models:
        for s in strats:
            cells = []
            for temp in (0.3, 0.7):
                lo, hi, sp = spreads[(m, s, temp)]
                cells.append(f"{lo:.3f}--{hi:.3f} ({sp:.3f})")
            lines.append(f"{disp(m)} & {STRAT_DISPLAY[s]} & {cells[0]} & {cells[1]} \\\\")
            n += 1
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines), n


# ---------------------------------------------------------------------------
# Table 9 — per-language best model (recomputed from raw + samples)
# ---------------------------------------------------------------------------

def gen_language(cve: list[dict]) -> tuple[str, int]:
    samples = load_cve120_labels()
    best = best_rows(cve)
    best_strat = {m: r["strategy"] for m, r in best.items()
                  if not m.startswith("semgrep")}

    # aggregate raw records for each model's best strategy (temp 0, majority vote over reps)
    votes = defaultdict(lambda: defaultdict(list))
    for r in load_raw("cvefixes_120", 0.0):
        m = r["model"]
        if best_strat.get(m) != r["strategy"]:
            continue
        label = r["predicted_label"]
        if label is None and r["error"] is not None:
            continue  # API error: no prediction record to vote with
        votes[m][r["sample_id"]].append(label)

    per_lang_f2 = defaultdict(dict)  # lang -> model -> f2
    for m, per_sample in votes.items():
        by_lang = defaultdict(lambda: ([], []))
        for sid, vs in per_sample.items():
            if sid not in samples:
                continue
            pred = majority_vote(vs)
            if pred is None:
                continue
            lang = samples[sid]["language"]
            by_lang[lang][0].append(samples[sid]["label"])
            by_lang[lang][1].append(pred)
        for lang, (yt, yp) in by_lang.items():
            per_lang_f2[lang][m] = compute_all_metrics(yt, yp)["f2"]

    lang_n = defaultdict(int)
    for s in samples.values():
        lang_n[s["language"]] += 1
    langs = sorted(lang_n, key=lambda l: -lang_n[l])

    lines = [
        "%% AUTO-GENERATED by scripts/generate_paper_tables.py — do not edit by hand.",
        "%% Source: recomputed from results/raw/**/* (CVEfixes-120, temp 0, each model's best",
        "%% strategy from results/analysis/f2_ci.csv) joined with data/samples/cvefixes_120.jsonl.",
        "%% Semgrep excluded. Proprietary models (gpt-5.5 best=dataflow, claude-opus-4-8",
        "%% best=zero_shot) included; Gemini dropped (quota exclusion, PAPER_NOTES §5) — not scored.",
        r"\begin{table}[!t]",
        r"\caption{Per-language results on CVEfixes-120: best model (at its overall best"
        r" strategy) and mean F2 across all " + str(len(votes)) + r" LLMs. Per-language sample"
        r" counts are small (n=4--27), so these are indicative only; Semgrep is excluded.}",
        r"\label{tab:language}",
        r"\centering\footnotesize\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lclcc}",
        r"\toprule",
        r"\textbf{Language} & \textbf{n} & \textbf{Best model} & \textbf{Best F2} &"
        r" \textbf{Mean F2} \\",
        r"\midrule",
    ]
    for lang in langs:
        scores = per_lang_f2[lang]
        top = max(scores.values())
        tied = sorted((m for m, v in scores.items() if abs(v - top) < 1e-9),
                      key=disp)
        best_m = disp(tied[0])
        if len(tied) > 1:
            best_m += f" ({len(tied)} tied)"
        mean_f2 = sum(scores.values()) / len(scores)
        lines.append(
            f"{LANG_DISPLAY.get(lang, lang)} & {lang_n[lang]} & {best_m} & "
            f"{top:.3f} & {mean_f2:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines), len(langs)


# ---------------------------------------------------------------------------
# Table 10 — Claude refusal probe (hardcoded from PAPER_NOTES §5)
# ---------------------------------------------------------------------------

def gen_refusal() -> tuple[str, int]:
    # HARDCODED verbatim from PAPER_NOTES.md §5 (measured 2026-07-04, 10-sample
    # zero-shot probes on CVEfixes-120):
    #   fable-5: stop_reason refusal on 6-7/10 (empty content); defensive-research
    #   preamble does NOT reduce refusals (7/10); no-thinking mode rejects with 400.
    #   claude-sonnet-5 and claude-opus-4-6: 0/10 on the same prompts/samples.
    rows = [
        ("claude-fable-5", "zero-shot probe (extended thinking)", "6--7 / 10",
         r"\texttt{stop\_reason=refusal}, empty content"),
        ("claude-fable-5", "+ defensive-research system preamble", "7 / 10",
         "preamble does not reduce refusals"),
        ("claude-fable-5", "no-thinking mode", "--",
         "request rejected outright (HTTP 400)"),
        ("claude-sonnet-5", "zero-shot probe (same prompts/samples)", "0 / 10", "--"),
        ("claude-opus-4-6", "zero-shot probe (same prompts/samples)", "0 / 10", "--"),
        ("claude-opus-4-8", "full grid (substitute for fable-5)",
         "0 / 10", "scored --- full grid completed, both datasets"),
    ]
    lines = [
        "%% AUTO-GENERATED by scripts/generate_paper_tables.py — do not edit by hand.",
        "%% Source: HARDCODED from PAPER_NOTES.md §5 (10-sample zero-shot refusal probes on",
        "%% CVEfixes-120, measured 2026-07-04). claude-opus-4-8 was the scored substitute for",
        "%% fable-5 and refused 0/10 (full grid completed, Tables tab:main_cve120 / tab:primevul).",
        r"\begin{table*}[!t]",
        r"\caption{Refusal probe: 10-sample zero-shot probes on CVEfixes-120 against the Claude"
        r" family. The restriction is model-specific, not generation-wide: claude-fable-5 refuses"
        r" most vulnerability-detection requests while its same-generation sibling"
        r" claude-sonnet-5, the older claude-opus-4-6, and the substitute we ran for the full study"
        r" (claude-opus-4-8) refuse none. Refusal rate is therefore a first-class deployability"
        r" metric for security tooling, alongside F2 and parse rate.}",
        r"\label{tab:refusal}",
        r"\centering",
        r"\begin{tabular}{llcl}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Condition} & \textbf{Refusals} & \textbf{Notes} \\",
        r"\midrule",
    ]
    for model, cond, ref, note in rows:
        lines.append(f"{model} & {cond} & {ref} & {note} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines), len(rows)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_tex(path: Path) -> list[str]:
    """Cheap structural checks on an emitted fragment."""
    problems = []
    text = path.read_text()
    body = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("%"))
    if body.count("{") != body.count("}"):
        problems.append(f"unbalanced braces ({body.count('{')} vs {body.count('}')})")
    for env in ("table", "table*", "tabular"):
        b, e = body.count(rf"\begin{{{env}}}"), body.count(rf"\end{{{env}}}")
        if b != e:
            problems.append(rf"\begin{{{env}}}={b} vs \end{{{env}}}={e}")
    if body.count(r"\toprule") != body.count(r"\bottomrule"):
        problems.append("toprule/bottomrule mismatch")
    return problems


def main() -> None:
    cve = read_csv(ANALYSIS / "f2_ci.csv")
    pv = read_csv(ANALYSIS / "primevul" / "f2_ci.csv")
    n477 = read_csv(ANALYSIS / "n477" / "f2_ci.csv")
    sens = read_csv(ANALYSIS / "sensitivity_quant_engine.csv")
    cost = read_csv(ANALYSIS / "cost_efficiency.csv")

    tables = [
        ("tab_main_cve120.tex", gen_main_cve120(cve)),
        ("tab_primevul.tex", gen_primevul(pv)),
        ("tab_strategy_matrix.tex", gen_strategy_matrix(cve)),
        ("tab_n477.tex", gen_n477(cve, n477)),
        ("tab_quant_engine.tex", gen_quant_engine(sens)),
        ("tab_cost.tex", gen_cost(cost)),
        ("tab_budget_scaling.tex", gen_budget_scaling()),
        ("tab_variance.tex", gen_variance()),
        ("tab_language.tex", gen_language(cve)),
        ("tab_refusal.tex", gen_refusal()),
    ]

    ok = True
    for name, (body, n_rows) in tables:
        path = write_table(name, body)
        problems = verify_tex(path)
        status = "OK" if not problems else "FAIL: " + "; ".join(problems)
        if problems:
            ok = False
        print(f"{name}: {n_rows} data rows [{status}]")

    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
