# LLM Vulnerability Detection — Replication Package

Replication artifacts for our study comparing large language models for
function-level software vulnerability detection on **CVEfixes** and **PrimeVul**,
with a Semgrep static-analysis baseline. The study covers 16 LLMs across 20
serving configurations (3B to ~1T parameters, open-weight and proprietary) under
six prompting strategies, scored with recall-weighted F2, bootstrap confidence
intervals, and Holm-corrected exact McNemar tests.

## Contents

- **`config/prompts.yaml`** — the six prompting strategies (zero-shot, role,
  few-shot, chain-of-thought, dataflow analysis, dataflow + recursive criticism
  and improvement) with their structured-output JSON schemas and token budgets.

- **`scripts/`** — the evaluation and analysis harness:
  - `run.py` — runs a model × strategy × dataset grid against any API
    (Anthropic, OpenAI-compatible, Google, Ollama, or self-hosted vLLM).
  - `compute_metrics.py` — turns raw responses into per-cell metrics.
  - `analyze_significance.py`, `analyze_sensitivity.py`, `analyze_cost.py` —
    the statistical, quantization/engine, and cost analyses.
  - `run_semgrep.py` — the Semgrep SAST baseline.
  - `generate_paper_tables.py` — emits the paper's LaTeX tables from the
    analysis CSVs. `purge_failed.py` — removes parse-failed records for a fair
    resume/re-run.

- **`src/`** — model clients (`src/models/`), dataset loaders (`src/data/`),
  prompt builders (`src/prompts/`), the response parser (`src/evaluation/`), and
  the runner (`src/runner/`). API keys are read from environment variables only.

- **`results/`**
  - `raw/` — every model's raw responses (264 JSONL files: model × strategy ×
    dataset), including the N=477 scale-up, the temperature-variance runs
    (0.3 / 0.7), and the engine/quantization sensitivity pairs.
  - `metrics/` — per-cell metrics (F2, recall, precision, parse-failure rate).
  - `analysis/` — the CSVs the paper's tables are computed from: `f2_ci`,
    `significance_models`/`significance_strategies`, `cost_efficiency`,
    `sensitivity_quant_engine`, plus `primevul/` and `n477/` subsets.
  - `_excluded/` — the partial Gemini-3.1-Pro run, archived but **not scored**
    (its daily API quota could not cover the full grid; see the paper's
    methodology).

## Reproducing the results

```bash
# raw responses -> per-cell metrics -> analysis CSVs
python scripts/compute_metrics.py --results-dir results/raw \
  --samples-dir data/samples --output-dir results/metrics
# analysis CSVs -> the paper's LaTeX tables
python scripts/generate_paper_tables.py
```

## Not included in this repository

The run-configuration YAMLs, the sampled dataset subsets
(CVEfixes-120 / CVEfixes-477 / PrimeVul-120), and all API keys are outside this
package. Keys are never stored in code; the clients in `src/models/` read them
from environment variables.
