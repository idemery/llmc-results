#!/usr/bin/env python3
"""Execute a vulnerability detection run defined by a YAML file.

A run scans one dataset with one LLM using one or more prompt strategies, temperature,
and number of repetitions.  All parameters are in the YAML — one file per model/dataset.

Usage:
    # Dry-run: print summary and estimated token counts, no API calls
    python scripts/run.py runs/example_primevul_claude_zero_shot.yaml --dry-run

    # Execute the run (resumes if interrupted; one output file per strategy)
    python scripts/run.py runs/example_primevul_claude_zero_shot.yaml
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from tqdm import tqdm

from datasets.base import load_jsonl, stratified_sample_dicts
from src.data.schema import PredictionRecord
from src.evaluation.parser import parse_response
from src.models.base import LLMClient
from src.prompts.templates import (
    PromptStrategy,
    build_messages,
    build_rci_review_messages,
    build_rci_refine_messages,
    get_max_tokens,
    get_response_format,
    get_stop_sequences,
)
from src.runner.rate_limiter import RateLimiter


# ---------------------------------------------------------------------------
# Model client factory
# ---------------------------------------------------------------------------

def _build_client(model_cfg: dict) -> LLMClient:
    """Instantiate the correct LLM client from the model section of a run YAML."""
    model_type = model_cfg["type"]
    model_name = model_cfg["model_name"]

    if model_type == "anthropic":
        from src.models.anthropic_client import AnthropicClient
        return AnthropicClient(
            model_id=model_name,
            cost_per_1k_input=float(model_cfg.get("cost_per_1k_input", 0.015)),
            cost_per_1k_output=float(model_cfg.get("cost_per_1k_output", 0.075)),
            timeout=int(model_cfg.get("timeout", 900)),
        )

    if model_type == "google":
        from src.models.google_client import GoogleClient
        raw = model_cfg.get("api_key_env") or "GEMINI_API_KEY"
        return GoogleClient(
            model_id=model_name,
            api_key=model_cfg.get("api_key") or os.environ.get(raw),
            supports_thinking=bool(model_cfg.get("supports_thinking", False)),
            thinking_budget=int(model_cfg.get("thinking_budget", 8000)),
            timeout=int(model_cfg.get("timeout", 900)),
        )

    if model_type == "openai_compat":
        from src.models.openai_compat_client import OpenAICompatClient
        raw = model_cfg.get("api_key_env") or "OPENAI_API_KEY"
        api_key = model_cfg.get("api_key") or (os.environ.get(raw, raw) if raw else None)
        return OpenAICompatClient(
            model_id=model_name,
            base_url=model_cfg.get("endpoint", "https://api.openai.com/v1"),
            api_key=api_key,
            supports_thinking=bool(model_cfg.get("supports_thinking", False)),
            reasoning_effort=model_cfg.get("reasoning_effort"),
            thinking_budget=int(model_cfg.get("thinking_budget", 8000)),
            timeout=int(model_cfg.get("timeout", 900)),
        )

    if model_type == "ollama":
        from src.models.ollama_client import OllamaClient
        raw = model_cfg.get("api_key_env") or ""
        api_key = os.environ.get(raw, raw) if raw else None
        return OllamaClient(
            model_id=model_name,
            base_url=model_cfg.get("endpoint", "http://localhost:11434"),
            api_key=api_key,
            supports_thinking=bool(model_cfg.get("supports_thinking", False)),
            keep_alive=model_cfg.get("keep_alive"),
        )

    if model_type == "vllm":
        from src.models.vllm_client import VLLMClient
        raw = model_cfg.get("api_key_env") or ""
        # Explicit api_key (e.g. from --api-key) wins; else resolve the env var.
        api_key = model_cfg.get("api_key") or (
            os.environ.get(raw, raw) if raw else None
        )
        return VLLMClient(
            model_id=model_name,
            base_url=model_cfg["endpoint"],
            api_key=api_key,
            supports_thinking=bool(model_cfg.get("supports_thinking", False)),
            thinking_kwarg=model_cfg.get("thinking_kwarg", "enable_thinking"),
            thinking_values=model_cfg.get("thinking_values"),
            cost_per_1k_input=float(model_cfg.get("cost_per_1k_input", 0.0)),
            cost_per_1k_output=float(model_cfg.get("cost_per_1k_output", 0.0)),
            timeout=int(model_cfg.get("timeout", 900)),
            thinking_budget=int(model_cfg.get("thinking_budget", 8000)),
        )

    raise ValueError(
        f"Unknown model type {model_type!r}. "
        f"Valid types: anthropic, google, openai_compat, ollama, vllm"
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_completed(results_path: Path) -> set[tuple[str, int]]:
    """Return (sample_id, repetition) pairs already written to results_path."""
    if not results_path.exists():
        return set()
    done: set[tuple[str, int]] = set()
    with open(results_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                sid = rec.get("sample_id")
                rep = rec.get("repetition")
                if sid is not None and rep is not None:
                    done.add((sid, int(rep)))
            except json.JSONDecodeError:
                pass
    return done


def _normalize_model_name(model_name: str) -> str:
    """Replace non-alphanumeric characters (except hyphens) to make filename-safe."""
    return re.sub(r"[^a-zA-Z0-9\-]", "_", model_name)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute a vulnerability detection run defined by a YAML file"
    )
    parser.add_argument("run_yaml", help="Path to the run YAML file")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print a summary with estimated token counts and exit (no API calls)",
    )
    parser.add_argument(
        "--endpoint", default=None,
        help="Override model.endpoint (e.g. a dynamic vast.ai vLLM URL) so the same "
             "YAML works across pod relaunches",
    )
    parser.add_argument(
        "--api-key", default=None,
        help="Override the API key (bypasses model.api_key_env)",
    )
    parser.add_argument(
        "--concurrency", type=int, default=None,
        help="Number of in-flight requests to run in parallel (default 1, or "
             "experiment.concurrency in the YAML). Set high (e.g. 32-64) for a "
             "self-hosted vLLM/ollama server that batches; leave at 1 for "
             "rate-limited cloud APIs. Rate limiting is bypassed when >1.",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load config
    # ------------------------------------------------------------------
    with open(args.run_yaml, "r") as f:
        cfg = yaml.safe_load(f)

    dataset_cfg = cfg["dataset"]
    model_cfg   = cfg["model"]
    prompt_cfg  = cfg["prompt"]
    exp_cfg     = cfg["experiment"]

    # CLI overrides (applied before dry-run and client build so both honour them).
    # Lets one YAML target a dynamic endpoint (vast.ai) across relaunches.
    if args.endpoint:
        model_cfg["endpoint"] = args.endpoint
    if args.api_key:
        model_cfg["api_key"] = args.api_key

    # prompts config file is mandatory — every run pins the exact prompt wording
    # for its model. Resolve relative paths against the project root.
    if "config" not in prompt_cfg:
        raise ValueError(
            f"{args.run_yaml}: 'prompt.config' is required (path to per-model prompts YAML)"
        )
    prompts_config_path = Path(prompt_cfg["config"])
    if not prompts_config_path.is_absolute():
        prompts_config_path = Path(__file__).parent.parent / prompts_config_path
    prompts_config = str(prompts_config_path)
    if not prompts_config_path.exists():
        raise FileNotFoundError(f"prompts config not found: {prompts_config}")

    # strategy accepts a single string or a list
    raw_strategy = prompt_cfg["strategy"]
    if isinstance(raw_strategy, str):
        raw_strategy = [raw_strategy]
    strategies = [PromptStrategy(s) for s in raw_strategy]

    temperature    = float(exp_cfg["temperature"])
    repetitions    = int(exp_cfg["repetitions"])
    max_code_chars = int(exp_cfg.get("max_code_chars", 6000))
    concurrency    = int(args.concurrency if args.concurrency is not None
                         else exp_cfg.get("concurrency", 1))
    if concurrency < 1:
        concurrency = 1

    # results_dir is the output directory; fall back to parent of legacy results_path
    if "results_dir" in exp_cfg:
        results_dir = Path(exp_cfg["results_dir"])
    else:
        results_dir = Path(exp_cfg["results_path"]).parent

    dataset_stem    = Path(dataset_cfg["path"]).stem
    model_name_norm = _normalize_model_name(model_cfg["model_name"])

    # ------------------------------------------------------------------
    # Load & optionally subsample
    # ------------------------------------------------------------------
    samples = load_jsonl(dataset_cfg["path"])
    n = dataset_cfg.get("sample_size")
    if n and int(n) < len(samples):
        seed = int(dataset_cfg.get("seed", 42))
        samples = stratified_sample_dicts(samples, int(n), seed=seed)

    # ------------------------------------------------------------------
    # Validate env var
    # ------------------------------------------------------------------
    api_key_env = model_cfg.get("api_key_env") or ""
    if api_key_env and not os.environ.get(api_key_env):
        print(f"[warn] Environment variable {api_key_env!r} is not set")

    # ------------------------------------------------------------------
    # Dry-run: print summary and exit
    # ------------------------------------------------------------------
    if args.dry_run:
        print(f"Run YAML:    {args.run_yaml}")
        print(f"Prompts:     {prompts_config}")
        print(f"Dataset:     {dataset_cfg['path']}  ({len(samples)} samples)")
        print(f"Model:       {model_cfg['model_name']}  (type={model_cfg['type']})")
        print(f"Strategies:  {[s.value for s in strategies]}")
        print(f"Temperature: {temperature}")
        print(f"Repetitions: {repetitions}")
        print(f"Concurrency: {concurrency}")
        print(f"Results dir: {results_dir}/")
        for strategy in strategies:
            example_msgs = build_messages(
                strategy, samples[0]["code"], prompts_config, max_code_chars=max_code_chars
            )
            prompt_chars = sum(len(m["content"]) for m in example_msgs)
            est_input  = prompt_chars // 4
            est_output = get_max_tokens(strategy, prompts_config)
            stop_seq   = get_stop_sequences(strategy, prompts_config)
            total_calls = len(samples) * repetitions
            out_file = results_dir / f"{dataset_stem}_{model_name_norm}_{strategy.value}.jsonl"
            print(f"\n  [{strategy.value}]")
            print(f"    Total calls:      {total_calls}")
            print(f"    Est. tokens/call: input≈{est_input}  output≈{est_output}")
            print(f"    Stop sequences:   {stop_seq or '—'}")
            print(f"    Output file:      {out_file}")
        return

    # ------------------------------------------------------------------
    # Execute
    # ------------------------------------------------------------------
    client    = _build_client(model_cfg)
    model_type = model_cfg["type"]
    _provider_map = {
        "anthropic": "anthropic",
        "google": "google",
        "openai_compat": "ollama",
        "ollama": "ollama",
        "vllm": "ollama",   # self-hosted server — no external rate limit
    }
    provider  = _provider_map.get(model_type, "ollama")
    limiter   = RateLimiter()
    thinking  = bool(model_cfg.get("thinking", False))

    results_dir.mkdir(parents=True, exist_ok=True)

    # Compute total expected calls and pre-count already-done for accurate initial progress
    total_expected = len(strategies) * repetitions * len(samples)
    already_done = sum(
        len(_load_completed(results_dir / f"{dataset_stem}_{model_name_norm}_{s.value}.jsonl"))
        for s in strategies
    )

    total_parse_fails = 0
    total_api_errors  = 0
    total_cost        = 0.0
    written           = 0

    if concurrency > 1:
        print(f"Concurrency:    {concurrency} in-flight requests (rate limiting bypassed)")

    def _run_one(sample, strategy, rep, max_tokens, stop_seq, resp_fmt, use_limiter):
        """Process one (sample, strategy, rep): model call(s) -> parsed PredictionRecord.

        Returns (record, is_parse_fail, is_api_error, cost). Touches no shared mutable
        state, so it is safe to run in a worker thread; the caller alone writes the file
        and updates the counters. `client.complete` (httpx/openai) is thread-safe.
        """
        if use_limiter:
            limiter.wait_if_needed(provider)

        messages = build_messages(
            strategy, sample["code"], prompts_config, max_code_chars=max_code_chars
        )
        response = client.complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=thinking,
            stop=stop_seq,
            response_format=resp_fmt,
        )

        # RCI is multi-turn: run critique (turn 2) then refine (turn 3).
        # Token counts and latency are summed across all three turns.
        if strategy == PromptStrategy.DATAFLOW_RCI and response.finish_reason != "error":
            if use_limiter:
                limiter.wait_if_needed(provider)
            r1 = response
            msgs2 = build_rci_review_messages(
                sample["code"], r1.content, prompts_config, max_code_chars=max_code_chars
            )
            r2 = client.complete(
                msgs2, temperature=temperature, max_tokens=max_tokens,
                thinking=thinking, stop=stop_seq,
                response_format=resp_fmt,
            )
            if r2.finish_reason != "error":
                if use_limiter:
                    limiter.wait_if_needed(provider)
                msgs3 = build_rci_refine_messages(
                    sample["code"], r1.content, r2.content,
                    prompts_config, max_code_chars=max_code_chars,
                )
                r3 = client.complete(
                    msgs3, temperature=temperature, max_tokens=max_tokens,
                    thinking=thinking, stop=stop_seq,
                    response_format=resp_fmt,
                )
                response = dataclasses.replace(
                    r3,
                    input_tokens=r1.input_tokens + r2.input_tokens + r3.input_tokens,
                    output_tokens=r1.output_tokens + r2.output_tokens + r3.output_tokens,
                    thinking_tokens=r1.thinking_tokens + r2.thinking_tokens + r3.thinking_tokens,
                    latency_s=r1.latency_s + r2.latency_s + r3.latency_s,
                )
            else:
                response = r2

        error: str | None = None
        if response.finish_reason == "error":
            error = response.raw.get("error", "unknown error")
            predicted_label, parsed_json = None, None
        else:
            predicted_label, parsed_json = parse_response(response.content, strategy)

        cost = client.estimate_cost(response.input_tokens, response.output_tokens)
        record = PredictionRecord(
            sample_id=sample["id"],
            model=model_cfg["model_name"],
            dataset=dataset_stem,
            prompt_strategy=strategy.value,
            temperature=temperature,
            repetition=rep,
            predicted_label=predicted_label,
            raw_response=response.content,
            parsed_json=parsed_json,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            thinking_tokens=response.thinking_tokens,
            latency_s=response.latency_s,
            cost_usd=cost,
            error=error,
            timestamp=datetime.now(timezone.utc).isoformat(),
            metadata={},
            language=sample.get("language", ""),
        )
        is_api_error  = error is not None
        is_parse_fail = predicted_label is None and error is None
        return record, is_parse_fail, is_api_error, cost

    with tqdm(total=total_expected, initial=already_done, unit="call",
              desc="running", dynamic_ncols=True) as pbar:

        for strategy in strategies:
            out_path   = results_dir / f"{dataset_stem}_{model_name_norm}_{strategy.value}.jsonl"
            completed  = _load_completed(out_path)
            max_tokens = get_max_tokens(strategy, prompts_config)
            stop_seq   = get_stop_sequences(strategy, prompts_config)
            resp_fmt   = get_response_format(strategy, prompts_config)

            with open(out_path, "a", encoding="utf-8") as out_f:
                for rep in range(1, repetitions + 1):
                    pending = [s for s in samples if (s["id"], rep) not in completed]
                    if not pending:
                        continue

                    # Single consumer: only this loop writes the file and touches the
                    # counters, so no write-lock or interleaving is possible even when
                    # the model calls run concurrently.
                    def _consume(result):
                        nonlocal total_parse_fails, total_api_errors, total_cost, written
                        record, is_parse_fail, is_api_error, cost = result
                        if is_api_error:
                            total_api_errors += 1
                        if is_parse_fail:
                            total_parse_fails += 1
                        total_cost += cost
                        out_f.write(json.dumps(asdict(record)) + "\n")
                        out_f.flush()
                        written += 1
                        pbar.update(1)
                        pbar.set_postfix(
                            strategy=strategy.value,
                            rep=f"{rep}/{repetitions}",
                            cost=f"${total_cost:.3f}",
                        )

                    if concurrency <= 1:
                        for sample in pending:
                            _consume(_run_one(sample, strategy, rep, max_tokens,
                                              stop_seq, resp_fmt, True))
                    else:
                        with ThreadPoolExecutor(max_workers=concurrency) as ex:
                            futures = [
                                ex.submit(_run_one, sample, strategy, rep, max_tokens,
                                          stop_seq, resp_fmt, False)
                                for sample in pending
                            ]
                            for fut in as_completed(futures):
                                _consume(fut.result())

    n_strategies = len(strategies)
    suffix = "y" if n_strategies == 1 else "ies"
    print(f"\nDone.")
    print(f"  Written:        {written} predictions across {n_strategies} strateg{suffix}")
    print(f"  Results dir:    {results_dir}/")
    print(f"  Parse failures: {total_parse_fails}/{written} ({100*total_parse_fails/max(written,1):.1f}%)")
    print(f"  API errors:     {total_api_errors}")
    print(f"  Total cost:     ${total_cost:.4f}")


if __name__ == "__main__":
    main()
