"""Aggregate raw prediction records into per-combination metrics."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from src.data.schema import PredictionRecord, Sample
from src.evaluation.metrics import (
    compute_metrics_with_ci,
    majority_vote,
)


def load_raw_results(results_dir: str) -> list[PredictionRecord]:
    """Load all raw prediction JSONL files from results_dir."""
    records: list[PredictionRecord] = []
    # rglob so per-model subdirectories (results/raw/<model>/*.jsonl), e.g. from a
    # distributed multi-machine run merged via git, are all picked up.
    for path in sorted(Path(results_dir).rglob("*.jsonl")):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    records.append(PredictionRecord(**d))
                except (json.JSONDecodeError, TypeError):
                    pass
    return records


def load_sample_index(samples_dir: str) -> dict[tuple[str, str], Sample]:
    """Build a (dataset_stem, sample_id) -> Sample lookup from all sample files.

    Keying by the dataset stem (the JSONL filename without extension, which is
    also what run.py records in PredictionRecord.dataset) prevents colliding
    sample ids across different sample files (e.g. cvefixes_477 vs cvefixes_1000)
    from silently overwriting each other's ground-truth labels.
    """
    index: dict[tuple[str, str], Sample] = {}
    for path in sorted(Path(samples_dir).glob("*.jsonl")):
        stem = path.stem
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    s = Sample(**d)
                    index[(stem, s.id)] = s
                except (json.JSONDecodeError, TypeError):
                    pass
    return index


def _resolve_sample(
    index: dict[tuple[str, str], Sample],
    id_to_stems: dict[str, set],
    dataset: str,
    sample_id: str,
) -> Optional[Sample]:
    """Resolve a sample by (dataset, id), with an unambiguous-id fallback.

    Primary lookup is the namespaced (dataset, id) key. If that misses (e.g. the
    prediction's dataset name drifted from the sample filename) we fall back to a
    bare-id match ONLY when that id exists under exactly one dataset stem, so we
    never reintroduce the cross-file collision this keying was meant to prevent.
    """
    s = index.get((dataset, sample_id))
    if s is not None:
        return s
    stems = id_to_stems.get(sample_id)
    if stems and len(stems) == 1:
        return index.get((next(iter(stems)), sample_id))
    return None


def aggregate_results(
    results_dir: str,
    samples_dir: str,
    output_dir: str,
) -> dict:
    """Aggregate all raw results into per-combination metrics.

    Groups records by (model, dataset, prompt_strategy, temperature).
    Within each group, merges 3 repetitions using majority vote.
    Writes metrics JSON files to output_dir.

    Returns:
        Nested dict: metrics[model][dataset][prompt][temperature] -> metrics_dict
    """
    records = load_raw_results(results_dir)
    sample_index = load_sample_index(samples_dir)
    id_to_stems: dict[str, set] = defaultdict(set)
    for (stem, sid) in sample_index:
        id_to_stems[sid].add(stem)

    # Group by (model, dataset, prompt_strategy, temperature, sample_id)
    # Structure: groups[key][sample_id] = list of predicted_labels
    groups: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    cost_totals: dict[tuple, float] = defaultdict(float)
    latency_totals: dict[tuple, list] = defaultdict(list)
    token_totals: dict[tuple, dict] = defaultdict(lambda: {"input": 0, "output": 0})
    parse_failures: dict[tuple, int] = defaultdict(int)

    for rec in records:
        key = (rec.model, rec.dataset, rec.prompt_strategy, rec.temperature)
        groups[key][rec.sample_id].append(rec.predicted_label)
        cost_totals[key] += rec.cost_usd
        if rec.latency_s > 0:
            latency_totals[key].append(rec.latency_s)
        token_totals[key]["input"] += rec.input_tokens
        token_totals[key]["output"] += rec.output_tokens
        if rec.predicted_label is None and rec.error is None:
            parse_failures[key] += 1

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    nested: dict = {}

    for key, sample_votes in groups.items():
        model, dataset, prompt, temp = key

        # Resolve ground-truth samples for THIS dataset (namespaced lookup).
        resolved: dict[str, Sample] = {}
        for sid in sample_votes:
            s = _resolve_sample(sample_index, id_to_stems, dataset, sid)
            if s is not None:
                resolved[sid] = s

        y_true, y_pred = [], []
        for sample_id, votes in sample_votes.items():
            sample = resolved.get(sample_id)
            if sample is None:
                continue
            agg_label = majority_vote(votes)
            if agg_label is None:
                continue
            y_true.append(sample.label)
            y_pred.append(agg_label)

        if not y_true:
            continue

        metrics = compute_metrics_with_ci(y_true, y_pred)

        n_records = sum(len(v) for v in sample_votes.values())
        latencies = latency_totals[key]
        result = {
            "model": model,
            "dataset": dataset,
            "prompt_strategy": prompt,
            "temperature": temp,
            "metrics": metrics,
            "cost": {
                "total_usd": round(cost_totals[key], 4),
                "per_1k_samples": round(cost_totals[key] / max(len(sample_votes), 1) * 1000, 2),
            },
            "latency": {
                "mean_s": round(sum(latencies) / len(latencies), 3) if latencies else 0,
                "median_s": round(sorted(latencies)[len(latencies) // 2], 3) if latencies else 0,
            },
            "tokens": {
                "total_input": token_totals[key]["input"],
                "total_output": token_totals[key]["output"],
                "avg_input": round(token_totals[key]["input"] / max(n_records, 1), 1),
                "avg_output": round(token_totals[key]["output"] / max(n_records, 1), 1),
            },
            "parse_failures": parse_failures[key],
            "parse_failure_rate": round(parse_failures[key] / max(n_records, 1), 4),
        }

        # Language breakdown
        result["by_language"] = _breakdown(
            sample_votes, resolved, group_fn=lambda s: s.language,
        )

        # CWE breakdown (top CWEs only)
        result["by_cwe"] = _breakdown(
            sample_votes, resolved, group_fn=lambda s: s.cwe_id if s.cwe_id else "unknown",
        )

        # Save
        safe_key = (
            f"{model}__{dataset}__{prompt}__{temp:.1f}"
            .replace(":", "-").replace("/", "-")
        )
        out_file = output_path / f"{safe_key}.json"
        with open(out_file, "w") as f:
            json.dump(result, f, indent=2)

        # Build nested structure
        nested.setdefault(model, {}).setdefault(dataset, {}).setdefault(
            prompt, {}
        )[temp] = result

    return nested


def _breakdown(
    sample_votes: dict[str, list],
    resolved: dict[str, Sample],
    group_fn,
) -> dict:
    """Compute per-group metrics (by language or CWE) for one (model,dataset,...)
    group, using the already dataset-resolved sample map."""
    groups: dict[str, tuple[list, list]] = defaultdict(lambda: ([], []))

    for sample_id, votes in sample_votes.items():
        sample = resolved.get(sample_id)
        if sample is None:
            continue
        agg_label = majority_vote(votes)
        if agg_label is None:
            continue
        group = group_fn(sample)
        groups[group][0].append(sample.label)
        groups[group][1].append(agg_label)

    result = {}
    for group, (yt, yp) in groups.items():
        if len(yt) >= 5:  # Need at least a few samples for meaningful metrics
            result[group] = compute_metrics_with_ci(yt, yp, bootstrap_n=200)
    return result
