#!/usr/bin/env python3
"""Semgrep static-analysis baseline (NEXT_STEPS.md Step 6).

Runs `semgrep scan --config p/security-audit` over each sample dataset and
emits PredictionRecord-shaped JSONL files that plug into the existing
results pipeline (compute_metrics.py / aggregator.py) unchanged.

Usage:
    .venv/bin/python scripts/run_semgrep.py
    .venv/bin/python scripts/run_semgrep.py --datasets cvefixes_120.jsonl
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data.schema import PredictionRecord  # noqa: E402

DEFAULT_SCRATCH = (
    "/tmp/claude-1000/-home-idemery-src-llm-comparison-organized/"
    "10e46ddd-8551-479b-95e4-d00fb05259a6/scratchpad/semgrep_work"
)

# Language -> file extension so semgrep picks the right parser/rules.
EXT_MAP = {
    "python": ".py",
    "c": ".c",
    "cpp": ".cpp",
    "java": ".java",
    "javascript": ".js",
    "php": ".php",
    "go": ".go",
    "ruby": ".rb",
    "csharp": ".cs",
    "rust": ".rs",
}
FALLBACK_EXT = ".c"  # unknown / unmapped languages


def _normalize_model_name(model_name: str) -> str:
    """Same convention as scripts/run.py: filename-safe model names."""
    return re.sub(r"[^a-zA-Z0-9\-]", "_", model_name)


def _sanitize_filename(sample_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]", "_", sample_id)


def semgrep_version(semgrep_bin: str) -> str:
    out = subprocess.run(
        [semgrep_bin, "--version"], capture_output=True, text=True, check=True
    )
    return out.stdout.strip().splitlines()[-1].strip()


def load_samples(path: Path) -> list[dict]:
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def materialize(samples: list[dict], work_dir: Path) -> dict[str, dict]:
    """Write each sample's code to work_dir; return filename -> sample map."""
    work_dir.mkdir(parents=True, exist_ok=True)
    for old in work_dir.iterdir():
        if old.is_file():
            old.unlink()

    file_map: dict[str, dict] = {}
    for sample in samples:
        ext = EXT_MAP.get(str(sample.get("language", "")).lower(), FALLBACK_EXT)
        base = _sanitize_filename(str(sample["id"]))
        fname = f"{base}{ext}"
        n = 1
        while fname in file_map:  # collision guard (sanitized ids could clash)
            fname = f"{base}__{n}{ext}"
            n += 1
        (work_dir / fname).write_text(str(sample["code"]), encoding="utf-8")
        file_map[fname] = sample
    return file_map


def run_semgrep_scan(
    semgrep_bin: str, config: str, target_dir: Path
) -> tuple[dict, float, str]:
    """Run semgrep once over target_dir. Returns (parsed_json, wall_s, config_used).

    Falls back to `--config auto` if the registry config fails (network etc.).
    """

    def _run(cfg: str, metrics: str) -> tuple[subprocess.CompletedProcess, float]:
        cmd = [
            semgrep_bin, "scan",
            "--config", cfg,
            "--json",
            f"--metrics={metrics}",
            str(target_dir),
        ]
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        return proc, time.monotonic() - t0

    proc, wall = _run(config, "off")
    # semgrep exits 0 on a clean scan (findings or not); >=2 means it errored.
    if proc.returncode in (0, 1):
        try:
            return json.loads(proc.stdout), wall, config
        except json.JSONDecodeError:
            pass
    print(f"  WARNING: `--config {config}` failed "
          f"(exit {proc.returncode}); falling back to --config auto.")
    print(f"  stderr tail: {proc.stderr[-500:]}")
    # `--config auto` requires metrics enabled.
    proc, wall = _run("auto", "auto")
    if proc.returncode not in (0, 1):
        raise RuntimeError(
            f"semgrep failed with both configs (exit {proc.returncode}):\n"
            f"{proc.stderr[-2000:]}"
        )
    return json.loads(proc.stdout), wall, "auto"


def process_dataset(
    dataset_path: Path,
    semgrep_bin: str,
    version: str,
    config: str,
    scratch_root: Path,
    output_dir: Path,
) -> dict:
    stem = dataset_path.stem
    samples = load_samples(dataset_path)
    work_dir = scratch_root / stem
    file_map = materialize(samples, work_dir)
    print(f"[{stem}] {len(samples)} samples materialized in {work_dir}")

    result_json, wall_s, config_used = run_semgrep_scan(
        semgrep_bin, config, work_dir
    )

    # Group findings by filename.
    findings_by_file: dict[str, list[dict]] = {}
    for r in result_json.get("results", []):
        fname = Path(r.get("path", "")).name
        findings_by_file.setdefault(fname, []).append({
            "rule_id": r.get("check_id", ""),
            "severity": r.get("extra", {}).get("severity", ""),
            "line": r.get("start", {}).get("line", 0),
        })

    n_errors = len(result_json.get("errors", []))
    if n_errors:
        print(f"[{stem}] semgrep reported {n_errors} scan errors "
              f"(parse failures etc.); affected files count as 0 findings.")

    # "p/security-audit" -> "security-audit", "p/default" -> "default", "auto" -> "auto"
    config_tag = re.sub(r"[^a-zA-Z0-9\-]", "-", config_used.split("/")[-1])
    model = f"semgrep-{version}-{config_tag}"
    model_norm = _normalize_model_name(model)
    latency_per_sample = wall_s / max(len(samples), 1)
    timestamp = datetime.now(timezone.utc).isoformat()

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{stem}_{model_norm}_static_analysis.jsonl"

    n_positive = 0
    with open(out_path, "w", encoding="utf-8") as out_f:
        for fname, sample in file_map.items():
            findings = findings_by_file.get(fname, [])
            predicted = 1 if findings else 0
            n_positive += predicted
            record = PredictionRecord(
                sample_id=str(sample["id"]),
                model=model,
                dataset=stem,
                prompt_strategy="static_analysis",
                temperature=0.0,
                repetition=1,
                predicted_label=predicted,
                raw_response=json.dumps(findings, separators=(",", ":")),
                parsed_json=None,
                input_tokens=0,
                output_tokens=0,
                thinking_tokens=0,
                latency_s=latency_per_sample,
                cost_usd=0.0,
                error=None,
                timestamp=timestamp,
                metadata={},
                language=sample.get("language", ""),
            )
            out_f.write(json.dumps(dataclasses.asdict(record)) + "\n")

    print(f"[{stem}] wrote {len(file_map)} records -> {out_path}")
    print(f"[{stem}] config={config_used}  wall={wall_s:.1f}s  "
          f"positives={n_positive}/{len(file_map)} "
          f"({100.0 * n_positive / max(len(file_map), 1):.1f}%)")
    return {
        "dataset": stem,
        "out_path": str(out_path),
        "n_records": len(file_map),
        "n_positive": n_positive,
        "wall_s": wall_s,
        "config_used": config_used,
        "scan_errors": n_errors,
        "model": model,
    }


def main():
    parser = argparse.ArgumentParser(description="Semgrep static-analysis baseline")
    parser.add_argument(
        "--datasets", nargs="+",
        default=["cvefixes_120.jsonl", "primevul_120.jsonl"],
        help="Sample dataset filenames under --samples-dir",
    )
    parser.add_argument("--samples-dir", default=str(REPO_ROOT / "data" / "samples"))
    parser.add_argument(
        "--output-dir", default=str(REPO_ROOT / "results" / "raw" / "semgrep_baseline")
    )
    parser.add_argument("--config", default="p/security-audit")
    parser.add_argument("--scratch-dir", default=DEFAULT_SCRATCH)
    parser.add_argument(
        "--semgrep-bin", default=str(REPO_ROOT / ".venv" / "bin" / "semgrep")
    )
    args = parser.parse_args()

    version = semgrep_version(args.semgrep_bin)
    print(f"semgrep version: {version}")

    summaries = []
    for ds in args.datasets:
        dataset_path = Path(args.samples_dir) / ds
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")
        summaries.append(process_dataset(
            dataset_path,
            semgrep_bin=args.semgrep_bin,
            version=version,
            config=args.config,
            scratch_root=Path(args.scratch_dir),
            output_dir=Path(args.output_dir),
        ))

    print("\n=== Summary ===")
    for s in summaries:
        rate = 100.0 * s["n_positive"] / max(s["n_records"], 1)
        print(f"{s['dataset']:<16} model={s['model']}  config={s['config_used']}  "
              f"records={s['n_records']}  positive_rate={rate:.1f}%  "
              f"wall={s['wall_s']:.1f}s  scan_errors={s['scan_errors']}")


if __name__ == "__main__":
    main()
