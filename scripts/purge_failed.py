#!/usr/bin/env python3
"""Remove parse-failed records (predicted_label null AND no API error) from result
JSONLs so a re-run re-attempts only those samples.

Resumability in run.py is keyed by (sample_id, repetition) regardless of success, so a
parse-failed record otherwise blocks its own retry. Use this after raising a model's
`thinking_budget` (heavy reasoners truncate before emitting the verdict) to cleanly
re-run just the failures:

    python scripts/purge_failed.py results/raw/vast_glm-5.2
    # then re-run the same YAML -> only the purged (sample_id, rep) are re-attempted
"""
import sys, json, glob, os

paths = sys.argv[1:]
if not paths:
    print(__doc__); sys.exit(1)

for path in paths:
    files = glob.glob(os.path.join(path, "*.jsonl")) if os.path.isdir(path) else [path]
    for f in files:
        with open(f) as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
        keep = [r for r in rows
                if not (r.get("predicted_label") is None and not r.get("error"))]
        removed = len(rows) - len(keep)
        if removed:
            with open(f, "w") as out:
                for r in keep:
                    out.write(json.dumps(r) + "\n")
        print(f"{os.path.basename(f)}: kept {len(keep)}, removed {removed} failed")
